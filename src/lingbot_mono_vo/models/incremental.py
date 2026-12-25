"""Incremental (KV-cached) streaming inference for GCT-Small-VO.

The training/inference path in ``gct_small_vo.GCTSmallVO.forward`` recomputes the
whole clip ``[1, S, 5, H, W]`` for every new pose. This module computes each frame
**once** and keeps the cross-frame K/V of earlier frames, reproducing the exact GCA
3-tier mask:

============================  ==============================================
query frame f >= anchors      may attend to
============================  ==============================================
anchor frames [0, A)          all tokens                (always cached in full)
local window f-W+1 .. f-1     all tokens                (ring buffer, full)
trajectory memory < f-W+1     first ``num_special``     (ring buffer, specials)
============================  ==============================================

Because the cache holds *exactly* the attendable key set, the streaming attention
needs no mask over past keys; only the intra-batch mask (anchor phase, or several
new frames at once) is required. RoPE phases are computed per absolute frame index,
so rotated keys can be cached as-is.

``stream_step`` therefore produces the same numbers as ``forward`` on the same
frames — asserted in ``tests/test_incremental.py`` — while costing O(1) frames of
work per new frame instead of O(window).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .rope import frame_rope_positions

KV = Tuple[torch.Tensor, torch.Tensor]  # ([1, H, L, D], [1, H, L, D])


@dataclass
class StreamState:
    """Per-sequence incremental state (one instance per running odometer)."""

    anchor_frames: int
    local_window: int
    num_special: int
    depth: int
    max_traj_frames: int = 512
    max_head_history: int = 1024
    next_frame: int = 0
    anchor_kv: List[Optional[KV]] = field(default_factory=list)
    win: List[List[KV]] = field(default_factory=list)
    traj: List[List[KV]] = field(default_factory=list)
    # camera head: per iteration -> per trunk layer -> list of per-frame KV
    head_kv: List[List[List[KV]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.anchor_kv:
            self.anchor_kv = [None] * self.depth
            self.win = [[] for _ in range(self.depth)]
            self.traj = [[] for _ in range(self.depth)]

    @property
    def frames_seen(self) -> int:
        return self.next_frame


def new_stream_state(model) -> StreamState:
    cfg = model.cfg
    head = model.camera_head
    state = StreamState(
        anchor_frames=int(cfg.anchor_frames),
        local_window=int(cfg.local_window),
        num_special=int(cfg.num_special_tokens),
        depth=int(cfg.depth),
    )
    state.head_kv = [
        [[] for _ in range(len(head.trunk))] for _ in range(int(head.num_iterations))
    ]
    return state


def _prepend_special_by_index(model, patch_tokens: torch.Tensor, f0: int) -> torch.Tensor:
    """Prepend anchor/stream special tokens based on the *absolute* frame index.

    ``GCTSmallVO._prepend_special_tokens`` decides by local position inside the
    clip, which is wrong once a clip starts at frame >= anchor_frames.
    """
    anchor_frames = int(model.cfg.anchor_frames)
    B, S, _, _ = patch_tokens.shape
    picks = [
        model.special_tokens[:, 0 if (f0 + j) < anchor_frames else 1]
        for j in range(S)
    ]
    special = torch.stack(picks, dim=1).expand(B, S, -1, -1)
    return torch.cat([special, patch_tokens], dim=2)


def _intra_mask(num_frames: int, tokens_per_frame: int, device, all_visible: bool):
    """Mask over the *new* frames only (past keys are always visible)."""
    if num_frames == 1 or all_visible:
        return None
    idx = torch.arange(num_frames * tokens_per_frame, device=device)
    q_frame = idx[:, None] // tokens_per_frame
    k_frame = idx[None, :] // tokens_per_frame
    return k_frame <= q_frame


def _assemble_past(model, state: StreamState, layer: int) -> Optional[KV]:
    keys: List[torch.Tensor] = []
    values: List[torch.Tensor] = []
    anchor = state.anchor_kv[layer]
    if anchor is not None:
        keys.append(anchor[0])
        values.append(anchor[1])
    for k, v in state.win[layer]:
        keys.append(k)
        values.append(v)
    for k, v in state.traj[layer]:
        keys.append(k)
        values.append(v)
    if not keys:
        return None
    return torch.cat(keys, dim=2), torch.cat(values, dim=2)


@dataclass
class PendingStepKV:
    """Deferred KV payload from a single ``stream_step(..., commit_kv=False)`` call.

    Callers can inspect the predicted pose and decide whether to commit this frame as
    a keyframe (via ``commit_step_kv``) or discard it to freeze the KV memory when the
    robot is stationary.
    """

    f0: int
    num_new: int
    tokens_per_frame: int
    num_special: int
    layer_kvs: List[KV]
    head_kv: List[List[KV]]


def commit_step_kv(model, state: StreamState, pending: PendingStepKV) -> None:
    """Commit a previously deferred ``PendingStepKV`` into ``state`` and advance frame index."""
    for layer, (new_k, new_v) in enumerate(pending.layer_kvs):
        _store_kv(
            model,
            state,
            layer,
            new_k,
            new_v,
            pending.f0,
            pending.num_new,
            pending.tokens_per_frame,
            pending.num_special,
        )
    _store_head_kv(state, pending.head_kv, pending.num_new)
    state.next_frame = pending.f0 + pending.num_new


def stream_step(
    model,
    state: StreamState,
    clip_5ch: torch.Tensor,
    run_depth: bool = True,
    depth_out_hw: Optional[Tuple[int, int]] = None,
    commit_kv: bool = True,
) -> Dict[str, torch.Tensor | List[torch.Tensor] | PendingStepKV]:
    """Process ``S_new`` new frames (1, or a full anchor batch) and return their outputs.

    When ``commit_kv=False``, the KV cache and ``state.next_frame`` are NOT mutated;
    instead ``outputs["pending_kv"]`` carries a :class:`PendingStepKV` that the caller
    may commit via :func:`commit_step_kv` or discard (stationary keyframe freeze).
    """
    cfg = model.cfg
    B, S_new, _, H, W = clip_5ch.shape
    if B != 1:
        raise ValueError(f"stream_step expects batch size 1, got {B}")
    f0 = state.next_frame
    anchor_n = int(cfg.anchor_frames)
    # Never let a single call straddle the anchor boundary or skip frame-by-frame
    # local-window eviction: split and recurse cleanly if S_new > 1 after/across anchor.
    if S_new > 1 and (f0 + S_new) > anchor_n:
        rem = anchor_n - f0
        if 0 < rem < S_new:
            stream_step(model, state, clip_5ch[:, :rem], run_depth=False, depth_out_hw=depth_out_hw, commit_kv=True)
            return stream_step(model, state, clip_5ch[:, rem:], run_depth=run_depth, depth_out_hw=depth_out_hw, commit_kv=commit_kv)
        if not commit_kv:
            raise ValueError("commit_kv=False only supports S_new == 1 after the anchor batch")
        outs = [
            stream_step(model, state, clip_5ch[:, j : j + 1], run_depth=(run_depth and j == S_new - 1), depth_out_hw=depth_out_hw, commit_kv=True)
            for j in range(S_new)
        ]
        merged = dict(outs[-1])
        merged["pose9d"] = torch.cat([o["pose9d"] for o in outs], dim=1)  # type: ignore[arg-type]
        return merged
    ns = int(cfg.num_special_tokens)
    gh, gw = cfg.gca_grid_hw
    P = ns + gh * gw

    patch = model.backbone(clip_5ch)  # [1, S_new, gh*gw, C]
    tokens = _prepend_special_by_index(model, patch, f0)

    if cfg.enable_frame_rope:
        pos = frame_rope_positions(S_new, gh, gw, ns, clip_5ch.device)  # [S,P,2]
        pos = pos.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * S_new, P, 2)
    else:
        pos = None

    all_anchor = (f0 + S_new) <= int(cfg.anchor_frames)
    intra = _intra_mask(S_new, P, clip_5ch.device, all_visible=all_anchor)

    freqs = None
    if model.video_rope is not None and cfg.enable_video_rope:
        freqs = model.video_rope(S_new, gh, gw, ns, clip_5ch.device, f_start=f0)

    selected: List[torch.Tensor] = []
    layer_kvs: List[KV] = []
    for layer in range(int(cfg.depth)):
        x_frame = tokens.reshape(B * S_new, P, cfg.embed_dim)
        x_frame = model.frame_blocks[layer](x_frame, pos=pos)
        f_inter = x_frame.view(B, S_new, P, cfg.embed_dim)

        past = _assemble_past(model, state, layer)
        x_glob = f_inter.reshape(B, S_new * P, cfg.embed_dim)
        x_glob, (new_k, new_v) = model.global_blocks[layer](
            x_glob, attn_mask=intra, past_kv=past, freqs=freqs, return_kv=True
        )
        if commit_kv:
            _store_kv(model, state, layer, new_k, new_v, f0, S_new, P, ns)
        else:
            layer_kvs.append((new_k.detach(), new_v.detach()))
        g_inter = x_glob.view(B, S_new, P, cfg.embed_dim)
        tokens = g_inter

        if layer in cfg.selected_idx:
            selected.append(torch.cat([f_inter, g_inter], dim=-1))

    last = selected[-1]
    cam_tokens = last[:, :, 0]
    special_feats = last[:, :, :ns]
    spatial_feats = last[:, :, ns:]

    with torch.amp.autocast("cuda", enabled=False):
        pose_list, head_kv = model.camera_head(
            cam_tokens.float(),
            past_kv=_head_past(state),
            return_kv=True,
        )

    outputs: Dict[str, torch.Tensor | List[torch.Tensor] | PendingStepKV] = {
        "pose9d_list": pose_list,
        "pose9d": pose_list[-1],
    }
    if run_depth and model.depth_head is not None:
        d_hw = depth_out_hw or (H // 4, W // 4)
        with torch.amp.autocast("cuda", enabled=False):
            depth, depth_conf = model.depth_head(spatial_feats.float(), out_hw=d_hw)
        outputs["depth"] = depth
        outputs["depth_conf"] = depth_conf
    if model.training and model.distill_proj is not None:
        outputs["student_special_proj"] = model.distill_proj(special_feats)

    if commit_kv:
        _store_head_kv(state, head_kv, S_new)
        state.next_frame = f0 + S_new
    else:
        outputs["pending_kv"] = PendingStepKV(
            f0=f0,
            num_new=S_new,
            tokens_per_frame=P,
            num_special=ns,
            layer_kvs=layer_kvs,
            head_kv=head_kv,
        )
    return outputs


def _head_past(state: StreamState) -> List[List[Optional[KV]]]:
    """One concat'ed KV pair per (iteration, trunk layer) for the camera head."""
    past: List[List[Optional[KV]]] = []
    for iteration in state.head_kv:
        per_layer: List[Optional[KV]] = []
        for frames in iteration:
            if frames:
                per_layer.append(
                    (
                        torch.cat([k for k, _ in frames], dim=2),
                        torch.cat([v for _, v in frames], dim=2),
                    )
                )
            else:
                per_layer.append(None)
        past.append(per_layer)
    return past


def _store_head_kv(
    state: StreamState, collected: List[List[KV]], num_new: int
) -> None:
    """Append each new frame's head K/V (history is causal, so order is preserved)."""
    for it, layers in enumerate(collected):
        for li, (k, v) in enumerate(layers):
            for j in range(num_new):
                state.head_kv[it][li].append(
                    (k[:, :, j : j + 1].detach(), v[:, :, j : j + 1].detach())
                )
            while len(state.head_kv[it][li]) > state.max_head_history:
                state.head_kv[it][li].pop(0)


def _store_kv(
    model,
    state: StreamState,
    layer: int,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    f0: int,
    S_new: int,
    tokens_per_frame: int,
    num_special: int,
) -> None:
    """Split the batch's K/V per frame and file it into anchor / window / trajectory."""
    P = tokens_per_frame
    window_full_slots = max(0, int(model.cfg.local_window) - 1)
    anchor_frames = int(model.cfg.anchor_frames)

    for j in range(S_new):
        frame = f0 + j
        k_j = new_k[:, :, j * P : (j + 1) * P].detach()
        v_j = new_v[:, :, j * P : (j + 1) * P].detach()
        if frame < anchor_frames:
            existing = state.anchor_kv[layer]
            state.anchor_kv[layer] = (
                k_j if existing is None else torch.cat([existing[0], k_j], dim=2),
                v_j if existing is None else torch.cat([existing[1], v_j], dim=2),
            )
            continue

        state.win[layer].append((k_j, v_j))
        while len(state.win[layer]) > window_full_slots:
            old_k, old_v = state.win[layer].pop(0)
            state.traj[layer].append(
                (old_k[:, :, :num_special], old_v[:, :, :num_special])
            )
            while len(state.traj[layer]) > state.max_traj_frames:
                state.traj[layer].pop(0)
