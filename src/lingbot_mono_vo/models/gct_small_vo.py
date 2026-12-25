"""GCT-Small-VO: Multi-Resolution Pure Monocular Metric Visual Odometry Network.

Design summary (see docs/01_architecture_design.md):
  - Input: 5-channel [R, G, B, rx, ry] at any resolution divisible by 14
    (336x196 / 448x252 / 504x280 / 672x392).
  - Stage 1 (Multi-Res Frontend): DINOv2-ViT-S/14 (or lightweight ViT fallback for unit tests)
    + optional XFeat-style 3-layer high-freq depthwise Conv bypass
    + AdaptiveAvgPool2d((8, 12)) -> constant 96 spatial tokens (+ 6 special = 102 tokens/frame).
  - Stage 2 (Streaming GCA Backend): 8 alternating Frame + Global GCA blocks (D=384, 6 heads,
    head_dim=64) with 3-tier causal GCA mask (FlexAttention or SDPA).
  - Heads:
      * CameraCausalHeadSmall: 2-iteration AdaLN refinement -> 9D [t(3, meters), rot6d(6)].
      * DPTHeadSmall: lightweight depth + confidence head (keyframes only at inference).
      * DistillProjector: training-only Linear(768, 2048) matching LingBot-Map Teacher tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .dinov2_vits import build_dinov2_vits14_reg4, load_dinov2_state_dict
from .gca_mask import build_gca_dense_mask, build_gca_flex_block_mask
from .rope import FrameRoPE2D, VideoRoPE3D, apply_rotary, frame_rope_positions

_COMPILED_FLEX_ATTENTION = None


def compiled_flex_attention():
    """Lazily compile ``flex_attention`` once so the fused kernel is used.

    The trainer changes sequence length along the curriculum (16→32→128) and may
    change the effective batch size at runtime, so the compiled function MUST be
    dynamic. Without ``dynamic=True`` every new ``(B, L)`` pair is a fresh
    compilation; once ``torch._dynamo.config.cache_size_limit`` (default 8) is
    exhausted, Dynamo silently runs the *eager* fallback, and eager
    ``flex_attention`` materialises the full LxL score matrix — that is several
    hundred MB per tensor at L≈3–13k and is a classic late-training OOM.
    """
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        from torch.nn.attention.flex_attention import flex_attention

        try:
            import torch._dynamo as dynamo

            dynamo.config.cache_size_limit = max(
                int(getattr(dynamo.config, "cache_size_limit", 8)), 64
            )
        except Exception:  # pragma: no cover - older/异常环境
            pass
        try:
            _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=True)
        except Exception:  # pragma: no cover - 不支持 dynamic 的旧版本
            try:
                _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention)
            except Exception:  # pragma: no cover - falls back to the eager path
                _COMPILED_FLEX_ATTENTION = flex_attention
    return _COMPILED_FLEX_ATTENTION


@dataclass
class GCTSmallVOConfig:
    in_chans: int = 5
    patch_size: int = 14
    embed_dim: int = 384
    num_heads: int = 6
    depth: int = 8
    mlp_ratio: float = 4.0
    num_special_tokens: int = 6
    gca_grid_hw: Tuple[int, int] = (8, 12)
    anchor_frames: int = 4
    local_window: int = 16
    selected_idx: List[int] = field(default_factory=lambda: [1, 3, 5, 7])
    camera_num_iterations: int = 2
    camera_trunk_depth: int = 4
    enable_highfreq_bypass: bool = True
    highfreq_channels: int = 64
    enable_depth_head: bool = True
    depth_features: int = 64
    enable_distill_projector: bool = True
    teacher_dim: int = 2048
    use_flex_attention: bool = False
    use_gradient_checkpoint: bool = False
    backbone_frame_chunk_size: int = 16
    # FlexAttention un-compiled materialises the full LxL score matrix; compiling it
    # enables the fused kernel (needed for seq_len >= ~64 frames at 102 tokens/frame).
    use_compiled_flex_attention: bool = False
    # Positional encodings (docs/01 §3.3): frame-local 2D RoPE + cross-frame 3D video RoPE.
    enable_frame_rope: bool = True
    enable_video_rope: bool = True
    rope_fhw_dim: Tuple[int, int, int] = (20, 22, 22)
    rope_max_frames: int = 1024
    rope_base_2d: float = 100.0


class HighFreqConvBypass(nn.Module):
    """XFeat-inspired ultra-lightweight high-frequency detail stem (<1.5 GFLOPs)."""

    def __init__(self, in_chans: int = 5, hidden: int = 64, out_dim: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, hidden, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=2, padding=1, groups=hidden, bias=False),
            nn.Conv2d(hidden, hidden * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden * 2),
            nn.GELU(),
            nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=2, padding=1, groups=hidden * 2, bias=False),
            nn.Conv2d(hidden * 2, out_dim, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        feat = self.net(x)
        return F.adaptive_avg_pool2d(feat, target_hw)


class MultiResBackbone5Ch(nn.Module):
    """5-channel patch encoder supporting DINOv2-ViT-S/14 pretrained loading + AdaptivePool."""

    def __init__(self, cfg: GCTSmallVOConfig, pretrained_path: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_size = cfg.patch_size
        self.embed_dim = cfg.embed_dim
        self.gca_grid_hw = cfg.gca_grid_hw

        # Standalone lightweight patch stem (can be swapped with LingbotMap's dinov2_vits14_reg)
        self.patch_proj = nn.Conv2d(
            cfg.in_chans,
            cfg.embed_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )
        self.pre_norm = nn.LayerNorm(cfg.embed_dim)
        self.highfreq = (
            HighFreqConvBypass(cfg.in_chans, cfg.highfreq_channels, cfg.embed_dim)
            if cfg.enable_highfreq_bypass
            else None
        )
        self.pool_proj = nn.Sequential(
            nn.Conv2d(cfg.embed_dim, cfg.embed_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )

        # Optional: attach DINOv2-ViT-S/14 blocks from local LingbotMap if pretrained_path exists
        self.dino_vit: Optional[nn.Module] = None
        if pretrained_path:
            self._try_load_dinov2_small(pretrained_path)

    def _try_load_dinov2_small(self, pretrained_path: str) -> None:
        """Load official dinov2_vits14_reg4_pretrain.pth and expand first conv 3ch -> 5ch.

        The implementation is local (``models/dinov2_vits.py``): the LingbotMap v1
        source tree that used to provide ``vit_small`` has been retired. Only the
        Apache-2.0 checkpoint is still consumed.
        """
        import os

        if not os.path.isfile(pretrained_path):
            # Silently falling back to the random-init conv stem would "train
            # fine" but destroy the entire DINOv2-initialised premise of the
            # design, so fail loudly instead.
            raise FileNotFoundError(
                f"DINOv2-S/14 pretrained weights not found: {pretrained_path}\n"
                f"Run: python scripts/train/model/download_weights.py --weights-dir weights"
            )
        if self.cfg.embed_dim != 384:
            raise ValueError(
                f"DINOv2-S/14 expects embed_dim=384, got {self.cfg.embed_dim}. "
                f"Pretrained loading is only defined for the ViT-S/14 width."
            )

        vit = build_dinov2_vits14_reg4(embed_dim=384, num_heads=6, depth=12)
        unmatched = load_dinov2_state_dict(vit, pretrained_path)
        if unmatched:
            raise RuntimeError(
                "DINOv2 checkpoint does not match the local ViT-S/14 layout "
                f"({len(unmatched)} unmatched keys, first 10: {unmatched[:10]})."
            )

        # Expand 3-channel patch_embed.proj to 5 channels (zero-init rx, ry channels)
        old_conv = vit.patch_embed.proj
        new_conv = nn.Conv2d(
            self.cfg.in_chans,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight.zero_()
            new_conv.weight[:, :3].copy_(old_conv.weight)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        vit.patch_embed.proj = new_conv
        self.dino_vit = vit

    def _encode_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        """Encode [N, 5, H, W] -> [N, gh*gw, C]."""
        N, _, H, W = x_chunk.shape
        pph, ppw = H // self.patch_size, W // self.patch_size
        if self.dino_vit is not None:
            out = self.dino_vit.forward_features(x_chunk)
            patch_tokens = out["x_norm_patchtokens"]  # [N, pph*ppw, C]
            feat_map = patch_tokens.transpose(1, 2).reshape(N, self.embed_dim, pph, ppw)
        else:
            feat_map = self.patch_proj(x_chunk)  # [N, C, pph, ppw]

        pooled = F.interpolate(feat_map, size=self.gca_grid_hw, mode="area")
        if self.highfreq is not None:
            pooled = pooled + self.highfreq(x_chunk, self.gca_grid_hw)
        pooled = self.pool_proj(pooled)
        tokens = pooled.flatten(2).transpose(1, 2)  # [N, gh*gw, C]
        return self.pre_norm(tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [B, S, 5, H, W] with optional frame chunking for 16GB VRAM."""
        B, S, C_in, H, W = x.shape
        flat = x.reshape(B * S, C_in, H, W)
        chunk = self.cfg.backbone_frame_chunk_size
        if self.training and self.cfg.use_gradient_checkpoint and flat.shape[0] > chunk:
            outs = []
            for start in range(0, flat.shape[0], chunk):
                sub = flat[start : start + chunk]
                outs.append(checkpoint(self._encode_chunk, sub, use_reentrant=False))
            tokens = torch.cat(outs, dim=0)
        else:
            tokens = self._encode_chunk(flat)
        return tokens.view(B, S, -1, self.embed_dim)


class TransformerBlock(nn.Module):
    """Standard QK-Norm Transformer block supporting SDPA, FlexAttention and RoPE.

    ``pos`` drives the frame-local 2D rotary embedding, ``freqs`` the cross-frame 3D
    video phases; both are optional so the same block class is reused by the camera
    head (which needs neither).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        rope_2d: Optional[FrameRoPE2D] = None,
        use_compiled_flex: bool = False,
    ) -> None:
        super().__init__()
        self.rope_2d = rope_2d
        self.use_compiled_flex = use_compiled_flex
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask=None,
        use_flex: bool = False,
        pos: Optional[torch.Tensor] = None,
        freqs: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Attention block.

        ``past_kv`` enables incremental (streaming) inference: the passed K/V are
        already RoPE-rotated keys of earlier frames, so new queries attend to
        ``cat([past_k, k])`` exactly as they would to the full-clip keys. The mask
        only needs to describe the *new* block; past columns are all visible
        because the cache holds precisely the attendable set (see ``incremental.py``).
        """
        B, L, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope_2d is not None and pos is not None:
            q = self.rope_2d(q, pos)
            k = self.rope_2d(k, pos)
        elif freqs is not None:
            q = apply_rotary(q, freqs)
            k = apply_rotary(k, freqs)

        # LayerNorm (q_norm/k_norm) and float32 RoPE promote q/k under bf16 autocast;
        # align back to v.dtype before FlexAttention / SDPA and KV-cache storage.
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)

        new_k, new_v = k, v
        if past_kv is not None:
            past_k, past_v = past_kv
            if past_k.shape[0] != B:  # caches are built with B=1
                past_k = past_k.expand(B, -1, -1, -1)
                past_v = past_v.expand(B, -1, -1, -1)
            k = torch.cat([past_k, new_k], dim=2)
            v = torch.cat([past_v, new_v], dim=2)
            if attn_mask is not None:
                pad = torch.ones(
                    (attn_mask.shape[0], past_k.shape[2]), dtype=torch.bool, device=attn_mask.device
                )
                attn_mask = torch.cat([pad, attn_mask], dim=-1)
            past_k, past_v = None, None

        if use_flex and attn_mask is not None:
            if self.use_compiled_flex:
                attn_out = compiled_flex_attention()(q, k, v, block_mask=attn_mask)
            else:
                from torch.nn.attention.flex_attention import flex_attention

                attn_out = flex_attention(q, k, v, block_mask=attn_mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        attn_out = attn_out.transpose(1, 2).reshape(B, L, C)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        if return_kv:
            return x, (new_k, new_v)
        return x


class CameraCausalHeadSmall(nn.Module):
    """2-iteration AdaLN-modulated camera head outputting 9D Metric C2W [t(3), rot6d(6)]."""

    def __init__(
        self,
        dim_in: int = 768,
        trunk_depth: int = 4,
        num_heads: int = 12,
        num_iterations: int = 2,
    ) -> None:
        super().__init__()
        self.target_dim = 9  # [tx, ty, tz, r1..r6]
        self.num_iterations = num_iterations
        self.token_norm = nn.LayerNorm(dim_in)
        self.trunk_norm = nn.LayerNorm(dim_in)
        self.adaln_norm = nn.LayerNorm(dim_in, elementwise_affine=False, eps=1e-6)
        self.empty_pose = nn.Parameter(torch.tensor([[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]]))
        self.embed_pose = nn.Linear(self.target_dim, dim_in)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim_in, 3 * dim_in))
        self.trunk = nn.ModuleList([TransformerBlock(dim_in, num_heads) for _ in range(trunk_depth)])
        self.pose_branch = nn.Sequential(
            nn.Linear(dim_in, dim_in // 2),
            nn.GELU(),
            nn.Linear(dim_in // 2, self.target_dim),
        )

    def forward(
        self,
        cam_tokens: torch.Tensor,
        past_kv: Optional[List[List[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        return_kv: bool = False,
    ) -> List[torch.Tensor] | Tuple[List[torch.Tensor], List[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """Predict list of [B, S, 9] pose encodings across refinement iterations.

        The trunk attends causally over the *clip's* camera tokens, so streaming
        inference must carry its K/V per iteration and per layer; ``past_kv[it][layer]``
        holds earlier frames' keys for that iteration.
        """
        B, S, _ = cam_tokens.shape
        x = self.token_norm(cam_tokens)
        idx = torch.arange(S, device=x.device)
        intra_mask = idx[None, :] <= idx[:, None]  # causal inside the new frames

        pred = None
        preds: List[torch.Tensor] = []
        collected: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
        for it in range(self.num_iterations):
            if pred is None:
                mod_in = self.embed_pose(self.empty_pose.expand(B, S, -1))
            else:
                pred = pred.detach()
                mod_in = self.embed_pose(pred)
            shift, scale, gate = self.modulation(mod_in).chunk(3, dim=-1)
            h = x + gate * (self.adaln_norm(x) * (1.0 + scale) + shift)
            it_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for li, blk in enumerate(self.trunk):
                layer_past = None if past_kv is None else past_kv[it][li]
                # TransformerBlock prepends visible past columns to a [S, S] mask
                # when past_kv is supplied. Do NOT concatenate them here too: that
                # makes the mask longer than cat([past_k, k]) and breaks S>1
                # batches that arrive after a past cache (e.g. final flush).
                mask = intra_mask if S > 1 else None
                h, kv = blk(h, attn_mask=mask, use_flex=False, past_kv=layer_past, return_kv=True)
                it_kv.append(kv)
            collected.append(it_kv)
            delta = self.pose_branch(self.trunk_norm(h))
            pred = (self.empty_pose.expand(B, S, -1) + delta) if pred is None else (pred + delta)
            preds.append(pred)
        if return_kv:
            return preds, collected
        return preds


class LightweightDepthHead(nn.Module):
    """Lightweight keyframe depth + confidence decoder from pooled 8x12 spatial tokens."""

    def __init__(self, dim_in: int = 768, features: int = 64, grid_hw: Tuple[int, int] = (8, 12)) -> None:
        super().__init__()
        self.grid_hw = grid_hw
        self.proj = nn.Sequential(
            nn.Conv2d(dim_in, features, kernel_size=1, bias=False),
            nn.BatchNorm2d(features),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(features, features // 2, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(features // 2, 2, kernel_size=1),
        )

    def forward(self, spatial_tokens: torch.Tensor, out_hw: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode [B, S, gh*gw, 2*C] -> depth [B, S, H_d, W_d], conf [B, S, H_d, W_d]."""
        B, S, N, C = spatial_tokens.shape
        gh, gw = self.grid_hw
        feat = spatial_tokens.reshape(B * S, gh, gw, C).permute(0, 3, 1, 2)
        out = self.proj(feat)
        if out.shape[-2:] != out_hw:
            out = F.interpolate(out, size=out_hw, mode="bilinear", align_corners=False)
        depth = F.softplus(out[:, 0]).view(B, S, out_hw[0], out_hw[1]) + 1e-3
        conf = (torch.exp(out[:, 1].clamp(-6.0, 6.0)) + 1.0).view(B, S, out_hw[0], out_hw[1])
        return depth, conf


class GCTSmallVO(nn.Module):
    """End-to-end GCT-Small-VO student model for training & multi-resolution inference."""

    def __init__(self, cfg: GCTSmallVOConfig, pretrained_dino_path: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = MultiResBackbone5Ch(cfg, pretrained_path=pretrained_dino_path)

        # 6 special tokens: index 0 for anchor frames, index 1 for streaming frames
        self.special_tokens = nn.Parameter(torch.randn(1, 2, cfg.num_special_tokens, cfg.embed_dim) * 1e-4)

        head_dim = cfg.embed_dim // cfg.num_heads
        self.frame_rope = FrameRoPE2D(base=cfg.rope_base_2d)
        self.video_rope = (
            VideoRoPE3D(
                head_dim=head_dim,
                fhw_dim=cfg.rope_fhw_dim,
                max_seq_len=cfg.rope_max_frames,
            )
            if cfg.enable_video_rope
            else None
        )

        frame_rope = self.frame_rope if cfg.enable_frame_rope else None
        self.frame_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    cfg.embed_dim,
                    cfg.num_heads,
                    cfg.mlp_ratio,
                    rope_2d=frame_rope,
                    use_compiled_flex=cfg.use_compiled_flex_attention,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.global_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    cfg.embed_dim,
                    cfg.num_heads,
                    cfg.mlp_ratio,
                    use_compiled_flex=cfg.use_compiled_flex_attention,
                )
                for _ in range(cfg.depth)
            ]
        )

        dim_out = 2 * cfg.embed_dim
        self.camera_head = CameraCausalHeadSmall(
            dim_in=dim_out,
            trunk_depth=cfg.camera_trunk_depth,
            num_heads=dim_out // 64,
            num_iterations=cfg.camera_num_iterations,
        )
        self.depth_head = (
            LightweightDepthHead(dim_in=dim_out, features=cfg.depth_features, grid_hw=cfg.gca_grid_hw)
            if cfg.enable_depth_head
            else None
        )
        self.distill_proj = (
            nn.Linear(dim_out, cfg.teacher_dim) if cfg.enable_distill_projector else None
        )
        # Positional frequencies depend only on (S, grid, device) and are parameter-free;
        # cache them instead of rebuilding float64/complex tensors on every step.
        self._rope_cache: dict[tuple, tuple] = {}

    def _prepend_special_tokens(self, patch_tokens: torch.Tensor, num_anchor: int) -> torch.Tensor:
        B, S, _, C = patch_tokens.shape
        n_a = min(num_anchor, S)
        tok_anchor = self.special_tokens[:, 0:1].expand(B, n_a, -1, -1)
        if S > n_a:
            tok_stream = self.special_tokens[:, 1:2].expand(B, S - n_a, -1, -1)
            special = torch.cat([tok_anchor, tok_stream], dim=1)
        else:
            special = tok_anchor
        return torch.cat([special, patch_tokens], dim=2)

    def forward(
        self,
        images_5ch: torch.Tensor,
        local_window: Optional[int] = None,
        run_depth: bool = True,
        depth_out_hw: Optional[Tuple[int, int]] = None,
        run_distill: bool = True,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """Forward pass on a training or validation clip [B, S, 5, H, W]."""
        B, S, _, H, W = images_5ch.shape
        win = local_window or self.cfg.local_window

        patch_tokens = self.backbone(images_5ch)  # [B, S, 96, 384]
        tokens = self._prepend_special_tokens(patch_tokens, self.cfg.anchor_frames)  # [B, S, 102, 384]
        P = tokens.shape[2]

        use_flex = self.cfg.use_flex_attention and images_5ch.is_cuda
        if use_flex:
            gca_mask = build_gca_flex_block_mask(
                S, P, self.cfg.anchor_frames, win, self.cfg.num_special_tokens, device=images_5ch.device
            )
        else:
            gca_mask = build_gca_dense_mask(
                S, P, self.cfg.anchor_frames, win, self.cfg.num_special_tokens, device=images_5ch.device
            )

        last_selected = max(self.cfg.selected_idx) if self.cfg.selected_idx else (self.cfg.depth - 1)
        last_feat: Optional[torch.Tensor] = None

        # --- positional encodings (docs/01 §3.3) ------------------------------
        gh, gw = self.cfg.gca_grid_hw
        ns = self.cfg.num_special_tokens
        if P != ns + gh * gw:
            raise ValueError(
                f"token layout mismatch: P={P}, num_special={ns}, grid={gh}x{gw}. "
                f"Check gca_grid_hw / num_special_tokens in the model config."
            )
        rope_key = (S, gh, gw, ns, images_5ch.device, self.cfg.enable_frame_rope, self.cfg.enable_video_rope)
        cached_rope = self._rope_cache.get(rope_key)
        if cached_rope is None:
            pos_single = (
                frame_rope_positions(S, gh, gw, ns, images_5ch.device)
                if self.cfg.enable_frame_rope
                else None
            )
            video_freqs = (
                self.video_rope(S, gh, gw, ns, images_5ch.device)
                if (self.video_rope is not None and self.cfg.enable_video_rope)
                else None
            )
            cached_rope = (pos_single, video_freqs)
            self._rope_cache[rope_key] = cached_rope
            if len(self._rope_cache) > 8:
                self._rope_cache.pop(next(iter(self._rope_cache)))
        pos_single, video_freqs = cached_rope
        if pos_single is not None:
            frame_pos = pos_single.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * S, P, 2)
        else:
            frame_pos = None

        for i in range(self.cfg.depth):
            # 1. Intra-frame attention (+ frame-local 2D RoPE)
            x_frame = tokens.reshape(B * S, P, self.cfg.embed_dim)
            if self.training and self.cfg.use_gradient_checkpoint:
                x_frame = checkpoint(
                    self.frame_blocks[i], x_frame, None, False, frame_pos, None, use_reentrant=False
                )
            else:
                x_frame = self.frame_blocks[i](x_frame, pos=frame_pos)
            f_inter = x_frame.view(B, S, P, self.cfg.embed_dim)

            # 2. Cross-frame GCA attention (+ 3D video RoPE)
            x_global = f_inter.reshape(B, S * P, self.cfg.embed_dim)
            if self.training and self.cfg.use_gradient_checkpoint:
                x_global = checkpoint(
                    self.global_blocks[i],
                    x_global,
                    gca_mask,
                    use_flex,
                    None,
                    video_freqs,
                    use_reentrant=False,
                )
            else:
                x_global = self.global_blocks[i](
                    x_global, attn_mask=gca_mask, use_flex=use_flex, freqs=video_freqs
                )
            g_inter = x_global.view(B, S, P, self.cfg.embed_dim)
            tokens = g_inter

            if i == last_selected:
                last_feat = torch.cat([f_inter, g_inter], dim=-1)

        assert last_feat is not None  # [B, S, P, 768]
        cam_tokens = last_feat[:, :, 0]  # [B, S, 768]
        special_feats = last_feat[:, :, : self.cfg.num_special_tokens]  # [B, S, 6, 768]
        spatial_feats = last_feat[:, :, self.cfg.num_special_tokens :]  # [B, S, 96, 768]

        # Keep pose head in FP32 for numerical precision
        with torch.amp.autocast("cuda", enabled=False):
            pose_list = self.camera_head(cam_tokens.float())

        outputs: Dict[str, torch.Tensor | List[torch.Tensor]] = {
            "pose9d_list": pose_list,
            "pose9d": pose_list[-1],
        }

        if run_depth and self.depth_head is not None:
            d_hw = depth_out_hw or (H // 4, W // 4)
            with torch.amp.autocast("cuda", enabled=False):
                depth, depth_conf = self.depth_head(spatial_feats.float(), out_hw=d_hw)
            outputs["depth"] = depth
            outputs["depth_conf"] = depth_conf

        if run_distill and self.training and self.distill_proj is not None:
            outputs["student_special_proj"] = self.distill_proj(special_feats)

        return outputs
