"""Equivalence tests: incremental (KV-cached) streaming must reproduce ``forward``.

These tests are the contract for the P1 optimisation: if ``stream_step`` is correct,
feeding frames one at a time produces *the same numbers* as one full-clip forward,
just far cheaper. Small synthetic configs keep it fast on CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig
from lingbot_mono_vo.models.incremental import new_stream_state, stream_step


def _cfg(**overrides) -> GCTSmallVOConfig:
    base = dict(
        in_chans=5,
        patch_size=14,
        embed_dim=64,
        num_heads=4,
        depth=2,
        mlp_ratio=2.0,
        num_special_tokens=3,
        gca_grid_hw=(4, 4),
        anchor_frames=2,
        local_window=3,
        selected_idx=[0, 1],
        camera_num_iterations=2,
        camera_trunk_depth=1,
        enable_highfreq_bypass=False,
        enable_depth_head=True,
        depth_features=16,
        enable_distill_projector=False,
        use_flex_attention=False,
        use_gradient_checkpoint=False,
        enable_frame_rope=True,
        enable_video_rope=True,
        rope_fhw_dim=(4, 6, 6),  # must sum to head_dim = 64 / 4
        rope_max_frames=64,
    )
    base.update(overrides)
    return GCTSmallVOConfig(**base)


def _clip(frames: int, hw=(28, 28), seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, frames, 5, *hw, generator=g)


def _run(model: GCTSmallVO, clip: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        out = model(clip, run_depth=False)
    assert isinstance(out["pose9d"], torch.Tensor)
    return out["pose9d"][0].double().numpy()


def _run_incremental(model: GCTSmallVO, clip: torch.Tensor) -> np.ndarray:
    anchors = int(model.cfg.anchor_frames)
    state = new_stream_state(model)
    rows = []
    with torch.no_grad():
        if clip.shape[1] <= anchors:
            out = stream_step(model, state, clip, run_depth=False)
            assert isinstance(out["pose9d"], torch.Tensor)
            return out["pose9d"][0].double().numpy()
        out = stream_step(model, state, clip[:, :anchors], run_depth=False)
        assert isinstance(out["pose9d"], torch.Tensor)
        rows.append(out["pose9d"][0].double().numpy())
        for f in range(anchors, clip.shape[1]):
            out = stream_step(model, state, clip[:, f : f + 1], run_depth=False)
            assert isinstance(out["pose9d"], torch.Tensor)
            rows.append(out["pose9d"][0].double().numpy())
    return np.concatenate(rows, axis=0)


@pytest.mark.parametrize("frames", [5, 6, 9, 12])
def test_incremental_matches_full_forward(frames: int) -> None:
    model = GCTSmallVO(_cfg()).eval()
    clip = _clip(frames)
    full = _run(model, clip)
    incremental = _run_incremental(model, clip)
    assert incremental.shape == full.shape
    err = np.abs(incremental - full).max()
    assert err < 1e-4, f"incremental deviates from full forward by {err:.3e} after {frames} frames"


def test_incremental_depth_matches_full_forward() -> None:
    model = GCTSmallVO(_cfg()).eval()
    clip = _clip(6)
    with torch.no_grad():
        full = model(clip, run_depth=True)["depth"]
    state = new_stream_state(model)
    depths = []
    with torch.no_grad():
        out = stream_step(model, state, clip[:, :2], run_depth=True)
        depths.append(out["depth"])
        for f in range(2, clip.shape[1]):
            out = stream_step(model, state, clip[:, f : f + 1], run_depth=True)
            depths.append(out["depth"])
    stacked = torch.cat(depths, dim=1)
    assert isinstance(full, torch.Tensor)
    assert torch.allclose(stacked, full, atol=1e-5), "streamed depth differs from full forward"


def test_incremental_longer_than_local_window() -> None:
    """More frames than anchor + window forces trajectory-memory (special-token) reuse."""
    model = GCTSmallVO(_cfg(anchor_frames=2, local_window=2)).eval()
    clip = _clip(14, seed=3)
    full = _run(model, clip)
    incremental = _run_incremental(model, clip)
    err = np.abs(incremental - full).max()
    assert err < 1e-4, f"trajectory-memory path drifted by {err:.3e}"


def test_state_is_reusable_after_reset() -> None:
    model = GCTSmallVO(_cfg()).eval()
    clip = _clip(6, seed=7)
    first = _run_incremental(model, clip)
    second = _run_incremental(model, clip)  # fresh state each call
    assert np.allclose(first, second, atol=1e-9), "streaming is not deterministic"


def test_streaming_vo_incremental_matches_clip_forward() -> None:
    """The odometry wrapper's incremental mode must match a one-shot clip forward."""
    from lingbot_mono_vo.geometry.rotation6d import se3_from_t_rot6d
    from lingbot_mono_vo.runtime.streaming_vo import StreamingConfig, StreamingVO

    model = GCTSmallVO(_cfg()).eval()
    clip = _clip(8, seed=11)
    poses9d = torch.tensor(_run(model, clip), dtype=torch.float32)
    T_full = se3_from_t_rot6d(poses9d).double().numpy()
    expected = np.einsum("ij,njk->nik", np.linalg.inv(T_full[0]), T_full)

    vo = StreamingVO(
        model,
        StreamingConfig(mode="incremental", window=8, stride=1, hw=(28, 28), use_bf16=False),
        device="cpu",
    )
    for i in range(clip.shape[1]):
        vo.push_encoded(clip[0, i])
    vo.flush()

    assert vo.poses.shape == (8, 4, 4)
    assert vo.forwards == 1 + (8 - int(model.cfg.anchor_frames)), "should be O(1) forward per frame"
    err = np.abs(vo.poses.astype(np.float64) - expected).max()
    assert err < 1e-4, f"incremental odometry deviates from clip forward by {err:.3e}"


def test_streaming_vo_segment_reset_keeps_continuity() -> None:
    """Re-anchoring before the RoPE ceiling must not introduce a jump."""
    from lingbot_mono_vo.runtime.streaming_vo import StreamingConfig, StreamingVO

    model = GCTSmallVO(_cfg(rope_max_frames=64)).eval()
    clip = _clip(14, seed=13)
    cfg = StreamingConfig(
        mode="incremental", window=8, hw=(28, 28), use_bf16=False, max_segment_frames=6
    )
    vo = StreamingVO(model, cfg, device="cpu")
    for i in range(clip.shape[1]):
        vo.push_encoded(clip[0, i])
    vo.flush()
    assert vo.segments >= 2, "max_segment_frames=6 over 14 frames must re-anchor"
    steps = np.linalg.norm(np.diff(vo.poses[:, :3, 3], axis=0), axis=-1)
    assert np.all(np.isfinite(steps)) and steps.max() < 5.0, "segment reset broke continuity"
