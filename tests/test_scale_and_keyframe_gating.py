"""Unit tests for route-length metric calibration, stationary KV freeze, and scale_factor."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "convert"))

from convert_v2_npz import _route_scale  # noqa: E402
from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig  # noqa: E402
from lingbot_mono_vo.models.incremental import commit_step_kv, new_stream_state, stream_step  # noqa: E402
from lingbot_mono_vo.runtime.streaming_vo import StreamingConfig, StreamingVO  # noqa: E402


def _tiny_model() -> GCTSmallVO:
    cfg = GCTSmallVOConfig(
        embed_dim=64,
        num_heads=2,
        depth=2,
        selected_idx=[0, 1],
        gca_grid_hw=(4, 4),
        anchor_frames=2,
        local_window=4,
        camera_trunk_depth=1,
        camera_num_iterations=1,
        enable_highfreq_bypass=False,
        enable_depth_head=True,
        enable_distill_projector=False,
        enable_frame_rope=False,
        enable_video_rope=False,
    )
    return GCTSmallVO(cfg).eval()


def test_route_scale_known_distance_and_displacement() -> None:
    # Unscaled L-shaped walk: 3 units along +Z, then 4 units along +X -> path=7, disp=5
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (8, 4, 4)).copy()
    for i in range(4):
        poses[i, :3, 3] = [0.0, 0.0, float(i)]
    for i in range(4, 8):
        poses[i, :3, 3] = [float(i - 3), 0.0, 3.0]

    s_dist, ok_d, _ = _route_scale(poses, known_distance=14.0)
    assert ok_d and abs(s_dist - 2.0) < 1e-6

    s_disp, ok_p, _ = _route_scale(poses, known_displacement=10.0)
    assert ok_p and abs(s_disp - 2.0) < 1e-6


def test_stream_step_deferred_commit_freezes_kv() -> None:
    model = _tiny_model()
    state = new_stream_state(model)
    anchor_clip = torch.randn(1, 2, 5, 28, 28)
    stream_step(model, state, anchor_clip, run_depth=False, commit_kv=True)
    assert state.next_frame == 2

    # Deferred call must NOT mutate state.next_frame or KV window
    frame = torch.randn(1, 1, 5, 28, 28)
    out = stream_step(model, state, frame, run_depth=False, commit_kv=False)
    assert state.next_frame == 2
    assert len(state.win[0]) == 0
    assert "pending_kv" in out

    # Explicit commit advances state
    commit_step_kv(model, state, out["pending_kv"])
    assert state.next_frame == 3
    assert len(state.win[0]) == 1


def test_streaming_vo_keyframe_freeze_and_scale_factor() -> None:
    model = _tiny_model()
    # Very high thresholds so post-anchor frames are treated as stationary -> KV frozen
    cfg = StreamingConfig(
        mode="incremental",
        hw=(28, 28),
        use_bf16=False,
        keyframe_gating=True,
        keyframe_trans_thresh_m=100.0,
        keyframe_rot_thresh_deg=180.0,
        max_non_keyframe_gap=0,
        scale_factor=1.25,
    )
    vo = StreamingVO(model, cfg, device="cpu")
    intr = (28.0, 28.0, 14.0, 14.0)
    for _ in range(7):
        img = np.zeros((28, 28, 3), dtype=np.uint8)
        vo.push(img, intr)
    vo.flush()

    assert vo.num_emitted == 7
    # Only the 2 anchor frames should have been committed; 5 stationary frames stayed frozen
    assert vo.keyframes_committed == 2
    assert vo._state.next_frame == 2
    assert vo.effective_scale > 0.0
