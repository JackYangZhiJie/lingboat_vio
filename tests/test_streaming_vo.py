"""Unit tests for the causal streaming odometry engine.

The network is replaced by a *replay* stub that answers with the exact local
poses of a synthetic trajectory, so the tests validate the streaming math itself:
window anchoring, world-frame composition, causality (truncation invariance) and
stride amortisation — not the learned weights.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lingbot_mono_vo.geometry.rotation6d import mat_to_rot6d
from lingbot_mono_vo.runtime.streaming_vo import StreamingConfig, StreamingVO
from lingbot_mono_vo.runtime.trajectory import path_length, pose_to_quat_xyzw, to_tum


def _yaw(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _synthetic_trajectory(n: int = 24, radius: float = 2.0, height: float = 0.32) -> np.ndarray:
    """Camera walking a circle, yawed along the tangent (OpenCV: X right, Y down, Z fwd)."""
    poses = []
    for k in range(n):
        th = 2.0 * np.pi * k / max(n, 1)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _yaw(th + np.pi / 2.0)
        T[:3, 3] = (radius * np.sin(th), height, radius * np.cos(th) - radius)
        poses.append(T)
    return np.stack(poses)


class _ReplayModel(torch.nn.Module):
    """Returns the exact local pose of every frame in the window.

    The global frame index of each frame is smuggled in through pixel (0, 0) of
    channel 0, which is why the tests feed pre-encoded tensors via
    ``push_encoded``.
    """

    def __init__(self, T_gt: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("T", torch.as_tensor(T_gt, dtype=torch.float64))
        self.calls: list[tuple[int, ...]] = []

    def forward(self, clip: torch.Tensor, run_depth: bool = False):
        idx = clip[0, :, 0, 0, 0].detach().cpu().numpy().astype(int)
        self.calls.append(tuple(int(i) for i in idx))
        T0_inv = torch.linalg.inv(self.T[int(idx[0])])
        rows = []
        for i in idx:
            local = T0_inv @ self.T[int(i)]
            rows.append(torch.cat([local[:3, 3], mat_to_rot6d(local[:3, :3])]))
        return {"pose9d": torch.stack(rows).unsqueeze(0).to(clip.dtype)}


def _encoded(index: int, hw: tuple[int, int] = (28, 28)) -> torch.Tensor:
    frame = torch.zeros(5, *hw, dtype=torch.float32)
    frame[0, 0, 0] = float(index)
    return frame


def _make_vo(T_gt: np.ndarray, window: int, stride: int = 1) -> StreamingVO:
    model = _ReplayModel(T_gt)
    cfg = StreamingConfig(window=window, stride=stride, hw=(28, 28), use_bf16=False)
    return StreamingVO(model, cfg, device="cpu")


def _aligned(T_gt: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njk->nik", np.linalg.inv(T_gt[0]), T_gt)


@pytest.mark.parametrize("window,stride", [(32, 1), (8, 1), (8, 4), (4, 1)])
def test_streaming_matches_ground_truth(window: int, stride: int) -> None:
    T_gt = _synthetic_trajectory(24)
    vo = _make_vo(T_gt, window=window, stride=stride)
    for i in range(len(T_gt)):
        vo.push_encoded(_encoded(i))
    vo.flush()

    poses = vo.poses
    assert poses.shape == (len(T_gt), 4, 4), "every frame must be emitted exactly once"
    assert vo.num_frames == len(T_gt) and vo.num_emitted == len(T_gt)

    expected = _aligned(T_gt)
    err = np.abs(poses.astype(np.float64) - expected).max()
    assert err < 1e-4, f"streaming trajectory drifted from ground truth by {err:.2e}"


def test_window_anchor_composition_is_continuous() -> None:
    """No reset at window boundaries: consecutive poses differ smoothly."""
    T_gt = _synthetic_trajectory(40)
    vo = _make_vo(T_gt, window=8, stride=1)
    for i in range(len(T_gt)):
        vo.push_encoded(_encoded(i))
    vo.flush()

    steps = np.linalg.norm(np.diff(vo.poses[:, :3, 3], axis=0), axis=-1)
    gt_steps = np.linalg.norm(np.diff(_aligned(T_gt)[:, :3, 3], axis=0), axis=-1)
    assert np.allclose(steps, gt_steps, atol=1e-4), "window boundary introduced a jump"
    assert steps.max() < 0.6, "unexpected discontinuity in odometry"


def test_stride_one_is_causal_under_truncation() -> None:
    """Pose of frame t must not depend on frames > t (strict odometry contract)."""
    T_gt = _synthetic_trajectory(16)
    full = _make_vo(T_gt, window=4, stride=1)
    for i in range(16):
        full.push_encoded(_encoded(i))
    full.flush()

    truncated = _make_vo(T_gt, window=4, stride=1)
    for i in range(15):
        truncated.push_encoded(_encoded(i))
    truncated.flush()

    assert np.allclose(full.poses[:15], truncated.poses[:15], atol=1e-6), (
        "removing the last frame changed earlier poses -> future leakage"
    )


def test_pose_is_emitted_lazily_but_eventually() -> None:
    T_gt = _synthetic_trajectory(10)
    vo = _make_vo(T_gt, window=4, stride=4)
    emitted = 0
    for i in range(10):
        emitted += vo.push_encoded(_encoded(i))
    assert emitted == 8, "stride=4 should emit two blocks of four frames"
    assert vo.pending() == 2
    vo.flush()
    assert vo.num_emitted == 10 and vo.pending() == 0


def test_first_pose_is_identity() -> None:
    T_gt = _synthetic_trajectory(6)
    vo = _make_vo(T_gt, window=4)
    vo.push_encoded(_encoded(0))
    assert np.allclose(vo.poses[0], np.eye(4), atol=1e-6)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        StreamingConfig(window=0).validate()
    with pytest.raises(ValueError):
        StreamingConfig(window=4, stride=8).validate()
    with pytest.raises(ValueError):
        StreamingConfig(hw=(250, 448)).validate()  # 250 not divisible by 14
    with pytest.raises(ValueError):
        StreamingConfig(hw=(252, 450)).validate()  # 450 not divisible by 4


def test_relative_motion_and_trajectory_io(tmp_path) -> None:
    T_gt = _synthetic_trajectory(12)
    vo = _make_vo(T_gt, window=4)
    for i in range(len(T_gt)):
        vo.push_encoded(_encoded(i))
    rel = vo.relative_motion()
    assert rel.shape == (11, 4, 4)

    poses = vo.poses
    assert path_length(poses) > 0.0
    q = pose_to_quat_xyzw(poses[0])
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6

    lines = to_tum(poses).strip().splitlines()
    assert len(lines) == len(poses) and len(lines[0].split()) == 8
