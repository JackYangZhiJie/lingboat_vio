"""TUM RGB-D fetch/convert helpers, verified on a synthetic on-disk sequence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from scripts.dataset.download.fetch_tum_samples import (  # noqa: E402
    DEPTH_SCALE,
    export_frames,
    export_shard,
    read_groundtruth,
    _tum_pose_to_matrix,
)


def _fake_sequence(root: Path, frames: int = 20, h: int = 48, w: int = 64, depth_m: float = 2.5) -> Path:
    """Write a minimal TUM-layout sequence: rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt."""
    seq = root / "rgbd_dataset_freiburg2_pioneer_slam"
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir(parents=True)

    rgb_lines: List[str] = ["# timestamp filename"]
    depth_lines: List[str] = ["# timestamp filename"]
    gt_lines: List[str] = ["# timestamp tx ty tz qx qy qz qw"]
    depth_raw = np.full((h, w), int(depth_m * DEPTH_SCALE), dtype=np.uint16)

    for i in range(frames):
        ts = round(i * 0.1, 6)
        rgb_rel = f"rgb/{ts:.6f}.png"
        depth_rel = f"depth/{ts:.6f}.png"
        cv2.imwrite(str(seq / rgb_rel), np.full((h, w, 3), i * 5, np.uint8))
        cv2.imwrite(str(seq / depth_rel), depth_raw)
        rgb_lines.append(f"{ts:.6f} {rgb_rel}")
        depth_lines.append(f"{ts:.6f} {depth_rel}")
        # identity rotation, moving along +x at 0.1 m per frame (真值 c2w)
        gt_lines.append(f"{ts:.6f} {i * 0.1:.6f} 0 0 0 0 0 1")

    (seq / "rgb.txt").write_text("\n".join(rgb_lines) + "\n", encoding="utf-8")
    (seq / "depth.txt").write_text("\n".join(depth_lines) + "\n", encoding="utf-8")
    (seq / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    return seq


def test_quaternion_identity_and_90deg() -> None:
    np.testing.assert_allclose(_tum_pose_to_matrix([1.0, 2.0, 3.0, 0, 0, 0, 1]), np.vstack([np.c_[np.eye(3), [1, 2, 3]], [0, 0, 0, 1]]))
    half = math.sqrt(0.5)
    rot = _tum_pose_to_matrix([0, 0, 0, 0, 0, half, half])[:3, :3]
    np.testing.assert_allclose(rot @ np.array([1.0, 0, 0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_read_groundtruth_preserves_translation(tmp_path: Path) -> None:
    seq = _fake_sequence(tmp_path)
    stamps, poses = read_groundtruth(seq)
    assert len(stamps) == 20 and poses.shape == (20, 4, 4)
    assert poses[-1][0, 3] == pytest.approx(1.9, abs=1e-6)


def test_export_shard_schema_and_metric_depth(tmp_path: Path) -> None:
    seq = _fake_sequence(tmp_path, frames=20, h=48, w=64, depth_m=2.5)
    out = tmp_path / "tum_test.npz"
    stats = export_shard(seq, out, fps=10.0, depth_stride=4)

    with np.load(out) as data:
        assert data["images"].dtype == np.uint8
        assert data["depth_metric"].shape[0] == data["images"].shape[0]
        assert data["depth_metric"].shape[1:] == (48 // 4, 64 // 4)
        assert data["depth_metric"].dtype == np.float16
        np.testing.assert_allclose(float(data["depth_metric"].mean()), 2.5, rtol=1e-3)
        assert data["intrinsics"].shape == (data["images"].shape[0], 4)
        np.testing.assert_allclose(data["intrinsics"][0][:2], [520.908620, 521.007327])
        assert bool(np.asarray(data["scale_valid"]).reshape(-1)[0]) is True
        assert data["pose_c2w_metric"].shape[1:] == (4, 4)
        assert data["timestamps"].ndim == 1

    assert stats["frames"] >= 8
    assert stats["length_m"] > 0


def test_export_frames_is_uniform_and_numbered(tmp_path: Path) -> None:
    seq = _fake_sequence(tmp_path, frames=20)
    out_dir = tmp_path / "frames"
    count = export_frames(seq, out_dir, fps=10.0)
    assert count >= 8
    names = sorted(p.name for p in out_dir.glob("*.png"))
    assert names[0] == "frame_000000.png"
    assert len(names) == count


def test_export_frames_refuses_non_empty_dir(tmp_path: Path) -> None:
    seq = _fake_sequence(tmp_path)
    out_dir = tmp_path / "frames"
    out_dir.mkdir()
    (out_dir / "stale.png").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        export_frames(seq, out_dir, fps=10.0)
