"""TartanGround GT shard builder: pose convention, depth decoding, full-frame usage."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "convert" / "convert_tartan_gt.py"


def _load():
    spec = importlib.util.spec_from_file_location("convert_tartan_gt", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_depth_png(path: Path, depth: np.ndarray) -> None:
    """Encode metres as float32 little-endian inside a BGRA PNG (dataset convention)."""
    packed = np.frombuffer(depth.astype("<f4").tobytes(), dtype=np.uint8).reshape(*depth.shape, 4)
    assert cv2.imwrite(str(path), packed)


def _make_sequence(root: Path, frames: int = 8, size: int = 64) -> Path:
    seq = root / "P9999"
    img_dir = seq / "image_lcam_front"
    depth_dir = seq / "depth_lcam_front"
    img_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(frames):
        img = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        assert cv2.imwrite(str(img_dir / f"{i:06d}_lcam_front.png"), img)
        depth = np.full((size, size), 5.0 + 0.01 * i, np.float32)
        depth[: size // 4] = 2000.0  # sky
        _write_depth_png(depth_dir / f"{i:06d}_lcam_front_depth.png", depth)
    lines = []
    for i in range(frames):
        # forward motion along world +x, yaw grows slightly
        lines.append(f"{0.4 * i:.6f} 0.0 0.0 0.0 0.0 {0.01 * i:.6f} 1.0")
    (seq / "pose_lcam_front.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return seq


def test_pose7_to_c2w_matches_ned_to_opencv_rotation() -> None:
    mod = _load()
    T = mod.pose7_to_c2w(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]))
    # identity NED rotation -> OpenCV axes: x_c=y_n, y_c=z_n, z_c=x_n
    expected = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    assert np.allclose(T[:3, :3], expected)
    assert np.allclose(T[:3, 3], [1.0, 2.0, 3.0])
    # OpenCV forward (z) must land on NED forward (x)
    forward_cv = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
    assert np.allclose(forward_cv, [1.0, 0.0, 0.0])


def test_decode_depth_roundtrip() -> None:
    mod = _load()
    depth = np.array([[0.5, 2.0], [8.25, 2048.0]], np.float32)
    ok, buf = cv2.imencode(".png", np.frombuffer(depth.astype("<f4").tobytes(), np.uint8).reshape(2, 2, 4))
    assert ok
    back = mod.decode_depth_png(buf.tobytes())
    assert back.shape == (2, 2)
    assert np.allclose(back, depth)


def test_build_shard_uses_every_frame_and_marks_metric(tmp_path: Path) -> None:
    mod = _load()
    seq_dir = _make_sequence(tmp_path, frames=8, size=64)
    out = tmp_path / "out" / "seq.npz"
    with mod.SequenceSource(seq_dir, "lcam_front") as src:
        stats = mod.build_shard(src, "seq", out, 90.0, 0, 0)
    data = np.load(out)
    assert data["images"].shape == (8, 64, 64, 3)
    assert data["depth_metric"].shape == (8, 16, 16)
    assert bool(data["scale_valid"]) is True
    # 64 px @ 90 deg -> f = 32, principal point centred
    assert np.allclose(data["intrinsics"][0], [32.0, 32.0, 32.0, 32.0])
    # sky rows are masked (conf 1.0) and their depth zeroed
    assert np.allclose(data["depth_conf"][0, :4], 1.0)
    assert float(data["depth_metric"][0, :4].max()) == 0.0
    assert float(data["depth_metric"][0, -1, -1]) == pytest.approx(5.0, abs=0.1)
    # forward motion in world +x must show up as world +x translation
    t = data["pose_c2w_metric"][:, :3, 3]
    assert np.allclose(t[:, 0], 0.4 * np.arange(8), atol=1e-5)
    assert stats["frames"] == 8


def test_frame_pose_count_mismatch_is_rejected(tmp_path: Path) -> None:
    mod = _load()
    seq_dir = _make_sequence(tmp_path, frames=4, size=32)
    (seq_dir / "pose_lcam_front.txt").write_text("0 0 0 0 0 0 1\n", encoding="utf-8")
    with mod.SequenceSource(seq_dir, "lcam_front") as src:
        with pytest.raises(SystemExit) as excinfo:
            mod.build_shard(src, "seq", tmp_path / "x.npz", 90.0, 0, 0)
    assert "不是同一条序列" in str(excinfo.value)


def test_rerun_with_different_split_removes_old_parts(tmp_path: Path) -> None:
    """Old parts of the same sequence would duplicate frames -> --overwrite clears them."""
    mod = _load()
    seq_dir = _make_sequence(tmp_path, frames=8, size=32)
    out = tmp_path / "out"
    base = ["--seq-dir", str(seq_dir), "--seq", "tg_x", "--out-dir", str(out)]

    assert mod.main(base + ["--frames-per-shard", "4"]) == 0
    assert sorted(p.name for p in out.glob("tg_x_p*.npz")) == ["tg_x_p1.npz", "tg_x_p2.npz"]

    assert mod.main(base + ["--overwrite"]) == 0  # one file again
    assert sorted(p.name for p in out.glob("tg_x_p*.npz")) == []
    assert (out / "tg_x.npz").is_file()


def test_stale_parts_never_touches_four_digit_sequence_ids(tmp_path: Path) -> None:
    mod = _load()
    for name in ("tg_a_p1.npz", "tg_a_p2.npz", "tg_a_p1000.npz", "other.npz"):
        (tmp_path / name).write_bytes(b"x")
    stale = mod.stale_parts(tmp_path, "tg_a", [tmp_path / "tg_a_p1.npz"])
    assert [p.name for p in stale] == ["tg_a_p2.npz"]
