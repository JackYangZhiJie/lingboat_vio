"""convert_tum.py: TUM RGB-D sequence folder -> training shard (synthetic, no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dataset" / "convert" / "convert_tum.py"
TRAIN_TOOLS = ROOT / "scripts" / "dataset" / "validate" / "dataset_train_tools.py"


def _load():
    spec = importlib.util.spec_from_file_location("convert_tum", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_train_tools():
    spec = importlib.util.spec_from_file_location("dataset_train_tools_tum", TRAIN_TOOLS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_seq(root: Path, name: str, frames: int = 12) -> Path:
    import cv2

    seq = root / name
    (seq / "rgb").mkdir(parents=True)
    (seq / "depth").mkdir()
    rgb_lines: list[str] = []
    depth_lines: list[str] = []
    gt_lines: list[str] = []
    for i in range(frames):
        ts = 0.1 * i
        rgb_rel = f"rgb/{i:06d}.png"
        depth_rel = f"depth/{i:06d}.png"
        image = np.full((12, 16, 3), i * 10, dtype=np.uint8)
        depth = np.full((12, 16), 5000, dtype=np.uint16)  # 5000 mm = 1 m
        assert cv2.imwrite(str(seq / rgb_rel), image)
        assert cv2.imwrite(str(seq / depth_rel), depth)
        rgb_lines.append(f"{ts:.6f} {rgb_rel}")
        depth_lines.append(f"{ts:.6f} {depth_rel}")
        gt_lines.append(f"{ts:.6f} {ts:.6f} 0 0 0 0 0 1")
    (seq / "rgb.txt").write_text("\n".join(rgb_lines) + "\n", encoding="utf-8")
    (seq / "depth.txt").write_text("\n".join(depth_lines) + "\n", encoding="utf-8")
    (seq / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    return seq


def test_convert_tum_writes_training_shard(tmp_path: Path) -> None:
    mod = _load()
    seq = _write_seq(tmp_path, "rgbd_dataset_freiburg2_pioneer_slam")
    out = tmp_path / "processed"

    assert mod.main(["--seq-dir", str(seq), "--out-dir", str(out)]) == 0

    shard = out / "tum_pioneer_slam.npz"
    assert shard.is_file()
    with np.load(shard) as data:
        assert {
            "images",
            "intrinsics",
            "pose_c2w_metric",
            "depth_metric",
            "depth_conf",
            "scale_valid",
            "timestamps",
        } <= set(data.files)
        images = data["images"]
        assert images.ndim == 4 and images.shape[1:] == (12, 16, 3)
        assert len(data["pose_c2w_metric"]) == len(images)
        assert np.allclose(
            data["intrinsics"][0],
            [520.908620, 521.007327, 325.141442, 249.701764],
        )
        assert bool(data["scale_valid"]) is True
        assert data["depth_metric"].shape[1:] == (3, 4)
        assert np.allclose(data["depth_metric"].astype(np.float32), 1.0)
        assert len(data["timestamps"]) == len(images)


def test_convert_tum_refuses_existing_shard_without_overwrite(tmp_path: Path) -> None:
    mod = _load()
    seq = _write_seq(tmp_path, "rgbd_dataset_freiburg2_pioneer_slam")
    out = tmp_path / "processed"

    assert mod.main(["--seq-dir", str(seq), "--out-dir", str(out)]) == 0
    assert mod.main(["--seq-dir", str(seq), "--out-dir", str(out)]) == 2
    assert mod.main(["--seq-dir", str(seq), "--out-dir", str(out), "--overwrite"]) == 0


def test_convert_tum_unknown_folder_needs_camera(tmp_path: Path) -> None:
    mod = _load()
    seq = _write_seq(tmp_path, "my_robot_slam")
    out = tmp_path / "processed"

    assert mod.main(["--seq-dir", str(seq), "--out-dir", str(out)]) == 2
    assert mod.main(
        ["--seq-dir", str(seq), "--out-dir", str(out), "--camera", "freiburg1"]
    ) == 0
    with np.load(out / "my_robot_slam.npz") as data:
        assert np.isclose(data["intrinsics"][0][0], 517.306408)


def test_convert_tum_rejects_non_tum_folder(tmp_path: Path) -> None:
    mod = _load()
    seq = tmp_path / "rgbd_dataset_freiburg2_pioneer_slam"
    seq.mkdir(parents=True)
    assert mod.main(["--seq-dir", str(seq), "--out-dir", str(tmp_path / "processed")]) == 2


def test_plot_tum_main_exports_gt(tmp_path: Path) -> None:
    tools = _load_train_tools()
    _write_seq(tmp_path / "data", "rgbd_dataset_freiburg2_pioneer_slam")

    rc = tools.plot_tum_main(
        tmp_path / "train",
        [
            "--data-dir", str(tmp_path / "data"),
            "--gt-dir", str(tmp_path / "gt"),
            "--out-dir", str(tmp_path / "plots"),
            "--no-plot",
        ],
    )
    assert rc == 0
    npz = tmp_path / "gt" / "tum_pioneer_slam" / "trajectory.npz"
    assert npz.is_file()
    with np.load(npz) as data:
        assert len(data["pose_c2w_metric"]) == 12
