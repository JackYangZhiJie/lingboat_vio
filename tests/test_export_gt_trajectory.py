"""Dataset-native GT export: TartanGround / TUM / GrandTour / shard (no network)."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "convert" / "export_gt_trajectory.py"


def _load():
    spec = importlib.util.spec_from_file_location("export_gt_trajectory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


POSE_ROWS = "0 0 0 0 0 0 1\n1 2 3 0 0 0 1\n2 4 6 0 0 0 1\n"


def test_read_tartan_pose7_prefers_file_then_metadata_zip(tmp_path: Path) -> None:
    mod = _load()
    seq = tmp_path / "P0000"
    seq.mkdir()
    (seq / "pose_lcam_front.txt").write_text(POSE_ROWS, encoding="utf-8")

    rows, origin = mod.read_tartan_pose7(seq)
    assert rows.shape == (3, 7)
    assert "pose_lcam_front.txt" in origin

    (seq / "pose_lcam_front.txt").unlink()
    with zipfile.ZipFile(seq / "metadata.zip", "w") as zf:
        zf.writestr("pose_lcam_front.txt", POSE_ROWS)
    rows_zip, origin_zip = mod.read_tartan_pose7(seq)
    assert np.allclose(rows, rows_zip)
    assert "metadata.zip" in origin_zip


def test_tartan_pose_forward_axis_becomes_opencv_z() -> None:
    mod = _load()
    pose = mod.pose7_to_c2w(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]))
    # translation stays in NED world; rotation maps camera +Z (forward) onto NED +X
    assert np.allclose(pose[:3, 3], [1.0, 2.0, 3.0])
    assert np.allclose(pose[:3, :3] @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])


def test_load_tartanground_uses_metadata_time_step_and_exports_files(tmp_path: Path) -> None:
    mod = _load()
    seq = tmp_path / "P0000"
    seq.mkdir()
    (seq / "pose_lcam_front.txt").write_text(POSE_ROWS, encoding="utf-8")
    (seq / "P0000_metadata.json").write_text('{"time_step": 0.5}', encoding="utf-8")

    poses, times, meta = mod.load_tartanground(seq)
    assert poses.shape == (3, 4, 4)
    assert np.allclose(times, [0.0, 0.5, 1.0])
    assert meta["fps"] == 2.0

    out = tmp_path / "gt"
    paths = mod.export("tartanground", out, seq_dir=seq)
    for key in ("npz", "csv", "tum", "json"):
        assert Path(paths[key]).is_file(), key
    with np.load(paths["npz"], allow_pickle=False) as data:
        assert data["pose_c2w_metric"].shape == (3, 4, 4)
        assert np.allclose(data["timestamps"], [0.0, 0.5, 1.0])


def test_tum_export_normalizes_timestamps_and_poses(tmp_path: Path) -> None:
    mod = _load()
    seq = tmp_path / "tum"
    seq.mkdir()
    (seq / "groundtruth.txt").write_text(
        "# timestamp tx ty tz qx qy qz qw\n"
        "1000.0 0 0 0 0 0 0 1\n"
        "1000.5 1 2 3 0 0 0 1\n",
        encoding="utf-8",
    )
    poses, times, meta = mod.load_tum(seq)
    assert np.allclose(times, [0.0, 0.5])
    assert np.allclose(poses[1, :3, 3], [1.0, 2.0, 3.0])
    assert meta["kind"] == "tum"


def test_grandtour_arrays_map_enu_to_opencv_world() -> None:
    mod = _load()
    positions = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    orientations = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    poses = mod.grandtour_arrays_to_c2w(positions, orientations)
    # ENU x=east stays x, ENU y=north becomes z, ENU z=up is dropped into -y
    assert np.allclose(poses[:, :3, 3], [[0, 0, 0], [10, 0, 0], [0, 0, 10]])
    assert np.allclose(poses[0, :3, :3], mod.ENU_TO_OPENCV)


def test_grandtour_quaternion_order_and_w2b() -> None:
    mod = _load()
    identity_xyzw = mod.quat_to_rot([0.0, 0.0, 0.0, 1.0], "xyzw")
    identity_wxyz = mod.quat_to_rot([1.0, 0.0, 0.0, 0.0], "wxyz")
    assert np.allclose(identity_xyzw, np.eye(3))
    assert np.allclose(identity_wxyz, np.eye(3))

    # 90 deg about ENU z (east->north): xyz=(0,0,sin45), w=cos45
    q = [0.0, 0.0, float(np.sqrt(0.5)), float(np.sqrt(0.5))]
    b2w = mod.quat_to_rot(q, "xyzw")
    w2b = mod.grandtour_arrays_to_c2w(
        np.zeros((1, 3)), np.asarray([q]), orien="w2b"
    )[0, :3, :3]
    assert np.allclose(w2b, mod.ENU_TO_OPENCV @ b2w.T)


def test_shard_export_roundtrip(tmp_path: Path) -> None:
    mod = _load()
    rng = np.random.default_rng(0)
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, :3, 3] = rng.normal(size=(4, 3))
    shard = tmp_path / "shard.npz"
    np.savez_compressed(shard, pose_c2w_metric=poses.astype(np.float32),
                        timestamps=np.arange(4, dtype=np.float64) / 10.0)

    loaded, times, meta = mod.load_shard(shard)
    assert np.allclose(loaded, poses)
    assert np.allclose(times, [0.0, 0.1, 0.2, 0.3])
    assert meta["pose_key"] == "pose_c2w_metric"

    paths = mod.export("shard", tmp_path / "gt", shard=shard)
    with np.load(paths["npz"], allow_pickle=False) as data:
        assert np.allclose(data["pose_c2w_metric"], poses.astype(np.float32))


def test_cli_missing_source_returns_2(tmp_path: Path) -> None:
    mod = _load()
    rc = mod.main([
        "--kind", "tartanground",
        "--seq-dir", str(tmp_path / "does_not_exist"),
        "--out-dir", str(tmp_path / "gt"),
    ])
    assert rc == 2
