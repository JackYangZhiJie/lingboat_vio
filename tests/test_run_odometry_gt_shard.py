"""run_odometry --images + --gt-shard: model input stays images, GT comes from shard."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test" / "odometry" / "run_odometry.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_odometry", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_load_gt_shard_reads_only_metadata_and_poses(tmp_path: Path) -> None:
    mod = _load()
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    poses[:, 0, 3] = [0.0, 1.0, 2.0]
    shard = tmp_path / "seq.npz"
    np.savez(
        shard,
        pose_c2w_metric=poses,
        images=np.zeros((3, 4, 4, 3), dtype=np.uint8),
        intrinsics=np.tile(np.array([100, 100, 2, 2], dtype=np.float32), (3, 1)),
        teacher_meta_json=np.array(json.dumps({"keyframe_policy": "uniform320"})),
        scale_valid=np.array(True),
    )

    gt, meta, valid = mod.load_gt_shard(shard)
    assert gt.shape == poses.shape
    assert np.allclose(gt[:, 0, 3], [0.0, 1.0, 2.0])
    assert meta["keyframe_policy"] == "uniform320"
    assert valid is True


def test_load_gt_shard_rejects_missing_pose_key(tmp_path: Path) -> None:
    mod = _load()
    shard = tmp_path / "bad.npz"
    np.savez(shard, images=np.zeros((1, 2, 2, 3), dtype=np.uint8))
    with pytest.raises(SystemExit):
        mod.load_gt_shard(shard)


def test_cli_rejects_gt_shard_without_images(monkeypatch) -> None:
    mod = _load()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_odometry.py", "--ckpt", "x.pt", "--shard", "a.npz", "--gt-shard", "b.npz"],
    )
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 2


def test_images_plus_gt_shard_main_writes_metrics_and_provenance(tmp_path: Path, monkeypatch) -> None:
    import cv2

    mod = _load()
    frames = tmp_path / "frames"
    frames.mkdir()
    for index in range(3):
        image = np.full((8, 12, 3), index * 10, dtype=np.uint8)
        assert cv2.imwrite(str(frames / f"{index:06d}.png"), image)

    calib = tmp_path / "calib.yaml"
    calib.write_text(
        "camera:\n  width: 12\n  height: 8\n  fx: 10.0\n  fy: 10.0\n  cx: 6.0\n  cy: 4.0\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"ckpt")
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text("model: {}\n", encoding="utf-8")
    train_cfg = tmp_path / "train.yaml"
    train_cfg.write_text("data:\n  train_resolutions: [[8, 12]]\n", encoding="utf-8")

    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    poses[:, 0, 3] = [0.0, 1.0, 2.0]
    shard = tmp_path / "gt.npz"
    np.savez(
        shard,
        pose_c2w_metric=poses,
        teacher_meta_json=np.array(json.dumps({"keyframe_policy": "uniform320"})),
        scale_valid=np.array(True),
    )

    class DummyVO:
        def __init__(self, model, cfg, device=None):
            self.cfg = cfg
            self.effective_scale = 1.0
            self.segments = 1
            self.keyframes_committed = 0
            self.forwards = 0

        def run_frames(self, images, intrinsics):
            count = sum(1 for _ in images)
            self.forwards = count
            out = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
            out[:, 0, 3] = np.arange(count, dtype=np.float32)
            return out

    monkeypatch.setattr(
        mod,
        "load_model",
        lambda *args, **kwargs: (
            object(),
            {},
            {"data": {"train_resolutions": [[8, 12]]}},
        ),
    )
    monkeypatch.setattr(mod, "StreamingVO", DummyVO)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_odometry.py",
            "--ckpt", str(ckpt),
            "--model-config", str(model_cfg),
            "--train-config", str(train_cfg),
            "--images", str(frames),
            "--gt-shard", str(shard),
            "--calib", str(calib),
            "--out-dir", str(out_dir),
            "--mode", "incremental",
        ],
    )

    assert mod.main() == 0
    summary = json.loads((out_dir / "trajectory_summary.json").read_text(encoding="utf-8"))
    assert summary["input_mode"] == "images"
    assert summary["intrinsics_source"].startswith("calib:")
    assert summary["gt_source"] == f"shard:{shard}"
    assert summary["se3_metric"]["pred_length_m"] == pytest.approx(2.0, abs=1e-6)
    assert summary["se3_metric"]["gt_length_m"] == pytest.approx(2.0, abs=1e-6)
    saved = np.load(out_dir / "trajectory.npz")
    assert np.allclose(saved["pose_c2w_metric"][:, 0, 3], [0.0, 1.0, 2.0])
