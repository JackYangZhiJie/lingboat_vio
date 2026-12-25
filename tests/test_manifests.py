"""Manifest edge cases: 1 shard (empty val), 2 shards (must keep 1 val), empty files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lingbot_mono_vo.data.dataset import FoldbackSequenceDataset, build_manifest, read_manifest_paths


def _make_shard(path: Path, frames: int = 8, h: int = 28, w: int = 28) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = frames
    rng = np.random.default_rng(0)
    np.savez_compressed(
        path,
        images=rng.integers(0, 255, (s, h, w, 3), dtype=np.uint8),
        intrinsics=np.tile(np.array([20.0, 20.0, w / 2, h / 2], np.float32), (s, 1)),
        pose_c2w_metric=np.tile(np.eye(4, dtype=np.float32), (s, 1, 1)),
        depth_metric=np.ones((s, h // 4, w // 4), np.float16),
        depth_conf=np.ones((s, h // 4, w // 4), np.float16),
        scale_valid=np.array(True),
    )
    return path


def _make_trajectory_only(path: Path, frames: int = 8) -> Path:
    """Same shape as ``stitch_trajectories.py`` output: poses only, no RGB/depth."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        pose_c2w_metric=np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1)),
    )
    return path


def test_single_shard_produces_empty_val_without_crashing(tmp_path: Path) -> None:
    _make_shard(tmp_path / "seq_0.npz")
    out = build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.1)
    assert out["train"] and not out["val"]
    assert read_manifest_paths(tmp_path / "val_manifest.json") == []
    assert len(read_manifest_paths(tmp_path / "train_manifest.json")) == 1


@pytest.mark.parametrize("count", [2, 3, 4])
def test_small_splits_still_get_one_val(tmp_path: Path, count: int) -> None:
    for i in range(count):
        _make_shard(tmp_path / f"seq_{i:02d}.npz")
    out = build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.1)
    assert len(out["val"]) == 1, "round(n*0.1) would be 0 here; must clamp to >= 1"
    assert len(out["train"]) == count - 1


def test_empty_manifest_file_returns_empty_list(tmp_path: Path) -> None:
    manifest = tmp_path / "val_manifest.json"
    manifest.write_text(json.dumps({"sequences": []}), encoding="utf-8")
    assert read_manifest_paths(manifest) == []


def test_stale_relative_path_falls_back_to_manifest_dir(tmp_path: Path) -> None:
    """A manifest built elsewhere may store a relative path that no longer resolves."""
    _make_shard(tmp_path / "seq_a.npz")
    manifest = tmp_path / "train_manifest.json"
    manifest.write_text(
        json.dumps({"sequences": ["old/cwd/seq_a.npz"]}), encoding="utf-8"
    )
    assert read_manifest_paths(manifest) == [str(tmp_path / "seq_a.npz")]


def test_stale_absolute_path_falls_back_to_manifest_dir(tmp_path: Path) -> None:
    """Absolute paths from another machine (e.g. local server -> Colab) resolve to sibling shards."""
    _make_shard(tmp_path / "tg_abandonedcable_p1.npz")
    manifest = tmp_path / "train_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "sequences": [
                    "/home/other_host/lingbot_mono_vo/data/processed/tg_abandonedcable_p1.npz"
                ]
            }
        ),
        encoding="utf-8",
    )
    assert read_manifest_paths(manifest) == [str(tmp_path / "tg_abandonedcable_p1.npz")]


def test_dataset_rejects_empty_manifest_with_actionable_message(tmp_path: Path) -> None:
    manifest = tmp_path / "val_manifest.json"
    manifest.write_text(json.dumps({"sequences": []}), encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        FoldbackSequenceDataset(manifest_path=manifest, seq_len=4, target_hw=(28, 28))
    message = str(excinfo.value)
    assert "no sequence paths" in message
    assert "build_manifest" in message or "回退" in message


def test_missing_manifest_points_at_the_right_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        read_manifest_paths(tmp_path / "train_manifest.json")
    assert "build_manifest.py" in str(excinfo.value)


def test_build_manifest_skips_trajectory_only_npz(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A stitched teacher trajectory next to the shards must not enter the manifest."""
    _make_shard(tmp_path / "seq_real.npz")
    _make_trajectory_only(tmp_path / "tg_p1004_teacher.npz")

    out = build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.0)

    assert [Path(p).name for p in out["train"]] == ["seq_real.npz"]
    assert out["val"] == []
    printed = capsys.readouterr().out
    assert "tg_p1004_teacher.npz" in printed
    assert "images" in printed


def test_build_manifest_rejects_directory_with_no_training_shards(tmp_path: Path) -> None:
    _make_trajectory_only(tmp_path / "tg_p1004_teacher.npz")
    with pytest.raises(FileNotFoundError) as excinfo:
        build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.0)
    message = str(excinfo.value)
    assert "images" in message
    assert "stitch_trajectories" in message


def test_trajectory_group_only_strips_short_part_suffixes() -> None:
    from lingbot_mono_vo.data.dataset import trajectory_group

    assert trajectory_group("data/processed/tg_x_p3.npz") == "tg_x"
    assert trajectory_group("data/processed/tg_x.npz") == "tg_x"
    # `..._p1000` is a P#### sequence id, never a split part
    assert trajectory_group("tg_x_p1000.npz") == "tg_x_p1000"


def test_parts_of_one_trajectory_never_cross_train_val(tmp_path: Path) -> None:
    """``trajA_p1..p4`` share scene/motion -> splitting them would leak into val."""
    for name in ("trajA_p1", "trajA_p2", "trajA_p3", "trajA_p4", "trajB", "trajC"):
        _make_shard(tmp_path / f"{name}.npz")

    out = build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.34)

    def group(path: str) -> str:
        return Path(path).stem.split("_p")[0]

    val_groups = {group(p) for p in out["val"]}
    train_groups = {group(p) for p in out["train"]}
    assert val_groups and train_groups
    assert not (val_groups & train_groups)
    assert {Path(p).name for p in out["val"]} == {"trajB.npz", "trajC.npz"}
    assert len(out["train"]) == 4  # the whole trajA stays together


def test_single_trajectory_still_gets_val_but_warns(tmp_path: Path, capsys) -> None:
    for i in (1, 2, 3):
        _make_shard(tmp_path / f"trajA_p{i}.npz")

    out = build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.34)

    assert len(out["val"]) == 1 and len(out["train"]) == 2
    assert "无法做轨迹级隔离" in capsys.readouterr().out


def test_base_shard_beside_its_own_parts_is_rejected(tmp_path: Path) -> None:
    """An original file left next to its parts would supervise every frame twice."""
    _make_shard(tmp_path / "trajA.npz")
    _make_shard(tmp_path / "trajA_p1.npz")

    with pytest.raises(ValueError) as excinfo:
        build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.2)

    message = str(excinfo.value)
    assert "重复监督" in message
    assert "trajA.npz" in message and "trajA_p1.npz" in message
    assert "processed_unsplit" in message


def test_dataset_getitem_explains_missing_images(tmp_path: Path) -> None:
    """Defence in depth: a stale manifest must fail with an actionable message."""
    traj = _make_trajectory_only(tmp_path / "tg_p1004_teacher.npz")
    manifest = tmp_path / "train_manifest.json"
    manifest.write_text(json.dumps({"sequences": [str(traj)]}), encoding="utf-8")
    dataset = FoldbackSequenceDataset(manifest_path=manifest, seq_len=4, target_hw=(28, 28))

    with pytest.raises(ValueError) as excinfo:
        dataset[0]
    message = str(excinfo.value)
    assert "images" in message
    assert "build_manifest" in message
