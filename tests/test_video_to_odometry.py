"""Tests for the video -> odometry convenience wrapper (no torch / GPU needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test" / "odometry" / "video_to_odometry.py"


def _load():
    spec = importlib.util.spec_from_file_location("video_to_odometry", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_discover_accepts_directory_and_skips_non_videos(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "seq_b.mp4").write_bytes(b"x")
    (videos / "seq_a.MOV").write_bytes(b"x")
    (videos / "notes.txt").write_text("x")

    jobs = _load().discover([str(videos)], videos)
    assert [name for name, _ in jobs] == ["seq_a", "seq_b"]


def test_discover_resolves_bare_sequence_name(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    videos.mkdir()
    target = videos / "seq_0001.mp4"
    target.write_bytes(b"x")

    jobs = _load().discover(["seq_0001"], videos)
    assert jobs == [("seq_0001", target.resolve())]


def test_discover_accepts_shard_only_sequence_name(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    shards = tmp_path / "processed"
    videos.mkdir()
    shards.mkdir()
    (shards / "tg_p0000.npz").write_bytes(b"x")

    jobs = _load().discover(["tg_p0000"], videos, shards)
    assert jobs == [("tg_p0000", None)]


def test_discover_rejects_unknown_name(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    shards = tmp_path / "processed"
    videos.mkdir()
    shards.mkdir()

    with pytest.raises(SystemExit):
        _load().discover(["nope"], videos, shards)


def test_discover_rejects_duplicate_stems(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "seq.mp4").write_bytes(b"x")
    (b / "seq.mp4").write_bytes(b"x")

    with pytest.raises(SystemExit):
        _load().discover([str(a), str(b)], tmp_path)


def test_build_odom_cmd_passes_flags(tmp_path: Path) -> None:
    mod = _load()
    args = SimpleNamespace(
        ckpt=tmp_path / "best.pt",
        model_config=tmp_path / "model.yaml",
        train_config=tmp_path / "train.yaml",
        calib=tmp_path / "calib.yaml",
        fps=10.0,
        mode="incremental",
        scale_factor=1.0,
        max_segment_frames=24,
        max_frames=120,
        t_base_cam=True,
        keyframe_gating=True,
        plot=False,
    )
    cmd = mod.build_odom_cmd("python", "--images", tmp_path / "frames", tmp_path / "out", args)

    assert cmd[1].endswith("run_odometry.py")
    assert "--images" in cmd and str(tmp_path / "frames") in cmd
    assert "--shard" not in cmd
    assert "--t-base-cam" in cmd and "--keyframe-gating" in cmd
    assert "--max-segment-frames" in cmd and cmd[cmd.index("--max-segment-frames") + 1] == "24"
    assert "--max-frames" in cmd and cmd[cmd.index("--max-frames") + 1] == "120"
    assert "--plot" not in cmd


def test_build_odom_cmd_shard_mode_drops_images_and_max_frames(tmp_path: Path) -> None:
    mod = _load()
    args = SimpleNamespace(
        ckpt=tmp_path / "best.pt",
        model_config=tmp_path / "model.yaml",
        train_config=tmp_path / "train.yaml",
        calib=tmp_path / "calib.yaml",
        fps=10.0,
        mode="incremental",
        scale_factor=1.0,
        max_segment_frames=0,
        max_frames=120,
        t_base_cam=False,
        keyframe_gating=False,
        plot=True,
    )
    shard = tmp_path / "seq.npz"
    cmd = mod.build_odom_cmd("python", "--shard", shard, tmp_path / "out", args)

    assert "--shard" in cmd and str(shard) in cmd
    assert "--images" not in cmd
    assert "--max-frames" not in cmd, "shard 模式不应再传 --max-frames"
    assert "--plot" in cmd
    assert cmd[cmd.index("--plot-name") + 1] == "model_odometry.png"


def test_build_odom_cmd_images_with_gt_shard_only_adds_gt_shard(tmp_path: Path) -> None:
    mod = _load()
    args = SimpleNamespace(
        ckpt=tmp_path / "best.pt",
        model_config=tmp_path / "model.yaml",
        train_config=tmp_path / "train.yaml",
        calib=tmp_path / "calib.yaml",
        fps=10.0,
        mode="incremental",
        scale_factor=1.0,
        max_segment_frames=32,
        max_frames=0,
        t_base_cam=False,
        keyframe_gating=False,
        plot=True,
    )
    gt_shard = tmp_path / "processed" / "seq.npz"
    cmd = mod.build_odom_cmd(
        "python", "--images", tmp_path / "frames", tmp_path / "out", args, gt_shard=gt_shard
    )

    assert "--images" in cmd and "--shard" not in cmd
    assert "--gt-shard" in cmd and str(gt_shard) in cmd
    assert "--max-segment-frames" in cmd and cmd[cmd.index("--max-segment-frames") + 1] == "32"
    assert "--max-frames" not in cmd, "max_frames=0 不应传 --max-frames"


def test_select_source_auto_shard_only_sequence_uses_shard(tmp_path: Path) -> None:
    mod = _load()
    shard_dir = tmp_path / "processed"
    shard_dir.mkdir()
    (shard_dir / "seq_a.npz").write_bytes(b"x")

    flag, path, needs_frames, gt_shard = mod.select_source(
        "seq_a", shard_dir, tmp_path / "frames", "auto"
    )
    assert flag == "--shard" and path == shard_dir / "seq_a.npz"
    assert not needs_frames and gt_shard is None


def test_select_source_auto_video_uses_images_with_shard_as_gt(tmp_path: Path) -> None:
    mod = _load()
    shard_dir = tmp_path / "processed"
    shard_dir.mkdir()
    shard = shard_dir / "seq_a.npz"
    shard.write_bytes(b"x")
    frames_dir = tmp_path / "frames" / "seq_a"

    flag, path, needs_frames, gt_shard = mod.select_source(
        "seq_a", shard_dir, frames_dir, "auto", video_available=True
    )
    assert flag == "--images" and path == frames_dir and needs_frames
    assert gt_shard == shard

    frames_dir.mkdir(parents=True)
    (frames_dir / "000001.jpg").write_bytes(b"x")
    flag, _, needs_frames, gt_shard = mod.select_source(
        "seq_a", shard_dir, frames_dir, "auto", video_available=True
    )
    assert flag == "--images" and not needs_frames and gt_shard == shard


def test_select_source_images_ignores_shard_and_auto_without_shard_needs_frames(tmp_path: Path) -> None:
    mod = _load()
    shard_dir = tmp_path / "processed"
    shard_dir.mkdir()
    (shard_dir / "seq_a.npz").write_bytes(b"x")
    frames_dir = tmp_path / "frames" / "seq_a"

    flag, path, needs_frames, gt_shard = mod.select_source(
        "seq_a", shard_dir, frames_dir, "images", video_available=True
    )
    assert flag == "--images" and path == frames_dir and needs_frames and gt_shard is None

    flag, path, needs_frames, gt_shard = mod.select_source(
        "seq_b", shard_dir, tmp_path / "frames" / "seq_b", "auto", video_available=True
    )
    assert flag == "--images" and needs_frames and gt_shard is None


def test_select_source_forced_shard_requires_file(tmp_path: Path) -> None:
    mod = _load()
    with pytest.raises(FileNotFoundError):
        mod.select_source("missing", tmp_path, tmp_path / "frames", "shard")


def test_dry_run_resolves_runtime_defaults_from_calib_yaml(tmp_path: Path, monkeypatch, capsys) -> None:
    mod = _load()
    video = tmp_path / "seq.mp4"
    video.write_bytes(b"x")
    calib = tmp_path / "calib.yaml"
    calib.write_text(
        "runtime:\n  scale_factor: 1.05\n  max_segment_frames: 24\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "video_to_odometry", str(video), "--ckpt", str(tmp_path / "best.pt"),
            "--calib", str(calib), "--source", "images", "--dry-run",
        ],
    )

    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "scale_factor=1.05" in out and "max_segment_frames=24" in out
    odom_line = next(line for line in out.splitlines() if "run_odometry.py" in line)
    assert "--scale-factor 1.05" in odom_line
    assert "--max-segment-frames 24" in odom_line


def test_dry_run_cli_overrides_yaml_runtime_options(tmp_path: Path, monkeypatch, capsys) -> None:
    mod = _load()
    video = tmp_path / "seq.mp4"
    video.write_bytes(b"x")
    calib = tmp_path / "calib.yaml"
    calib.write_text(
        "runtime:\n  scale_factor: 1.05\n  max_segment_frames: 24\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "video_to_odometry", str(video), "--ckpt", str(tmp_path / "best.pt"),
            "--calib", str(calib), "--source", "images", "--scale-factor", "1.0",
            "--max-segment-frames", "0", "--dry-run",
        ],
    )

    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "scale_factor=1" in out and "max_segment_frames=0" in out
    odom_line = next(line for line in out.splitlines() if "run_odometry.py" in line)
    assert "--max-segment-frames" not in odom_line


def test_count_frames_counts_only_images(tmp_path: Path) -> None:
    mod = _load()
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "000000.png").write_bytes(b"x")
    (frames / "000001.jpg").write_bytes(b"x")
    (frames / "log.txt").write_text("x")

    assert mod.count_frames(frames) == 2
    assert mod.has_frames(frames)
    assert not mod.has_frames(tmp_path / "missing")
