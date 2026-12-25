"""Batch orchestrator: discovery + per-sequence command planning (no ffmpeg / GPU needed)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts.dataset.convert.prepare_all import Job, build_steps, discover, expand_jobs


def _args(**over) -> argparse.Namespace:
    base = dict(
        fps=10.0,
        max_frames=0,
        teacher_repo=Path("/teacher"),
        conda_env="lingbot-map2",
        known_distance=None,
        metric_depth_model=None,
        skip_teacher=False,
        overwrite=False,
        split_over=0,
        split_part_size=300,
        segment_frames=0,
        segment_overlap=8,
        frames_dir=Path("/frames"),
        shard_dir=Path("/processed"),
        dry_run=False,
    )
    base.update(over)
    return argparse.Namespace(**base)


def _make_video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00")
    return path


def _make_frames(path: Path, count: int = 2) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (path / f"frame_{i:06d}.png").write_bytes(b"\x00")
    return path


def test_discover_merges_videos_and_frame_folders(tmp_path: Path) -> None:
    videos, frames = tmp_path / "videos", tmp_path / "frames"
    _make_video(videos / "seq_0000.mp4")
    _make_video(videos / "seq_0001.MOV")
    (frames / "seq_0000").mkdir(parents=True)      # same name as a video -> deduplicated
    _make_frames(frames / "tum_desk")              # frames only, no video

    jobs = discover(videos, frames, tmp_path / "processed", tmp_path / "teacher")
    names = [j.name for j in jobs]
    assert names == sorted(names)
    assert set(names) == {"seq_0000", "seq_0001", "tum_desk"}
    by_name = {j.name: j for j in jobs}
    assert by_name["seq_0000"].video is not None
    assert by_name["tum_desk"].video is None


def test_discover_only_filter(tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    _make_video(videos / "a.mp4")
    _make_video(videos / "b.mp4")
    jobs = discover(videos, tmp_path / "frames", tmp_path / "processed", tmp_path / "t", only=["b"])
    assert [j.name for j in jobs] == ["b"]


def test_discover_skips_original_when_split_enabled(tmp_path: Path) -> None:
    videos, frames = tmp_path / "videos", tmp_path / "frames"
    _make_video(videos / "s.mp4")
    _make_frames(frames / "s_p1")
    _make_frames(frames / "s_p2")
    jobs = discover(videos, frames, tmp_path / "processed", tmp_path / "t", split_enabled=True)
    assert [j.name for j in jobs] == ["s_p1", "s_p2"]


def test_discover_ignores_parts_without_split_flag(tmp_path: Path) -> None:
    videos, frames = tmp_path / "videos", tmp_path / "frames"
    _make_video(videos / "s.mp4")
    _make_frames(frames / "s_p1")
    _make_frames(frames / "s_p2")
    jobs = discover(videos, frames, tmp_path / "processed", tmp_path / "t")
    assert [j.name for j in jobs] == ["s"]


def test_discover_only_original_after_split_returns_parts(tmp_path: Path) -> None:
    videos, frames = tmp_path / "videos", tmp_path / "frames"
    _make_video(videos / "s.mp4")
    _make_frames(frames / "s_p1")
    _make_frames(frames / "s_p2")
    jobs = discover(videos, frames, tmp_path / "processed", tmp_path / "t", only=["s"],
                    split_enabled=True)
    assert [j.name for j in jobs] == ["s_p1", "s_p2"]


def test_steps_include_extract_when_frames_missing(tmp_path: Path) -> None:
    job = Job("s", _make_video(tmp_path / "videos/s.mp4"), tmp_path / "frames/s",
              tmp_path / "processed/s.npz", tmp_path / "teacher/outputs/s")
    cmds = [" ".join(c) for c in build_steps(job, _args(known_distance=10.0), overwrite=False)]
    assert len(cmds) == 3
    assert "extract_frames.py" in cmds[0] and "--fps 10.0" in cmds[0]
    assert "run_teacher.py" in cmds[1] and "--seq s" in cmds[1]
    assert "convert_v2_npz.py" in cmds[2] and "--known-distance 10.0" in cmds[2]


def test_steps_skip_extract_when_frames_exist(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/s")
    job = Job("s", _make_video(tmp_path / "videos/s.mp4"), tmp_path / "frames/s",
              tmp_path / "processed/s.npz", tmp_path / "teacher/outputs/s")
    cmds = [" ".join(c) for c in build_steps(job, _args(), overwrite=False)]
    assert len(cmds) == 2
    assert all("extract_frames.py" not in c for c in cmds)


def test_frames_only_sequence_needs_no_video(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/tum")
    job = Job("tum", None, tmp_path / "frames/tum",
              tmp_path / "processed/tum.npz", tmp_path / "teacher/outputs/tum")
    cmds = [" ".join(c) for c in build_steps(job, _args(), overwrite=False)]
    assert len(cmds) == 2 and "run_teacher.py" in cmds[0]


def test_overwrite_forces_extract_even_with_frames(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/s")
    job = Job("s", _make_video(tmp_path / "videos/s.mp4"), tmp_path / "frames/s",
              tmp_path / "processed/s.npz", tmp_path / "teacher/outputs/s")
    cmds = [" ".join(c) for c in build_steps(job, _args(), overwrite=True)]
    assert len(cmds) == 3 and "--overwrite" in cmds[0] and "--overwrite" in cmds[1]


def test_overwrite_keeps_frames_only_sequence_and_reruns_teacher(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/tg_teacher")
    job = Job("tg_teacher", None, tmp_path / "frames/tg_teacher",
              tmp_path / "processed/tg_teacher.npz", tmp_path / "teacher/outputs/tg_teacher")
    cmds = [" ".join(c) for c in build_steps(job, _args(), overwrite=True)]
    assert len(cmds) == 2 and "run_teacher.py" in cmds[0] and "--overwrite" in cmds[0]


def test_skip_teacher_short_circuits_when_shard_exists(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/s")
    shard = tmp_path / "processed/s.npz"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"\x00")
    job = Job("s", None, tmp_path / "frames/s", shard, tmp_path / "teacher/outputs/s")
    assert build_steps(job, _args(skip_teacher=True), overwrite=False) == []


def test_missing_frames_and_video_raises(tmp_path: Path) -> None:
    job = Job("s", None, tmp_path / "frames/s", tmp_path / "processed/s.npz", tmp_path / "t/outputs/s")
    with pytest.raises(FileNotFoundError, match="没有图片"):
        build_steps(job, _args(), overwrite=False)


def test_expand_jobs_noop_when_disabled(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/s", 400)
    job = Job("s", None, tmp_path / "frames/s", tmp_path / "processed/s.npz",
              tmp_path / "teacher/outputs/s")
    assert expand_jobs([job], _args()) == [job]


def test_expand_restores_full_folder_when_split_disabled(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    _make_frames(frames / "_s_full", 5)
    job = Job("s", None, frames / "s", tmp_path / "processed/s.npz",
              tmp_path / "teacher/outputs/s")
    out = expand_jobs([job], _args())
    assert out[0].frames == frames / "s"
    assert (frames / "s").is_dir()
    assert not (frames / "_s_full").exists()


def test_expand_jobs_segment_extract_dry_run(tmp_path: Path, monkeypatch) -> None:
    video = _make_video(tmp_path / "videos/s.mp4")
    frames_dir = tmp_path / "frames"
    job = Job("s", video, frames_dir / "s", tmp_path / "processed/s.npz",
              tmp_path / "teacher/outputs/s")
    calls: list[list[str]] = []
    monkeypatch.setattr("scripts.dataset.convert.prepare_all.run_cmd", lambda cmd, dry: calls.append(cmd))
    out = expand_jobs(
        [job],
        _args(segment_frames=300, segment_overlap=8, dry_run=True,
              frames_dir=frames_dir, shard_dir=tmp_path / "processed",
              teacher_repo=tmp_path / "teacher"),
    )
    assert len(out) == 1 and out[0].preview
    joined = " ".join(calls[0])
    assert "extract_frames.py" in joined
    assert calls[0][calls[0].index("--split-size") + 1] == "300"
    assert calls[0][calls[0].index("--overlap") + 1] == "8"


def test_expand_jobs_keeps_short_folder(tmp_path: Path) -> None:
    _make_frames(tmp_path / "frames/s", 100)
    job = Job("s", None, tmp_path / "frames/s", tmp_path / "processed/s.npz",
              tmp_path / "teacher/outputs/s")
    out = expand_jobs([job], _args(split_over=300))
    assert [j.name for j in out] == ["s"]


def test_expand_jobs_splits_long_folder(tmp_path: Path, monkeypatch) -> None:
    _make_frames(tmp_path / "frames/s", 350)
    job = Job("s", None, tmp_path / "frames/s", tmp_path / "processed/s.npz",
              tmp_path / "teacher/outputs/s")
    calls: list[list[str]] = []
    monkeypatch.setattr("scripts.dataset.convert.prepare_all.run_cmd", lambda cmd, dry: calls.append(cmd))
    out = expand_jobs(
        [job],
        _args(split_over=300, split_part_size=300,
              shard_dir=tmp_path / "processed", dry_run=True),
    )
    assert [j.name for j in out] == ["s_p1", "s_p2"]
    assert out[0].frames.name == "s_p1"
    assert calls and "split_frames.py" in " ".join(calls[0])
    assert calls[0][calls[0].index("--parts") + 1] == "2"
