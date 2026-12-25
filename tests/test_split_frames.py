"""Tests for the frame-folder splitter (stdlib only, no GPU, no ffmpeg)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "frames" / "split_frames.py"


def _load():
    spec = importlib.util.spec_from_file_location("split_frames", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_frames(root: Path, count: int) -> Path:
    folder = root / "data" / "frames" / "seq_0001"
    folder.mkdir(parents=True)
    for index in range(1, count + 1):
        (folder / f"{index:06d}.jpg").write_bytes(f"frame-{index}".encode())
    return folder


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file())


def _payloads(folder: Path) -> list[bytes]:
    return [p.read_bytes() for p in sorted(folder.iterdir(), key=lambda p: p.name)]


def test_plan_chunks_balances_and_stays_contiguous() -> None:
    mod = _load()
    assert mod.plan_chunks(10, 3) == [(0, 4), (4, 7), (7, 10)]
    assert mod.plan_chunks(803, 5) == [
        (0, 161),
        (161, 322),
        (322, 483),
        (483, 643),
        (643, 803),
    ]


def test_plan_chunks_rejects_impossible_split() -> None:
    mod = _load()
    with pytest.raises(ValueError):
        mod.plan_chunks(3, 4)
    with pytest.raises(ValueError):
        mod.plan_chunks(10, 0)


def test_plan_chunks_with_overlap_repeats_neighbour_frames() -> None:
    mod = _load()
    assert mod.plan_chunks_with_overlap(30, 3, 4) == [(0, 10), (6, 20), (16, 30)]
    assert mod.plan_chunks_with_overlap(30, 3, 0) == mod.plan_chunks(30, 3)
    with pytest.raises(ValueError):
        mod.plan_chunks_with_overlap(30, 3, 30)


def test_split_move_with_overlap_survives_shared_frames(tmp_path: Path) -> None:
    """--move + --overlap 曾经崩：第 N 段开头几帧已被搬进第 N-1 段，源文件已不在。"""
    mod = _load()
    folder = _make_frames(tmp_path, 120)

    assert mod.main(["--frames", str(folder), "--parts", "4", "--overlap", "3", "--move"]) == 0

    out = folder.parent
    parts = [out / f"seq_0001_p{i}" for i in range(1, 5)]
    assert [len(_names(p)) for p in parts] == [30, 33, 33, 33]
    # 重叠帧内容正确：pN 的前 3 帧 == p(N-1) 的后 3 帧
    assert _payloads(parts[1])[:3] == _payloads(parts[0])[-3:]
    assert _payloads(parts[2])[:3] == _payloads(parts[1])[-3:]
    assert _payloads(parts[3])[:3] == _payloads(parts[2])[-3:]
    # 不丢帧：源目录被搬空，4 段去掉 3×3 重叠后正好 120 帧
    assert _names(folder) == []
    unique = {p for part in parts for p in _payloads(part)}
    assert len(unique) == 120


def test_split_into_parts_renumbers_and_preserves_order(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 30)

    assert mod.main(["--frames", str(folder), "--parts", "3"]) == 0

    out = folder.parent
    for index, expected in enumerate([10, 10, 10], start=1):
        part = out / f"seq_0001_p{index}"
        assert len(_names(part)) == expected
        assert _names(part) == [f"{i:06d}.jpg" for i in range(1, expected + 1)]
    # 连续切分：p1 是最早的 10 帧，p2 接在后面
    assert _payloads(out / "seq_0001_p1")[0] == b"frame-1"
    assert _payloads(out / "seq_0001_p2")[0] == b"frame-11"
    assert _payloads(out / "seq_0001_p3")[-1] == b"frame-30"
    # 默认复制，源目录不动
    assert len(_names(folder)) == 30


def test_keep_names_preserves_original_filenames(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 20)

    assert mod.main(["--frames", str(folder), "--parts", "2", "--keep-names"]) == 0

    assert _names(folder.parent / "seq_0001_p2")[0] == "000011.jpg"


def test_per_part_groups_the_remainder(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 30)

    assert mod.main(["--frames", str(folder), "--per-part", "10"]) == 0

    sizes = [len(_names(folder.parent / f"seq_0001_p{i}")) for i in (1, 2, 3)]
    assert sizes == [10, 10, 10]


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 30)

    assert mod.main(["--frames", str(folder), "--parts", "3", "--dry-run"]) == 0

    assert not (folder.parent / "seq_0001_p1").exists()


def test_too_many_parts_is_rejected_before_writing(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 10)

    # 10 帧切 5 份每份 2 帧，低于教师 8 帧下限 -> 退出码 2，且不留半成品
    assert mod.main(["--frames", str(folder), "--parts", "5"]) == 2
    assert not (folder.parent / "seq_0001_p1").exists()


def test_existing_part_dir_requires_overwrite(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 30)
    (folder.parent / "seq_0001_p1").mkdir()
    (folder.parent / "seq_0001_p1" / "stale.jpg").write_bytes(b"old")

    with pytest.raises(SystemExit):
        mod.main(["--frames", str(folder), "--parts", "3"])

    assert mod.main(["--frames", str(folder), "--parts", "3", "--overwrite"]) == 0
    assert "stale.jpg" not in _names(folder.parent / "seq_0001_p1")


def test_move_empties_the_source(tmp_path: Path) -> None:
    mod = _load()
    folder = _make_frames(tmp_path, 20)

    assert mod.main(["--frames", str(folder), "--parts", "2", "--move"]) == 0

    assert _names(folder) == []
    assert len(_names(folder.parent / "seq_0001_p1")) == 10
