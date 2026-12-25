"""Workspace bootstrap tests: the directory skeleton must be created automatically."""

from __future__ import annotations

from pathlib import Path

from lingbot_mono_vo.workspace import STANDARD_DIRS, describe, ensure_workspace


def test_ensure_workspace_creates_everything(tmp_path: Path) -> None:
    created = ensure_workspace(tmp_path)
    assert len(created) == len(STANDARD_DIRS)
    for rel in STANDARD_DIRS:
        assert (tmp_path / rel).is_dir(), f"{rel} was not created"


def test_ensure_workspace_is_idempotent(tmp_path: Path) -> None:
    first = ensure_workspace(tmp_path)
    second = ensure_workspace(tmp_path)
    assert first and not second, "second call must not report new dirs"
    assert describe(tmp_path).startswith(f"{len(STANDARD_DIRS)}/")


def test_ensure_workspace_keeps_existing_files(tmp_path: Path) -> None:
    keep = tmp_path / "data" / "videos" / "seq_0000.mp4"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"not really a video")
    ensure_workspace(tmp_path)
    assert keep.is_file() and keep.read_bytes() == b"not really a video"


def test_extra_dirs(tmp_path: Path) -> None:
    created = ensure_workspace(tmp_path, extra=["custom/batch_01"])
    assert (tmp_path / "custom" / "batch_01").is_dir()
    assert any(p.name == "batch_01" for p in created)
