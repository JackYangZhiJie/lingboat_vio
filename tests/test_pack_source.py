"""Tests for the source tarball builder (stdlib only, no git repo required)."""

from __future__ import annotations

import importlib.util
import tarfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ops" / "deploy" / "pack_source.py"


def _load():
    spec = importlib.util.spec_from_file_location("pack_source", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "outputs").mkdir()
    (root / "__pycache__").mkdir()
    nested = root / "src" / "pkg" / "data"
    nested.mkdir(parents=True)

    (root / "scripts" / "a.py").write_bytes(b"print(1)\r\nprint(2)\r\n")
    (nested / "__init__.py").write_bytes(b"X = 1\n")
    (root / "README.md").write_bytes(b"hello\r\n")
    (root / "run.sh").write_bytes(b"#!/bin/sh\necho hi\r\n")
    (root / "data" / "big.npz").write_bytes(b"x")
    (root / "outputs" / "traj.csv").write_text("x")
    (root / "__pycache__" / "a.cpython.pyc").write_bytes(b"x")
    return root


def test_collect_files_excludes_data_outputs_and_caches(tmp_path: Path) -> None:
    mod = _load()
    root = _make_project(tmp_path)
    out = root / "proj-src.tar.gz"

    files = [p.as_posix() for p in mod.collect_files(root, out)]
    assert files == [
        "README.md",
        "run.sh",
        "scripts/a.py",
        "src/pkg/data/__init__.py",
    ], "顶层 data/ 要排除，但 src/pkg/data/ 是代码，必须保留"


def test_collect_files_skips_previous_tarball(tmp_path: Path) -> None:
    mod = _load()
    root = _make_project(tmp_path)
    out = root / "proj-src.tar.gz"
    out.write_bytes(b"old")

    assert "proj-src.tar.gz" not in [p.as_posix() for p in mod.collect_files(root, out)]


def test_build_tarball_normalizes_crlf_and_has_no_top_dir(tmp_path: Path) -> None:
    mod = _load()
    root = _make_project(tmp_path)
    out = tmp_path / "proj-src.tar.gz"
    files = mod.collect_files(root, out)

    count, size = mod.build_tarball(root, files, out)

    assert count == 4 and size > 0
    with tarfile.open(out, "r:gz") as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    assert set(members) == {
        "README.md",
        "run.sh",
        "scripts/a.py",
        "src/pkg/data/__init__.py",
    }, "默认不带顶层目录：放在项目目录里解压就是就地替换"
    assert b"\r" not in members["scripts/a.py"]
    assert b"\r" not in members["run.sh"]
    assert members["scripts/a.py"] == b"print(1)\nprint(2)\n"


def test_build_tarball_with_top_dir(tmp_path: Path) -> None:
    mod = _load()
    root = _make_project(tmp_path)
    out = tmp_path / "proj-src.tar.gz"
    files = mod.collect_files(root, out)

    mod.build_tarball(root, files, out, with_top_dir=True)

    with tarfile.open(out, "r:gz") as tar:
        names = {m.name for m in tar.getmembers()}
    assert "proj/README.md" in names and "proj/scripts/a.py" in names
