#!/usr/bin/env python3
"""Build a clean source tarball for uploading to the GPU server.

What goes in: git-tracked + untracked-but-not-ignored files, i.e. code, configs,
docs, tests. What stays out: ``data/``, ``outputs/``, ``logs/``, ``weights/``,
``.venv/``, ``__pycache__/`` and any previous tarball.

Text files are rewritten with LF line endings so ``.sh`` scripts do not break on
Linux. By default the archive has **no top-level directory**: put the tarball in the
project root and extract it there to replace the files in place.

    tar -xzf lingbot_mono_vo-src.tar.gz -C /home/miji001/Program/lingbot_mono_vo

Pass ``--with-top-dir`` if you would rather extract into the parent directory.

Usage
-----
    python scripts/ops/deploy/pack_source.py                 # -> lingbot_mono_vo-src.tar.gz
    python scripts/ops/deploy/pack_source.py --dry-run        # list files only
    python scripts/ops/deploy/pack_source.py --out /tmp/src.tar.gz
    python scripts/ops/deploy/pack_source.py --with-top-dir   # 带 lingbot_mono_vo/ 前缀
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_NAME = "lingbot_mono_vo-src.tar.gz"

TEXT_SUFFIXES = {
    ".py", ".md", ".sh", ".yaml", ".yml", ".toml", ".txt", ".json",
    ".cfg", ".ini", ".cff", ".rst", ".html", ".css", ".js",
}
TEXT_NAMES = {".gitignore", ".gitattributes"}

EXCLUDE_DIRS = {
    ".git", ".venv", "data", "outputs", "logs", "weights",
    "__pycache__", "_pkgsrc", ".mypy_cache", ".pytest_cache",
}


def _is_text(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_NAMES


def _excluded(rel: Path) -> bool:
    """Exclude top-level data/outputs/... only (``src/.../data/`` is real code)."""
    parts = rel.parts
    if not parts or parts[0] in EXCLUDE_DIRS:
        return True
    return any(part == "__pycache__" for part in parts[:-1])


def collect_files(root: Path, out: Path) -> List[Path]:
    """Return project-relative paths to pack, sorted.

    Prefers ``git ls-files`` (respects .gitignore); falls back to a directory walk
    with :data:`EXCLUDE_DIRS` when git is unavailable.
    """
    try:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        candidates = [Path(line) for line in proc.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        candidates = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())

    out_resolved = out.resolve()
    kept: List[Path] = []
    for rel in candidates:
        if _excluded(rel):
            continue
        absolute = (root / rel).resolve()
        if absolute == out_resolved or not absolute.is_file():
            continue
        kept.append(rel)
    unique = {p.as_posix(): p for p in kept}
    return [unique[key] for key in sorted(unique)]


def build_tarball(
    root: Path, files: Sequence[Path], out: Path, with_top_dir: bool = False
) -> tuple[int, int]:
    """Write ``out`` and return ``(file_count, bytes)``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    top = root.name
    now = int(time.time())
    count = 0
    with tarfile.open(out, "w:gz") as tar:
        for rel in files:
            src = root / rel
            try:
                data = src.read_bytes()
            except OSError as exc:
                print(f"  [skip] {rel}: {exc}")
                continue
            if _is_text(src):
                data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            arcname = f"{top}/{rel.as_posix()}" if with_top_dir else rel.as_posix()
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = now
            info.mode = 0o755 if src.suffix == ".sh" else 0o644
            tar.addfile(info, io.BytesIO(data))
            count += 1
    return count, out.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="打包源码（排除 data/outputs/logs/.venv），文本统一 LF。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="项目根目录（默认脚本所在仓库）")
    parser.add_argument("--out", type=Path, default=None, help=f"输出文件（默认 {DEFAULT_NAME}）")
    parser.add_argument("--with-top-dir", action="store_true",
                        help="归档带 lingbot_mono_vo/ 前缀（默认不带，解压即覆盖当前目录）")
    parser.add_argument("--dry-run", action="store_true", help="只列文件，不写包")
    args = parser.parse_args()

    root = args.root.resolve()
    out = (args.out or root / DEFAULT_NAME)
    out = out if out.is_absolute() else (root / out)

    files = collect_files(root, out)
    if not files:
        raise SystemExit(f"[error] {root} 下没有可打包的文件")

    print(f"[pack] root={root}")
    print(f"[pack] {len(files)} files -> {out}")
    if args.dry_run:
        for rel in files:
            print(f"  {rel.as_posix()}")
        return 0

    count, size = build_tarball(root, files, out, with_top_dir=args.with_top_dir)
    top_level = sorted({p.parts[0] for p in files})
    print(f"[done] {count} files, {size / 1024:.1f} KiB")
    print(f"[done] 归档 {'带' if args.with_top_dir else '不带'}顶层目录；顶层内容: {', '.join(top_level)}")
    if args.with_top_dir:
        print(f"[next] tar -xzf {out.name} -C ..        # 解压到父目录")
    else:
        print(f"[next] scp {out.name} <user>@<server>:/home/miji001/Program/lingbot_mono_vo/")
        print(f"[next] cd /home/miji001/Program/lingbot_mono_vo && tar -xzf {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
