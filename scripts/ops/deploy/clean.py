#!/usr/bin/env python3
"""Delete every regenerable artefact in this project (with an explicit allow-list).

Nothing outside the lists below is ever touched. In particular the source tree
(``src/``, ``scripts/``, ``configs/``, ``docs/``, ``tests/``), ``.venv/``, ``.git/``,
``pyproject.toml`` and the sync tarball are **never** deleted.

Categories (default = all except ``weights`` / ``videos``):

  frames      data/frames/*            extracted frames          (re-run extract_frames.py)
  processed   data/processed/*         training shards + manifests (re-run convert + build_manifest)
  smoke       data/processed_smoke/*   synthetic smoke shards     (re-run make_smoke_shard.py)
  raw         data/raw/*               downloaded datasets        (re-run download_datasets.py)
  outputs     outputs/*                checkpoints + trajectories (irreversible: retrain)
  logs        logs/*                   train/download logs
  caches      __pycache__/.pytest_cache/.ruff_cache/*.egg-info

Opt-in (need explicit flags because they cost time / are irreplaceable):

  --include-weights   weights/*        ~260 MB, re-downloadable
  --include-videos    data/videos/*    raw footage, NOT re-creatable

Usage:
  python scripts/ops/deploy/clean.py                 # 只列出每类占用，不删（安全默认）
  python scripts/ops/deploy/clean.py --all           # 列出 + 交互确认后删除
  python scripts/ops/deploy/clean.py --all --yes     # 不确认，直接删
  python scripts/ops/deploy/clean.py --outputs --logs --yes
  python scripts/ops/deploy/clean.py --all --include-weights --yes
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]

# category -> paths kept (the directory itself stays, its contents are removed)
TREE_CATEGORIES: Dict[str, List[str]] = {
    "frames": ["data/frames"],
    "processed": ["data/processed"],
    "smoke": ["data/processed_smoke"],
    "raw": ["data/raw"],
    "outputs": ["outputs"],
    "logs": ["logs"],
    "weights": ["weights"],
    "videos": ["data/videos"],
}
DEFAULT_CATEGORIES = ("frames", "processed", "smoke", "raw", "outputs", "logs", "caches")
CACHE_DIRS = ("__pycache__", ".pytest_cache", ".ruff_cache")
CACHE_SUFFIXES = (".egg-info",)
# Directories we never scan into (third-party trees: deleting their caches only churns).
SKIP_TREES = {".venv", ".git", "node_modules", "dist", "build", ".mypy_cache"}

PROTECTED = {
    "src",
    "scripts",
    "configs",
    "docs",
    "tests",
    ".venv",
    ".git",
    ".github",
    "pyproject.toml",
    "README.md",
    ".gitignore",
    ".gitattributes",
}


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def dir_size(path: Path) -> Tuple[int, int]:
    """Return (total bytes, entry count) of a directory's contents (non-recursive count)."""
    total = 0
    items = 0
    if not path.is_dir():
        return 0, 0
    for child in path.iterdir():
        items += 1
        if child.is_symlink() or child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                pass
        elif child.is_dir():
            for sub in child.rglob("*"):
                try:
                    if sub.is_file() and not sub.is_symlink():
                        total += sub.stat().st_size
                except OSError:
                    pass
    return total, items


def find_caches(root: Path) -> List[Path]:
    """Locate __pycache__ / .pytest_cache / .ruff_cache / *.egg-info (skipping .venv & .git)."""
    found: List[Path] = []
    for path in root.rglob("*"):
        if path.relative_to(root).parts[0] in SKIP_TREES:
            continue
        if path.is_dir() and (path.name in CACHE_DIRS or path.name.endswith(CACHE_SUFFIXES)):
            found.append(path)
    return found


def plan(root: Path, categories: List[str]) -> List[Tuple[str, Path, int, int]]:
    rows: List[Tuple[str, Path, int, int]] = []
    for category in categories:
        if category == "caches":
            for cache in find_caches(root):
                size, count = dir_size(cache) if cache.is_dir() else (cache.stat().st_size, 1)
                rows.append((category, cache, size, count))
            continue
        for rel in TREE_CATEGORIES[category]:
            path = root / rel
            if path.is_dir():
                size, count = dir_size(path)
                rows.append((category, path, size, count))
    return rows


def remove(path: Path, root: Path) -> None:
    """Delete contents of a whitelisted path (the path itself is kept)."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        raise SystemExit(f"[error] refusing to touch a path outside the project: {path}")
    is_cache = path.name in CACHE_DIRS or path.name.endswith(CACHE_SUFFIXES)
    if rel.parts and rel.parts[0] in PROTECTED and not is_cache:
        raise SystemExit(f"[error] refusing to touch protected path: {rel}")
    if not path.exists():
        return
    if is_cache:
        shutil.rmtree(path, ignore_errors=True)  # caches go away entirely
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, exist_ok=True)  # keep the skeleton usable
    else:
        path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Delete regenerable artefacts (frames/shards/outputs/logs/caches).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    for category in (*TREE_CATEGORIES, "caches"):
        parser.add_argument(f"--{category}", action="store_true", help=f"clean '{category}'")
    parser.add_argument("--all", action="store_true", help="all default categories")
    parser.add_argument("--include-weights", action="store_true", help="also wipe weights/ (~260 MB)")
    parser.add_argument("--include-videos", action="store_true", help="also wipe data/videos/ (IRREVERSIBLE)")
    parser.add_argument("--dry-run", action="store_true", help="list only (same as no category flags)")
    parser.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()

    root = args.project_root.resolve()
    print(f"=== LingBot-Mono-VO clean ===\nproject root: {root}")

    selected: List[str] = []
    if args.all:
        selected.extend(DEFAULT_CATEGORIES)
    for category in (*TREE_CATEGORIES, "caches"):
        if getattr(args, category) and category not in selected:
            selected.append(category)
    if args.include_weights and "weights" not in selected:
        selected.append("weights")
    if args.include_videos and "videos" not in selected:
        selected.append("videos")

    if not selected:
        print(
            "\n[info] 没有指定要删的类别，仅列出占用（安全默认）。\n"
            "       真正删除请加 --all 或具体类别，例如：--outputs --logs --yes\n"
        )
        selected = list(DEFAULT_CATEGORIES) + (
            ["weights"] if args.include_weights else []
        ) + (["videos"] if args.include_videos else [])
        args.dry_run = True

    rows = plan(root, selected)
    if not rows:
        print("\n无需清理：这些目录已经是空的。")
        return 0

    print(f"\n{'category':<11}{'path':<38}{'items':>7}{'size':>12}")
    print("-" * 68)
    total_bytes = 0
    for category, path, size, count in rows:
        total_bytes += size
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        print(f"{category:<11}{rel + '/':<38}{count:>7}{human(size):>12}")
    print("-" * 68)
    print(f"{'TOTAL':<11}{'':<38}{'':>7}{human(total_bytes):>12}")

    if "outputs" in selected:
        print("\n[warn] outputs/ 里有 checkpoint 与轨迹，删掉后只能重新训练/推理。")
    if "videos" in selected:
        print("[warn] data/videos/ 是原始素材，删除后无法恢复！")

    if args.dry_run:
        print("\n[dry-run] 未删除任何文件。确认无误后去掉 --dry-run 或加 --yes。")
        return 0

    if not args.yes:
        answer = input(f"\n确认删除以上 {human(total_bytes)}？输入 yes 继续：").strip().lower()
        if answer != "yes":
            print("[cancel] 已取消，没有删除任何文件。")
            return 0

    removed = 0
    for _category, path, _size, _count in rows:
        remove(path, root)
        removed += 1
    print(f"\n[done] 清理了 {removed} 个位置，释放约 {human(total_bytes)}。")
    print("       目录骨架已保留；下一步 `python scripts/ops/check/doctor.py` 复查环境。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
