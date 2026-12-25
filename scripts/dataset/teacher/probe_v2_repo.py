#!/usr/bin/env python3
"""Probe a LingBot-Map 2.0 checkout (or its .npz output) and report what it exposes.

The distillation pipeline used to import `lingbot_map` (v1 source tree). That tree
is retired, so before writing any adapter we need facts, not guesses:

  1. Which entry scripts / packages exist in the 2.0 repo?
  2. Is there an importable model class (so we can hook the aggregator tokens)?
  3. What keys / shapes / dtypes does the 2.0 `.npz` actually contain?

Usage (on the machine that has the repo):
  python scripts/dataset/teacher/probe_v2_repo.py --repo ../lingbotmap_v2_demo --repo ../ws_3dpath
  python scripts/dataset/teacher/probe_v2_repo.py --npz ../outputs/test            # directory ok
  python scripts/dataset/teacher/probe_v2_repo.py --repo ../lingbotmap_v2_demo --npz ../outputs/test

It prints a compact report; paste that output back to decide the adapter shape.
Dependencies: stdlib + numpy only.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from pathlib import Path
from typing import Iterable, List

INTERESTING_FILES = (
    "infer.py",
    "demo.py",
    "npz2ply.py",
    "config.json",
    "pyproject.toml",
    "setup.py",
    "requirements.txt",
    "README.md",
)

CANDIDATE_MODULES = (
    "lingbot_map",
    "lingbot_map.models.gct_stream",
    "lingbot_map.models",
    "lingbot_map.layers.vision_transformer",
    "lingbot_map.utils.pose_enc",
    "lingbotmap",
    "lingbotmap.models",
)


def _tree(root: Path, max_depth: int = 2, limit: int = 60) -> List[str]:
    lines: List[str] = []
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        depth = 0 if str(rel) == "." else len(rel.parts)
        if depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "__pycache__", "node_modules")))
        indent = "  " * depth
        if str(rel) != ".":
            lines.append(f"{indent}{rel.name}/")
        for f in sorted(filenames)[:limit]:
            if f.endswith((".py", ".toml", ".json", ".yaml", ".yml", ".md", ".txt")):
                lines.append(f"{indent}  {f}")
        if len(lines) > 200:
            lines.append("  ... (truncated)")
            break
    return lines


def _python_packages(root: Path) -> List[str]:
    """Directories containing __init__.py -> importable package names."""
    pkgs: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "__pycache__"))]
        if "__init__.py" in filenames:
            rel = Path(dirpath).relative_to(root)
            if len(rel.parts) <= 2:
                pkgs.append(".".join(rel.parts))
    return sorted(pkgs)


def probe_repo(repo: Path) -> None:
    print(f"\n===== REPO: {repo} =====")
    if not repo.exists():
        print("  [missing] path does not exist")
        return

    print("  key files:")
    found = False
    for name in INTERESTING_FILES:
        for hit in repo.rglob(name):
            print(f"    - {hit.relative_to(repo)}")
            found = True
    if not found:
        print("    (none of the expected entry files found)")

    pkgs = _python_packages(repo)
    print(f"  python packages: {pkgs if pkgs else '(none - scripts-only repo)'}")

    print("  tree (depth<=2):")
    for line in _tree(repo):
        print("    " + line)

    # Try importing with this repo on sys.path (cheap, no side effects expected).
    sys.path.insert(0, str(repo))
    for mod in pkgs:
        if mod not in sys.modules:
            try:
                m = importlib.import_module(mod)
                print(f"  [import ok] {mod} -> {getattr(m, '__file__', '?')}")
            except Exception as exc:
                print(f"  [import failed] {mod}: {type(exc).__name__}: {exc}")
    for mod in CANDIDATE_MODULES:
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        print(f"  [import ok] {mod} -> {getattr(m, '__file__', '?')}")
        if mod.endswith("gct_stream") and hasattr(m, "GCTStream"):
            G = m.GCTStream
            try:
                print(f"    GCTStream.__init__{inspect.signature(G.__init__)}")
            except (TypeError, ValueError):
                print("    GCTStream.__init__ signature unavailable")
            for attr in ("inference_streaming", "forward", "load_state_dict"):
                print(f"    has {attr}: {hasattr(G, attr)}")
            for attr in ("aggregator", "aggregated_tokens_list"):
                print(f"    class attr {attr}: {hasattr(G, attr)}")
    sys.path.pop(0)


def _npz_files(target: Path) -> Iterable[Path]:
    if target.is_file():
        yield target
    else:
        yield from sorted(target.rglob("*.npz"))[:3]


def probe_npz(target: Path) -> None:
    import numpy as np

    print(f"\n===== NPZ: {target} =====")
    if not target.exists():
        print("  [missing] path does not exist")
        return
    for f in _npz_files(target):
        print(f"\n  file: {f}  ({f.stat().st_size / 1e6:.1f} MB)")
        try:
            with np.load(f, allow_pickle=False) as d:
                for k in d.files:
                    arr = d[k]
                    print(f"    {k:20s} shape={str(arr.shape):24s} dtype={arr.dtype}")
        except Exception as exc:
            print(f"    [load failed] {type(exc).__name__}: {exc}")
        if f.parent.joinpath("manifest.json").exists():
            mf = f.parent / "manifest.json"
            print(f"    manifest.json: {mf.stat().st_size} bytes")
            try:
                print("     ", mf.read_text(encoding="utf-8")[:400].replace("\n", " "))
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe LingBot-Map 2.0 repo / npz output.")
    parser.add_argument("--repo", action="append", default=[], help="2.0 repo root (repeatable).")
    parser.add_argument("--npz", action="append", default=[], help="npz file or output dir (repeatable).")
    args = parser.parse_args()

    if not args.repo and not args.npz:
        parser.error("give at least one --repo or --npz")

    print(f"python {sys.version.split()[0]}  torch={_torch_version()}")
    for r in args.repo:
        probe_repo(Path(r))
    for n in args.npz:
        probe_npz(Path(n))
    print("\nDone. Paste this report to decide the v2 adapter shape.")
    return 0


def _torch_version() -> str:
    try:
        import torch

        return f"{torch.__version__} (cuda={torch.cuda.is_available()})"
    except Exception:
        return "not installed"


if __name__ == "__main__":
    raise SystemExit(main())
