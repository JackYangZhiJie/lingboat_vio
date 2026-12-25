"""Workspace bootstrap: create the standard directory skeleton automatically.

Nobody should have to remember ``mkdir -p data/videos data/frames ...`` before the
first command. Every script in this repo already creates **its own** output
directory, so the only thing missing is the handful of directories that are
consumed *before* any script runs:

* ``data/videos/``  – must exist before ``scp`` can drop a video into it
* ``datasets/``     – dataset workspace zones (download / train / test / plots)
* ``logs/``         – must exist before ``> logs/stage1.log`` redirects into it

``ensure_workspace`` is idempotent and safe to call from any entry point.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

# Every directory the documented workflow touches. Scripts create their own
# deep output paths; these are the parents that must pre-exist.
STANDARD_DIRS: tuple[str, ...] = (
    "data/videos",
    "data/frames",
    "data/raw",
    "data/processed",
    "data/processed_smoke",
    "datasets/download",
    "datasets/train",
    "datasets/test",
    "datasets/plots",
    "logs",
    "outputs",
    "outputs/eval",
    "outputs/odom",
    "outputs/export",
    "weights",
)


def ensure_workspace(root: Path, extra: Iterable[str] = ()) -> List[Path]:
    """Create the standard skeleton under ``root``; return the paths created now."""
    root = Path(root)
    created: List[Path] = []
    for rel in (*STANDARD_DIRS, *extra):
        path = root / rel
        if not path.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    return created


def describe(root: Path) -> str:
    """One-line summary of which standard dirs already exist (for reports)."""
    root = Path(root)
    present = [rel for rel in STANDARD_DIRS if (root / rel).is_dir()]
    return f"{len(present)}/{len(STANDARD_DIRS)} standard dirs present"
