"""Shared constants and strict validation helpers for the WebUI backend."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
STATIC_DIR = FRONTEND_DIR

ALLOWED_EXTS = {
    ".html", ".png", ".jpg", ".jpeg", ".svg", ".webp",
    ".json", ".csv", ".md", ".txt", ".log",
}
STATIC_EXTS = {".html", ".css", ".js", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff2"}
SEQ_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_LOGS, MAX_JOBS, MAX_BODY = 1500, 30, 256 * 1024


def safe_rel(root: Path, raw: str, *, must_exist: bool = False) -> Path:
    val = str(raw or "").strip()
    if not val or "\x00" in val:
        raise ValueError("路径不能为空")
    p = Path(val)
    resolved = (p if p.is_absolute() else root / p).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"路径越界（必须位于项目目录内）: {val}")
    if must_exist and not resolved.exists():
        raise ValueError(f"路径不存在: {val}")
    return resolved


def rel_str(root: Path, raw: str, *, must_exist: bool = True) -> str:
    return safe_rel(root, raw, must_exist=must_exist).relative_to(root.resolve()).as_posix()


def safe_seq(raw: str, *, allow_empty: bool = False) -> str:
    val = str(raw or "").strip()
    if not val and allow_empty:
        return ""
    if not val or not SEQ_RE.match(val):
        raise ValueError(f"非法序列名（仅允许字母/数字/._-）: {val}")
    return val


def safe_num(
    raw: Any,
    default: float,
    *,
    lo: float | None = None,
    hi: float | None = None,
    as_int: bool = False,
) -> Any:
    val = default if (raw is None or str(raw).strip() == "") else float(raw)
    if (lo is not None and val < lo) or (hi is not None and val > hi):
        raise ValueError(f"数值超出允许范围 [{lo}, {hi}]: {val}")
    return int(round(val)) if as_int else float(val)


def choice(val: Any, allowed: set[str], name: str, default: str) -> str:
    s = str(val or default)
    if s not in allowed:
        raise ValueError(f"非法 {name}: {s}")
    return s


def count_manifest(path: Path) -> int:
    try:
        seqs = json.loads(path.read_text(encoding="utf-8")).get("sequences")
        return len(seqs) if isinstance(seqs, list) else 0
    except (OSError, ValueError):
        return 0
