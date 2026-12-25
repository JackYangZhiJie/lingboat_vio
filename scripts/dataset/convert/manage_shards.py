#!/usr/bin/env python3
"""List which sequences already have a training shard and convert the missing ones.

This is the shard version of ``datasets/train/stage.py --list-unextracted``:
it scans the raw data roots (``datasets/train`` preferred, ``datasets/download``
fallback), checks ``data/processed`` for the matching ``.npz``, tells you whether
that shard is already covered by the train/val manifests, and can convert a
multi-selection of missing sequences in one go.

Examples
--------
    # 只看状态：哪些有 shard / 缺 shard / 有但不在清单
    python scripts/dataset/convert/manage_shards.py

    # 交互多选：输入 1,3,5 或 all（回车=不转换）；转完自动重建清单
    python scripts/dataset/convert/manage_shards.py --select

    # 非交互：转换所有缺 shard 的序列
    python scripts/dataset/convert/manage_shards.py --all

    # 只转换，不碰清单；或只重建清单
    python scripts/dataset/convert/manage_shards.py --select --no-manifest
    python scripts/dataset/convert/manage_shards.py --rebuild-manifest

    # 试运行：只打印会执行的转换/切分命令
    python scripts/dataset/convert/manage_shards.py --all --dry-run

自动切片（默认开启）
--------------------
* 新转换：默认加 ``--frames-per-shard 600``（约 0.4–0.7GB/片）；
* 已有单文件 shard：重建清单前，凡 ≥ ``--max-shard-gb 1.0`` 的，用原始序列
  重切成多个分片（不把 2.6G 的 npz 读进内存），原文件移到
  ``data/processed_unsplit/``（``--delete-unsplit`` 改为直接删除）；
* 关闭：``--no-split``；自定义：``--split-frames 500 --max-shard-gb 0.8``。
* 切片只是切文件：位姿仍是原始世界系，训练窗本来就不跨文件；重建清单时
  val 按**轨迹**成组，测试源也按轨迹整体挪出（``_p1..pN`` 不会漏）。

Status legend
-------------
``ok``       shard 存在且已在 train/val 清单里（``_p1..pN`` 分片合并成一条序列）
``stale``    shard 存在但清单没收录（清单是快照 → 重建清单即可）
``broken``   npz 存在但缺训练字段（半截转换 / 纯轨迹文件）→ 可选中重转
``missing``  还没有 shard → 可选中转换
``manual``   GrandTour mission：必须走教师链路（prepare_all.py），不自动转换
``holdout``  测试源（``datasets/test/*/dataset.yaml``）：按设计不进训练清单，无需处理

Exit codes: 0 = ok, 2 = bad usage/input, 3 = conversion failed, 4 = manifest failed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts" / "dataset" / "convert"
SRC = ROOT / "src"
for _p in (SCRIPTS, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_TRAIN = ROOT / "datasets" / "train"
DEFAULT_DOWNLOAD = ROOT.parent / "datasets"
DEFAULT_PROCESSED = ROOT / "data" / "processed"
DEFAULT_UNSPLIT = ROOT / "data" / "processed_unsplit"
DEFAULT_SPLIT_FRAMES = 600
DEFAULT_MAX_SHARD_GB = 1.0

# Split parts are ``<seq>_pN`` with a small N (1–999). Sequence folders end with
# ``P####`` (lowercased ``_p1000``), so a 4-digit suffix must NOT count as a part.
PART_RE = re.compile(r"_p\d{1,3}$")

OK, STALE, BROKEN, MISSING, MANUAL, HOLDOUT = "ok", "stale", "broken", "missing", "manual", "holdout"
CONVERTIBLE = (MISSING, BROKEN)


# ------------------------------------------------------------------ discovery
def is_tg_sequence(seq: Path) -> bool:
    """A TartanGround sequence folder with images + metadata (zip or extracted)."""
    if not seq.is_dir():
        return False
    if (seq / "metadata.zip").is_file() or (seq / "pose_lcam_front.txt").is_file():
        return True
    try:
        return any(
            p.name.startswith(("image_", "depth_")) for p in seq.iterdir()
        )
    except OSError:
        return False


def collect_tartanground(train_root: Path, download_root: Path) -> dict[str, Path]:
    """``{relative path: folder}``; the extracted train copy wins over download."""
    found: dict[str, Path] = {}
    for root in (train_root / "tartanground", download_root / "tartanground"):
        if not root.is_dir():
            continue
        for seq in sorted(root.glob("*/*/*")):
            if is_tg_sequence(seq):
                found.setdefault(seq.relative_to(root).as_posix(), seq)
    return found


def default_tum_name(seq: Path) -> str:
    try:
        from convert_tum import default_seq_name  # lazy: pulls numpy only

        return default_seq_name(seq)
    except Exception:  # noqa: BLE001 - keep listing usable without optional deps
        return seq.name.removeprefix("rgbd_dataset_")


def collect_tum(train_root: Path, download_root: Path) -> dict[str, Path]:
    """``{shard name: folder}`` for extracted TUM sequences (groundtruth.txt)."""
    found: dict[str, Path] = {}
    for root in (train_root / "tum_rgbd", download_root / "tum_rgbd"):
        if not root.is_dir():
            continue
        for seq in sorted(p for p in root.iterdir() if p.is_dir()):
            if (seq / "groundtruth.txt").is_file():
                found.setdefault(default_tum_name(seq), seq)
    return found


def collect_grandtour(train_root: Path, download_root: Path) -> list[str]:
    """Mission names (manual teacher pipeline; listed only)."""
    names: list[str] = []
    for root in (train_root / "grandtour", download_root / "grandtour"):
        if not root.is_dir():
            continue
        for mission in sorted(p for p in root.iterdir() if p.is_dir()):
            # ``.cache`` (HuggingFace) and ``_gt`` (our own output) are not missions.
            if mission.name.startswith((".", "_")):
                continue
            if mission.name not in names:
                names.append(mission.name)
    return names


# ------------------------------------------------------------------- shard io
def tg_shard_names(rel: str) -> list[str]:
    """Canonical name plus aliases used by earlier commands."""
    canonical = "tg_" + rel.replace("/", "_").lower()
    parts = rel.split("/")
    aliases = [canonical]
    if len(parts) >= 2:
        aliases.append(f"tg_{parts[0].lower()}_{parts[-1].lower()}")
    if len(parts) >= 3:
        route = parts[1].lower().removeprefix("data_")
        aliases.append(f"tg_{parts[0].lower()}_{route}_{parts[-1].lower()}")
    aliases.append(parts[-1].lower())
    return list(dict.fromkeys(aliases))


def shard_parts(processed: Path, names: Sequence[str]) -> list[Path]:
    """``<seq>_p1..pN`` parts of one sequence (empty when it is a single file)."""
    for name in names:
        parts = sorted(processed.glob(f"{name}_p*.npz"))
        if parts:
            return parts
    return []


def find_shard(processed: Path, names: Sequence[str]) -> Path | None:
    """Single-file shard, else the first part (parts are listed by ``shard_parts``)."""
    for name in names:
        path = processed / f"{name}.npz"
        if path.is_file():
            return path
    parts = shard_parts(processed, names)
    return parts[0] if parts else None


def _training_keys() -> list[str]:
    from lingbot_mono_vo.data.dataset import TRAINING_SHARD_KEYS  # lazy (torch)

    return list(TRAINING_SHARD_KEYS)


def _one_shard_state(npz: Path, manifest: set[str]) -> str:
    try:
        import numpy as np

        with np.load(str(npz), allow_pickle=False) as data:
            keys = set(data.files)
    except Exception:  # noqa: BLE001 - corrupt/half-written npz is reported as broken
        return BROKEN
    if not set(_training_keys()) <= keys:
        return BROKEN
    return OK if npz.resolve().as_posix() in manifest else STALE


def shard_state(
    npz: Path | None,
    manifest: set[str],
    parts: Sequence[Path] = (),
) -> str:
    """State of one sequence; a split sequence is judged over *all* its parts."""
    files = list(parts) if parts else ([npz] if npz is not None else [])
    if not files:
        return MISSING
    states = [_one_shard_state(path, manifest) for path in files]
    if BROKEN in states:
        return BROKEN
    if STALE in states:
        return STALE
    return OK


def load_manifest_set(processed: Path) -> set[str]:
    found: set[str] = set()
    for name in ("train_manifest.json", "val_manifest.json"):
        path = processed / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        items = payload.get("sequences", payload) if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, str):
                continue
            candidate = Path(item)
            if not candidate.is_absolute():
                rooted = ROOT / candidate
                candidate = rooted if rooted.exists() else processed / candidate
            found.add(candidate.resolve().as_posix())
    return found


# ---------------------------------------------------------------------- rows
class Row(NamedTuple):
    dataset: str
    key: str
    source: Path | None
    npz: Path | None
    state: str
    shard_name: str
    n_parts: int = 1  # >1 when the sequence was auto-split into ``_p1..pN``


def build_rows(
    datasets: Sequence[str],
    train_root: Path,
    download_root: Path,
    processed: Path,
) -> list[Row]:
    manifest = load_manifest_set(processed)
    # Test sources are moved out while the manifest is rebuilt, so they stay out of
    # train/val by design -> report them as ``holdout`` instead of ``stale``.
    held = holdout_stems()

    def _state(npz: Path | None, parts: Sequence[Path]) -> str:
        state = shard_state(npz, manifest, parts)
        if state == STALE and npz is not None and _holdout_key(npz.name) in held:
            return HOLDOUT
        return state

    rows: list[Row] = []
    if "tartanground" in datasets:
        for rel, seq in collect_tartanground(train_root, download_root).items():
            names = tg_shard_names(rel)
            parts = shard_parts(processed, names)
            npz = find_shard(processed, names)
            rows.append(
                Row(
                    "tartanground", rel, seq, npz,
                    _state(npz, parts), names[0], len(parts),
                )
            )
    if "tum_rgbd" in datasets:
        for name, seq in collect_tum(train_root, download_root).items():
            parts = shard_parts(processed, [name])
            npz = find_shard(processed, [name])
            rows.append(
                Row("tum_rgbd", name, seq, npz, _state(npz, parts), name, len(parts))
            )
    if "grandtour" in datasets:
        for mission in collect_grandtour(train_root, download_root):
            rows.append(Row("grandtour", mission, None, None, MANUAL, "-"))
    return rows


def printable(rows: Sequence[Row]) -> list[Row]:
    """Missing/broken rows first (selectable), then the rest."""
    order = {MISSING: 0, BROKEN: 0, STALE: 1, HOLDOUT: 2, OK: 3, MANUAL: 4}
    return sorted(rows, key=lambda r: (order.get(r.state, 9), r.dataset, r.key))


def parse_selection(text: str, count: int) -> list[int]:
    """``"1,3,5"`` / ``"1 3 5"`` / ``"all"`` / ``""`` -> 1-based indices."""
    text = text.strip()
    if not text:
        return []
    if text.lower() in {"all", "*", "a"}:
        return list(range(1, count + 1))
    picked: list[int] = []
    for token in text.replace("，", ",").replace("、", ",").replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"无效序号: {token!r}（用 1,3,5 或 all）")
        index = int(token)
        if not 1 <= index <= count:
            raise ValueError(f"序号越界: {index}（可选 1..{count}）")
        if index not in picked:
            picked.append(index)
    return picked


# ---------------------------------------------------------------- conversion
def convert_row(
    row: Row,
    processed: Path,
    dry_run: bool,
    split_frames: int = 0,
    force_overwrite: bool = False,
) -> int:
    args = ["--seq-dir", str(row.source), "--seq", row.shard_name, "--out-dir", str(processed)]
    if row.dataset == "tartanground" and split_frames > 0:
        args += ["--frames-per-shard", str(int(split_frames))]
    if force_overwrite or row.npz is not None:
        args.append("--overwrite")  # broken/half-written shard / re-split
    if row.dataset == "tartanground":
        if dry_run:
            print("[dry ] python scripts/dataset/convert/convert_tartan_gt.py " + " ".join(args))
            return 0
        import convert_tartan_gt

        return int(convert_tartan_gt.main(args))
    if row.dataset == "tum_rgbd":
        if split_frames > 0:
            print("[info] TUM 转换器不支持 --frames-per-shard，保持单文件")
        if dry_run:
            print("[dry ] python scripts/dataset/convert/convert_tum.py " + " ".join(args))
            return 0
        import convert_tum

        return int(convert_tum.main(args))
    print(f"[skip] {row.key}: {row.state} 不能自动转换（需教师链路）")
    return 0


def shard_size_gb(path: Path) -> float:
    try:
        return path.stat().st_size / 1e9
    except OSError:
        return 0.0


def is_split_part(path: Path) -> bool:
    return bool(PART_RE.search(path.stem))


def needs_split(npz: Path | None, max_shard_gb: float, split_frames: int) -> bool:
    """A single big shard that should be re-cut before it enters the manifest."""
    if npz is None or split_frames <= 0 or max_shard_gb <= 0:
        return False
    if is_split_part(npz):
        return False  # already a _pN part
    return shard_size_gb(npz) >= max_shard_gb


def _unique_target(directory: Path, name: str) -> Path:
    target = directory / name
    stem, suffix = target.stem, target.suffix
    index = 1
    while target.exists():
        target = directory / f"{stem}-{index}{suffix}"
        index += 1
    return target


def retire_original(path: Path, unsplit_dir: Path, delete: bool) -> None:
    """Move (or delete) a replaced single-file shard so the manifest ignores it."""
    if delete:
        path.unlink(missing_ok=True)
        print(f"[split] 已删除原文件 {path.name}")
        return
    unsplit_dir.mkdir(parents=True, exist_ok=True)
    target = _unique_target(unsplit_dir, path.name)
    shutil.move(str(path), str(target))
    print(f"[split] 原文件移到 {target}")


def split_existing(
    rows: Sequence[Row],
    processed: Path,
    split_frames: int,
    max_shard_gb: float,
    unsplit_dir: Path,
    delete_unsplit: bool,
    dry_run: bool,
) -> int:
    """Re-convert oversized single-file shards so the manifest only gets parts.

    Returns the number of failures (0 = all good). The raw source is used, so
    host RAM never has to hold a multi-GB npz; the original file is moved to
    ``unsplit_dir`` (or deleted with ``delete_unsplit``) once the parts exist.
    """
    targets = [r for r in rows if needs_split(r.npz, max_shard_gb, split_frames)]
    if not targets:
        return 0
    failures = 0
    for row in targets:
        assert row.npz is not None
        size = shard_size_gb(row.npz)
        print(
            f"[split] {row.npz.name}（{size:.1f}G ≥ {max_shard_gb:g}G）"
            f"-> 重切为 {split_frames} 帧/片"
        )
        if row.dataset != "tartanground":
            print("[warn] 只有 TartanGround 能自动重切；请手动处理（或 --max-shard-gb 0）")
            failures += 1
            continue
        if row.source is None or not Path(row.source).is_dir():
            print("[warn] 原始序列目录不在，无法重切；保留原文件")
            failures += 1
            continue
        need_gb = size * 1.1  # parts + original coexist until the swap
        try:
            free_gb = shutil.disk_usage(processed).free / 1e9
        except OSError:
            free_gb = float("inf")
        if not dry_run and free_gb < need_gb:
            print(f"[warn] 磁盘不足，跳过重切（需 ~{need_gb:.1f}G，仅剩 {free_gb:.1f}G）")
            failures += 1
            continue
        code = convert_row(
            row,
            processed,
            dry_run,
            split_frames=split_frames,
            force_overwrite=True,
        )
        if code != 0:
            print(f"[error] 重切失败（exit {code}）：{row.key}；保留原文件")
            failures += 1
            continue
        if dry_run:
            continue
        parts = sorted(processed.glob(f"{row.shard_name}_p*.npz"))
        if not parts:
            print(f"[warn] 没有找到 {row.shard_name}_p*.npz，原文件保留")
            failures += 1
            continue
        print(f"[split] -> {len(parts)} 片")
        retire_original(row.npz, unsplit_dir, delete_unsplit)
    return failures


# ------------------------------------------------------------------- manifest
def test_source_shards() -> list[Path]:
    """Shards referenced by ``datasets/test/*/dataset.yaml`` (must not leak into train)."""
    out: list[Path] = []
    try:
        import yaml
    except Exception:  # noqa: BLE001 - holdout is optional; listing must not fail
        return out
    for card in sorted((ROOT / "datasets" / "test").glob("*/dataset.yaml")):
        try:
            cfg = yaml.safe_load(card.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            continue
        value = (cfg.get("data") or {}).get("shard")
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, str) and item.strip():
                path = Path(item.strip())
                out.append(path if path.is_absolute() else ROOT / path)
    return list(dict.fromkeys(out))


def holdout_stems() -> set[str]:
    """Trajectory keys referenced by ``datasets/test/*/dataset.yaml``.

    ``_pN`` is stripped so a *split* test trajectory takes all of its parts out of
    the training manifest, not just the one file the card happens to name. Keys are
    alias-insensitive (``tg_a_p1000`` and ``tg_a_data_diff_p1000`` -> ``a/p1000``),
    because test cards often reference the short alias while newer conversions use
    the canonical ``tg_<scene>_<data_*>_<p####>`` name.
    """
    return {_holdout_key(path.name) for path in test_source_shards()}


def _tg_route_seq(name: str) -> tuple[str, str | None, str] | None:
    """Parse ``tg_<scene>[_<data_*>|<route>]_<p####>`` into ``(scene, route_or_none, seq)``."""
    stem = PART_RE.sub("", Path(name).stem).lower()
    parts = stem.split("_")
    if len(parts) < 3 or parts[0] != "tg":
        return None
    scene, seq = parts[1], parts[-1]
    mid = [p for p in parts[2:-1] if p and p != "data"]
    return scene, ("_".join(mid) if mid else None), seq


def _holdout_key(name: str) -> str:
    """``tg_<scene>[_<data_*>]_<P####>`` -> ``<scene>/<p####>``; other names as-is."""
    parsed = _tg_route_seq(name)
    if parsed is not None:
        scene, _, seq = parsed
        return f"{scene}/{seq}"
    return PART_RE.sub("", Path(name).stem).lower()


def _matches_holdout(name: str, raw_stems: set[str], keys: set[str]) -> bool:
    parsed = _tg_route_seq(name)
    if parsed is None:
        return _holdout_key(name) in keys
    scene, route, seq = parsed
    for cand in raw_stems:
        cp = _tg_route_seq(cand)
        if cp is None:
            continue
        cs, cr, cq = cp
        if scene == cs and seq == cq and (route is None or cr is None or route == cr):
            return True
    return f"{scene}/{seq}" in keys and not raw_stems


def holdout_files(processed: Path, keys: Sequence[str] | set[str]) -> list[Path]:
    """Every shard in ``processed`` (recursive) that belongs to a held-out trajectory."""
    wanted = set(keys)
    if not wanted:
        return []
    raw_stems = {p.name for p in test_source_shards()}
    return [
        path
        for path in sorted(processed.rglob("*.npz"))
        if _matches_holdout(path.name, raw_stems, wanted)
    ]


def rebuild_manifest(processed: Path, val_ratio: float, holdout: bool) -> int:
    from lingbot_mono_vo.data.dataset import build_manifest  # lazy (torch)

    moved: list[tuple[Path, Path]] = []
    holdout_dir = ROOT / "data" / "holdout_npz"
    if holdout:
        targets = holdout_files(processed, holdout_stems())
        for path in targets:
            holdout_dir.mkdir(parents=True, exist_ok=True)
            temp = holdout_dir / path.name
            if temp.exists():  # leftover from a crashed run: never overwrite
                temp = _unique_target(holdout_dir, path.name)
            shutil.move(str(path), str(temp))
            moved.append((path, temp))
        if moved:
            print(f"[holdout] 暂时挪出 {len(moved)} 个测试源 shard（含同轨迹分片）")
    try:
        # Keep manifest paths repo-relative when possible (portable across machines).
        npz_dir = processed.resolve().relative_to(ROOT.resolve())
    except ValueError:
        npz_dir = processed
    try:
        counts = build_manifest(npz_dir=npz_dir, out_dir=processed, val_ratio=val_ratio)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] 重建清单失败: {exc}")
        return 4
    finally:
        for original, temp in moved:
            shutil.move(str(temp), str(original))
            print(f"[holdout] 挪回 {original.name}")
    print(f"[manifest] train={len(counts['train'])} val={len(counts['val'])} -> {processed}")
    return 0


# ------------------------------------------------------------------------ CLI
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="查看哪些序列缺训练 shard，并多选转换后重建清单。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "tartanground", "tum_rgbd", "grandtour"],
        default="all",
        help="扫描哪个数据集（默认 all；TartanGround 可自动转换，GrandTour 只列出）",
    )
    parser.add_argument("--select", action="store_true", help="交互多选缺 shard 的序列")
    parser.add_argument("--all", action="store_true", help="非交互：转换所有缺 shard 的序列")
    parser.add_argument("--rebuild-manifest", action="store_true", help="只重建 train/val 清单")
    parser.add_argument("--no-manifest", action="store_true", help="转换后不重建清单")
    parser.add_argument("--no-holdout", action="store_true", help="重建清单时不挪出测试源 shard")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument(
        "--split-frames",
        type=int,
        default=DEFAULT_SPLIT_FRAMES,
        help=f"转换/重切时每个 shard 的帧数（0=不切；默认 {DEFAULT_SPLIT_FRAMES}，约 0.4–0.7GB/片）",
    )
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=DEFAULT_MAX_SHARD_GB,
        help=f"已有 shard 超过该大小就在重建清单前自动重切（0=关闭；默认 {DEFAULT_MAX_SHARD_GB:g}G）",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="等价 --split-frames 0 --max-shard-gb 0（不自动切）",
    )
    parser.add_argument(
        "--unsplit-dir",
        type=Path,
        default=DEFAULT_UNSPLIT,
        help="被切掉的大 shard 移到这里（默认 data/processed_unsplit）",
    )
    parser.add_argument(
        "--delete-unsplit",
        action="store_true",
        help="重切后直接删除原大文件（默认移到 --unsplit-dir 保留）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的转换命令")
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--download-root", type=Path, default=DEFAULT_DOWNLOAD)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED)
    return parser


def _print_rows(rows: Sequence[Row]) -> None:
    print(f"{'序号':>4}  {'状态':<7} {'数据集':<13} {'序列':<52} shard")
    print("-" * 110)
    index = 0
    for row in rows:
        if row.state in CONVERTIBLE:
            index += 1
            marker = str(index)
        else:
            marker = "-"
        if row.npz is None:
            shard = "-"
        elif row.n_parts > 1:
            shard = f"{row.shard_name}_p1..p{row.n_parts}.npz"
        else:
            shard = row.npz.name
        print(f"{marker:>4}  {row.state:<7} {row.dataset:<13} {row.key:<52} {shard}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    split_frames = 0 if args.no_split else max(0, int(args.split_frames))
    max_shard_gb = 0.0 if args.no_split else max(0.0, float(args.max_shard_gb))
    datasets = ["tartanground", "tum_rgbd", "grandtour"] if args.dataset == "all" else [args.dataset]
    rows = printable(build_rows(datasets, args.train_root, args.download_root, args.processed_dir))
    order = (OK, STALE, BROKEN, MISSING, HOLDOUT, MANUAL)
    counts = {state: sum(1 for r in rows if r.state == state) for state in order}
    print(f"[scan] {len(rows)} 条序列: " + " / ".join(f"{k}={v}" for k, v in counts.items()))
    _print_rows(rows)

    if counts[STALE]:
        print(
            f"[hint] {counts[STALE]} 个 shard 不在清单里（清单是快照）："
            "`--rebuild-manifest`，或转换后会自动重建"
        )
    if counts[HOLDOUT]:
        print(
            f"[info] {counts[HOLDOUT]} 条是测试源（datasets/test/*/dataset.yaml）："
            "按设计不进训练清单，无需处理"
        )
    if counts[MANUAL]:
        print("[hint] GrandTour 需要教师：先 extract_dataset_frames + prepare_all（见 datasets/train/README §4.3）")
    big = [r for r in rows if needs_split(r.npz, max_shard_gb, split_frames)]
    if big:
        print(
            f"[hint] {len(big)} 个单文件 shard ≥ {max_shard_gb:g}G：转换/重建清单前会自动切成 "
            f"{split_frames} 帧/片（原文件移到 {args.unsplit_dir}；--no-split 关闭）"
        )

    candidates = [row for row in rows if row.state in CONVERTIBLE]
    rc = 0
    if args.select and candidates:
        try:
            answer = input(
                f"选择要转换的序号（1..{len(candidates)}，如 1,3,5 / all / 回车=不转换）: "
            )
            picked = parse_selection(answer, len(candidates))
        except (EOFError, KeyboardInterrupt):
            print("\n[abort] 未选择，退出")
            return 0
        except ValueError as exc:
            print(f"[error] {exc}")
            return 2
    elif args.all:
        picked = list(range(1, len(candidates) + 1))
    else:
        picked = []

    if (args.select or args.all) and not candidates:
        print("[info] 没有缺 shard 的序列，无需转换")

    converted = 0
    for index in picked:
        row = candidates[index - 1]
        print(f"\n=== [{index}/{len(candidates)}] {row.dataset} {row.key} -> {row.shard_name}.npz ===")
        code = convert_row(row, args.processed_dir, args.dry_run, split_frames=split_frames)
        if code != 0:
            print(f"[error] 转换失败（exit {code}）: {row.key}")
            rc = 3
            break
        converted += 1
        if not args.dry_run and row.npz is not None and row.npz.exists():
            parts = sorted(args.processed_dir.glob(f"{row.shard_name}_p*.npz"))
            if parts and not is_split_part(row.npz):
                retire_original(row.npz, args.unsplit_dir, args.delete_unsplit)

    need_manifest = args.rebuild_manifest or (converted > 0 and not args.no_manifest)

    if args.dry_run:
        split_targets = 0
        if need_manifest:
            split_targets = len([r for r in rows if needs_split(r.npz, max_shard_gb, split_frames)])
            split_existing(
                rows,
                args.processed_dir,
                split_frames,
                max_shard_gb,
                args.unsplit_dir,
                args.delete_unsplit,
                dry_run=True,
            )
        print(f"[dry ] 转换 {len(picked)} 个 + 重切 {split_targets} 个（未写盘）")
        return rc

    if converted:
        print(f"[convert] 完成 {converted} 个 shard -> {args.processed_dir}")

    if need_manifest:
        failures = split_existing(
            rows,
            args.processed_dir,
            split_frames,
            max_shard_gb,
            args.unsplit_dir,
            args.delete_unsplit,
            dry_run=False,
        )
        if failures:
            print(f"[warn] {failures} 个 shard 未能自动重切；清单仍会包含原文件")
            rc = max(rc, 3)
        code = rebuild_manifest(args.processed_dir, args.val_ratio, holdout=not args.no_holdout)
        rc = max(rc, code)
    elif (args.select or args.all) and picked and args.no_manifest:
        print("[manifest] 已跳过重建（--no-manifest）；下次训练前记得手动重建")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
