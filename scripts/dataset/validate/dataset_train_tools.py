#!/usr/bin/env python3
"""Shared implementation for ``datasets/train/<dataset>/plot_odometry.py``.

The per-dataset scripts are thin wrappers around this module so the plotting
logic lives in one place (repo convention: library-ish helpers live in
``scripts/`` and are imported by thin entry points).

``plot_tartanground_main``
    Discover every TartanGround sequence under the train zone (or an explicit
    ``--data-dir``), export its ``pose_<cam>.txt`` GT to the standard
    ``trajectory.npz``, and draw one top-view PNG per sequence.

``plot_grandtour_main``
    Same for GrandTour missions, reading ``cpt7_ie_tc_odometry`` (zarr folder
    or ``.tar``; needs ``zarr`` + ``numcodecs``). Default ``--stride 10``
    because a mission carries ~70k GT samples.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
for _p in (SCRIPTS, ROOT / "scripts" / "dataset" / "convert", ROOT / "scripts" / "dataset" / "download", ROOT / "scripts" / "test" / "plot"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import export_gt_trajectory as egt
import fetch_tum_samples as ftum
import plot_trajectory as pt

TUM_FOLDER_TO_NAME = {meta["folder"]: name for name, meta in ftum.SEQUENCES.items()}


def slugify(relative: Path | str) -> str:
    """``SceneA/Data_diff/P1000`` -> ``scenea_data_diff_p1000``.

    Accepts both ``Path`` (TartanGround relative paths) and plain strings
    (GrandTour mission names).
    """
    text = re.sub(r"[^0-9A-Za-z]+", "_", Path(relative).as_posix())
    return text.strip("_").lower()


def discover_tartanground(root: Path, camera: str = "lcam_front") -> list[Path]:
    """Sequence folders = ``<scene>/<Data_*>/<P####>`` with pose data."""
    root = Path(root)
    found: list[Path] = []
    if not root.is_dir():
        return found
    for seq in sorted(root.glob("*/*/*")):
        if not seq.is_dir():
            continue
        if (seq / f"pose_{camera}.txt").is_file() or (seq / "metadata.zip").is_file():
            found.append(seq)
    return found


def discover_grandtour(root: Path, stream: str = "cpt7_ie_tc_odometry") -> list[Path]:
    """Mission folders carrying ``data/<stream>/`` or ``data/<stream>.tar``."""
    root = Path(root)
    found: list[Path] = []
    if not root.is_dir():
        return found
    for mission in sorted(p for p in root.iterdir() if p.is_dir()):
        data_dir = mission / "data"
        if (data_dir / stream).exists() or (data_dir / f"{stream}.tar").exists():
            found.append(mission)
    return found


def tum_name(folder_name: str) -> str:
    """``rgbd_dataset_freiburg2_pioneer_slam`` -> ``tum_pioneer_slam``."""
    return TUM_FOLDER_TO_NAME.get(folder_name) or slugify(folder_name.removeprefix("rgbd_dataset_"))


def discover_tum(root: Path) -> list[Path]:
    """TUM sequence folders carrying ``groundtruth.txt``."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "groundtruth.txt").is_file())


def _common_plot_args(
    parser: argparse.ArgumentParser,
    default_out: Path,
    default_gt: Path,
    stride: int = 1,
) -> None:
    parser.add_argument("--data-dir", type=Path, default=None, help="Override the dataset root.")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="只处理指定序列：相对路径（Scene/Data_*/P####）/ 输出名（slug）/ 前缀（场景名）/ 子串（p1000）；可多个。",
    )
    parser.add_argument("--stride", type=int, default=stride, help="Keep every N-th GT sample.")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap samples per sequence.")
    parser.add_argument("--gt-dir", type=Path, default=default_gt, help="Where exported GT npz lives.")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Where PNGs are written.")
    parser.add_argument("--plane", choices=["xz", "xy", "yz"], default="xz")
    parser.add_argument("--refresh", action="store_true", help="Re-export GT even if npz exists.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="只导出 _gt/<seq>/trajectory.*（npz/csv/tum），不生成 PNG。",
    )


def _normalize_filter(token: str) -> str:
    """``..\\AbandonedSchool/Data_diff/P1000\\`` -> ``abandonedschool/data_diff/p1000``."""
    return token.strip().replace("\\", "/").strip("/").lower()


def sequence_keys(seq: Path, root: Path) -> tuple[str, str]:
    """``(relative path, slug)`` for one sequence folder under ``root``."""
    rel = Path(seq).relative_to(root).as_posix()
    return rel, slugify(rel)


def _matches_sequence(rel: str, slug: str, tokens: Sequence[str] | None) -> bool:
    """Match one sequence against the ``--only`` tokens (case-insensitive).

    Accepted per token (``/`` or ``\\`` separators):

    * exact relative path: ``AbandonedSchool/Data_diff/P1000``
    * exact output slug: ``abandonedschool_data_diff_p1000``
    * a path with a prefix (absolute path, ``./datasets/...``): suffix match
    * a scene / ``Data_*`` prefix: ``AbandonedSchool``, ``AbandonedSchool/Data_diff``
    * any substring: ``p1000``, ``Data_diff`` (the old behaviour)
    """
    if not tokens:
        return True
    rel_low = rel.lower()
    for raw in tokens:
        token = _normalize_filter(raw)
        if not token:
            continue
        if token == rel_low or token == slug.lower():
            return True
        if token.endswith("/" + rel_low):  # absolute / prefixed path
            return True
        if rel_low.startswith(token + "/"):  # scene or Data_* prefix
            return True
        if token in rel_low or token in slug:  # substring (p1000, Data_diff, ...)
            return True
    return False


def select_sequences(
    sequences: Sequence[Path], root: Path, only: Sequence[str] | None
) -> list[Path]:
    """Filter sequence folders (TartanGround layout) with ``--only``."""
    if not only:
        return list(sequences)
    return [
        seq for seq in sequences if _matches_sequence(*sequence_keys(seq, root), tokens=only)
    ]


def _report_matches(labels: Sequence[str], only: Sequence[str] | None, limit: int = 10) -> None:
    """Print which sequences the filter selected so ``--only`` is never a guess."""
    if not only:
        return
    print(f"[filter] --only {' '.join(only)} -> {len(labels)} 段")
    for label in labels[:limit]:
        print(f"         {label}")
    if len(labels) > limit:
        print(f"         ... 其余 {len(labels) - limit} 段")
    if not labels:
        print("         （没有匹配；可用相对路径如 AbandonedSchool/Data_diff/P1000 或子串 p1000）")


def _plot_one(label: str, npz_path: Path, out_png: Path, plane: str, no_plot: bool) -> int:
    if no_plot:
        return 0
    try:
        poses, _ = pt.load_trajectory(npz_path)
        pt.plot_curves([(label, pt.align_origin(poses))], out_png, plane=plane, title=label)
    except RuntimeError as exc:
        print(f"[plot] {exc}")
        return 3
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}")
        return 2
    return 0


def plot_tartanground_main(dataset_dir: Path, argv: Sequence[str] | None = None) -> int:
    dataset_dir = Path(dataset_dir)
    parser = argparse.ArgumentParser(
        description="TartanGround: GT odometry (pose_<cam>.txt) -> one PNG per sequence."
    )
    _common_plot_args(
        parser,
        default_out=ROOT / "datasets" / "plots" / "train" / "tartanground",
        default_gt=dataset_dir / "_gt",
    )
    parser.add_argument("--camera", default="lcam_front")
    parser.add_argument("--fps", type=float, default=0.0, help="0 = auto (metadata time_step).")
    args = parser.parse_args(argv)

    roots = [args.data_dir] if args.data_dir else [dataset_dir, ROOT / "data" / "raw" / "tartanground"]
    root = next((r for r in roots if discover_tartanground(r, args.camera)), None)
    if root is None:
        print(
            "[error] 找不到 TartanGround 序列（<scene>/<Data_*>/<P####>/pose_*.txt 或 metadata.zip）。\n"
            "        先下载：python datasets/download/download.py --dataset tartanground --hf-mirror\n"
            "        再解压：python datasets/train/stage.py --dataset tartanground\n"
            f"        已尝试: {', '.join(str(r) for r in roots)}"
        )
        return 2

    sequences = discover_tartanground(root, args.camera)
    matched = select_sequences(sequences, root, args.only)
    _report_matches([sequence_keys(seq, root)[0] for seq in matched], args.only)
    sequences = matched
    if args.only and not sequences:
        print("[error] --only 没有匹配任何序列；先不加 --only 看清单，或用相对路径（Scene/Data_*/P####）")
        return 2
    print(f"[data] {len(sequences)} TartanGround sequence(s) under {root}")

    rc = 0
    for seq in sequences:
        slug = slugify(seq.relative_to(root))
        gt_dir = args.gt_dir / slug
        npz_path = gt_dir / "trajectory.npz"
        out_png = args.out_dir / f"{slug}.png"
        if args.dry_run:
            print(f"  [dry] {seq} -> {npz_path} -> {out_png}")
            continue
        if args.refresh or not npz_path.is_file():
            egt.export(
                "tartanground",
                gt_dir,
                seq_dir=seq,
                camera=args.camera,
                fps=args.fps,
                stride=args.stride,
                max_frames=args.max_frames,
            )
        else:
            print(f"[gt] reuse {npz_path}")
        rc = max(rc, _plot_one(f"TartanGround GT · {slug}", npz_path, out_png, args.plane, args.no_plot))

    if args.no_plot:
        print("[plot] skipped (--no-plot)")
    else:
        print(f"[done] PNGs -> {args.out_dir}")
    return rc


def plot_grandtour_main(dataset_dir: Path, argv: Sequence[str] | None = None) -> int:
    dataset_dir = Path(dataset_dir)
    parser = argparse.ArgumentParser(
        description="GrandTour: Novatel IE GT odometry (zarr) -> one PNG per mission."
    )
    _common_plot_args(
        parser,
        default_out=ROOT / "datasets" / "plots" / "train" / "grandtour",
        default_gt=dataset_dir / "_gt",
        stride=10,
    )
    parser.add_argument("--stream", default="cpt7_ie_tc_odometry")
    parser.add_argument("--quat-order", choices=["xyzw", "wxyz"], default="xyzw")
    parser.add_argument("--orien", choices=["b2w", "w2b"], default="b2w")
    args = parser.parse_args(argv)

    roots = [args.data_dir] if args.data_dir else [dataset_dir, ROOT / "data" / "raw" / "grandtour"]
    root = next((r for r in roots if discover_grandtour(r, args.stream)), None)
    if root is None:
        print(
            "[error] 找不到 GrandTour mission（data/cpt7_ie_tc_odometry 或 .tar）。\n"
            "        先下载：python datasets/download/download.py --dataset grandtour --minimal --hf-mirror\n"
            "        再解压：python datasets/train/stage.py --dataset grandtour\n"
            f"        已尝试: {', '.join(str(r) for r in roots)}"
        )
        return 2

    if importlib.util.find_spec("zarr") is None:
        print(
            "[error] 读取 GrandTour GT 需要可选依赖：\n"
            "        pip install 'zarr>=2.18,<3' numcodecs   （或 pip install -e \".[gt]\"）\n"
            "        没有 zarr 时也可以直接对已经转换好的 shard 用 --kind shard。"
        )
        return 3

    missions = discover_grandtour(root, args.stream)
    if args.only:
        missions = [m for m in missions if _matches_sequence(m.name, slugify(m.name), args.only)]
        _report_matches([m.name for m in missions], args.only)
        if not missions:
            print("[error] --only 没有匹配任何 mission；先不加 --only 看清单")
            return 2
    print(f"[data] {len(missions)} GrandTour mission(s) under {root}")

    rc = 0
    for mission in missions:
        slug = slugify(mission.name)
        gt_dir = args.gt_dir / slug
        npz_path = gt_dir / "trajectory.npz"
        out_png = args.out_dir / f"{slug}.png"
        if args.dry_run:
            print(f"  [dry] {mission} -> {npz_path} -> {out_png}")
            continue
        if args.refresh or not npz_path.is_file():
            try:
                egt.export(
                    "grandtour",
                    gt_dir,
                    mission_dir=mission,
                    stream=args.stream,
                    quat_order=args.quat_order,
                    orien=args.orien,
                    stride=args.stride,
                    max_frames=args.max_frames,
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"[error] {mission}: {exc}")
                rc = max(rc, 2)
                continue
        else:
            print(f"[gt] reuse {npz_path}")
        rc = max(rc, _plot_one(f"GrandTour GT · {slug}", npz_path, out_png, args.plane, args.no_plot))

    if args.no_plot:
        print("[plot] skipped (--no-plot)")
    else:
        print(f"[done] PNGs -> {args.out_dir}")
    return rc


def plot_tum_main(dataset_dir: Path, argv: Sequence[str] | None = None) -> int:
    dataset_dir = Path(dataset_dir)
    parser = argparse.ArgumentParser(
        description="TUM RGB-D: mocap groundtruth.txt -> one PNG per sequence."
    )
    _common_plot_args(
        parser,
        default_out=ROOT / "datasets" / "plots" / "train" / "tum_rgbd",
        default_gt=dataset_dir / "_gt",
    )
    args = parser.parse_args(argv)

    if args.data_dir:
        roots = [args.data_dir]
    else:
        roots = [
            dataset_dir,
            ROOT / "datasets" / "download" / "tum_rgbd",
            ROOT / "data" / "raw" / "tum_rgbd",
        ]
    root = next((r for r in roots if discover_tum(r)), None)
    if root is None:
        print(
            "[error] 找不到 TUM 序列（<seq>/groundtruth.txt）。\n"
            "        先下载：python datasets/download/download.py --dataset tum_rgbd --hf-mirror\n"
            "        再解压：python datasets/train/stage.py --dataset tum_rgbd\n"
            f"        已尝试: {', '.join(str(r) for r in roots)}"
        )
        return 2

    sequences = discover_tum(root)
    if args.only:
        sequences = [s for s in sequences if _matches_sequence(s.name, tum_name(s.name), args.only)]
        _report_matches([s.name for s in sequences], args.only)
        if not sequences:
            print("[error] --only 没有匹配任何序列；先不加 --only 看清单")
            return 2
    print(f"[data] {len(sequences)} TUM sequence(s) under {root}")

    rc = 0
    for seq in sequences:
        slug = tum_name(seq.name)
        gt_dir = args.gt_dir / slug
        npz_path = gt_dir / "trajectory.npz"
        out_png = args.out_dir / f"{slug}.png"
        if args.dry_run:
            print(f"  [dry] {seq} -> {npz_path} -> {out_png}")
            continue
        if args.refresh or not npz_path.is_file():
            try:
                egt.export(
                    "tum",
                    gt_dir,
                    seq_dir=seq,
                    stride=args.stride,
                    max_frames=args.max_frames,
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"[error] {seq}: {exc}")
                rc = max(rc, 2)
                continue
        else:
            print(f"[gt] reuse {npz_path}")
        rc = max(rc, _plot_one(f"TUM GT · {slug}", npz_path, out_png, args.plane, args.no_plot))

    if args.no_plot:
        print("[plot] skipped (--no-plot)")
    else:
        print(f"[done] PNGs -> {args.out_dir}")
    return rc
