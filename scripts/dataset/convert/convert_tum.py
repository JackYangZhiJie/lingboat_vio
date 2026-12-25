#!/usr/bin/env python3
"""Convert a TUM RGB-D sequence folder into a training shard.

Why this exists
---------------
``fetch_tum_samples.py`` can download the two demo sequences and build shards in
one go, but it always reads ``data/raw/tum_rgbd``. To make TUM a **first-class
dataset** (download -> stage -> convert -> manifest -> train, same as
TartanGround / GrandTour), this script converts any staged sequence folder:

    datasets/train/tum_rgbd/rgbd_dataset_freiburg2_pioneer_slam/
      -> data/processed/tum_pioneer_slam.npz

The shard uses the same schema as ``convert_tartan_gt.py`` / ``convert_v2_npz.py``
(metric GT, aligned depth, per-frame intrinsics), so ``build_manifest.py`` and
``train_distill.py`` pick it up with no special casing.

Examples
--------
    python scripts/dataset/convert/convert_tum.py \
        --seq-dir datasets/train/tum_rgbd/rgbd_dataset_freiburg2_pioneer_slam

    python scripts/dataset/convert/convert_tum.py \
        --seq-dir datasets/train/tum_rgbd/rgbd_dataset_freiburg2_pioneer_slam \
        --seq tum_pioneer_slam --fps 10 --max-frames 300

Exit codes: 0 = ok, 2 = bad input / output exists (use ``--overwrite``).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
for _p in (SCRIPTS, ROOT / "scripts" / "dataset" / "download"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fetch_tum_samples import SEQUENCES, export_shard  # noqa: E402

FOLDER_TO_NAME = {meta["folder"]: name for name, meta in SEQUENCES.items()}


def default_seq_name(seq_dir: Path) -> str:
    """``rgbd_dataset_freiburg2_pioneer_slam`` -> ``tum_pioneer_slam`` when known."""
    return FOLDER_TO_NAME.get(seq_dir.name) or seq_dir.name.removeprefix("rgbd_dataset_")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TUM RGB-D sequence folder -> training shard (.npz)."
    )
    parser.add_argument("--seq-dir", type=Path, required=True,
                        help="TUM sequence folder (contains groundtruth.txt / rgb.txt / depth.txt).")
    parser.add_argument("--seq", default=None,
                        help="Output shard name (default: known alias, else folder name without rgbd_dataset_).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--fps", type=float, default=10.0, help="Resampled frame rate (default 10).")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap frames (0 = all).")
    parser.add_argument("--max-dt", type=float, default=0.02,
                        help="Max RGB<->depth / RGB<->GT timestamp gap in seconds (default 0.02).")
    parser.add_argument("--depth-stride", type=int, default=4,
                        help="Depth downsampling factor (default 4, same as other converters).")
    parser.add_argument("--camera", choices=["freiburg1", "freiburg2", "freiburg3"], default=None,
                        help="TUM intrinsics preset; default: inferred from the folder name.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing shard.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    seq_dir = args.seq_dir
    if not seq_dir.is_dir():
        print(f"[error] 序列目录不存在: {seq_dir}")
        return 2
    if not (seq_dir / "groundtruth.txt").is_file():
        print(f"[error] {seq_dir} 下没有 groundtruth.txt；这不是 TUM RGB-D 序列目录")
        return 2

    seq = args.seq or default_seq_name(seq_dir)
    out_npz = args.out_dir / f"{seq}.npz"
    if out_npz.exists() and not args.overwrite:
        print(f"[error] {out_npz} 已存在；加 --overwrite 覆盖")
        return 2

    try:
        stats = export_shard(
            seq_dir,
            out_npz,
            fps=args.fps,
            max_frames=args.max_frames,
            max_dt=args.max_dt,
            depth_stride=args.depth_stride,
            camera=args.camera,
        )
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"[error] {exc}")
        return 2

    print(
        f"[shard] {seq}: {stats['frames']} frames, GT 轨迹长度 {stats['length_m']:.2f} m "
        f"-> {out_npz}"
    )
    print("[next] python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
