#!/usr/bin/env python3
"""Build train/val manifests for GCT-Small-VO distillation training.

Scans a directory of ``.npz`` shards produced by ``scripts/dataset/teacher/extract_teacher_gt.py``
and writes ``train_manifest.json`` / ``val_manifest.json`` (consumed by
``configs/train_distill.yaml -> data.train_manifest``).

Usage:
  python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --out-dir data/processed --val-ratio 0.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from lingbot_mono_vo.data.dataset import build_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build npz shard manifests for training.")
    parser.add_argument("--npz-dir", type=Path, required=True, help="Directory containing .npz shards.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write the manifests (default: the same --npz-dir, i.e. next to the shards).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (default: 0.1).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pattern", default="**/*.npz", help="Glob pattern relative to --npz-dir.")
    args = parser.parse_args()

    build_manifest(
        npz_dir=args.npz_dir,
        out_dir=args.out_dir if args.out_dir is not None else args.npz_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        pattern=args.pattern,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
