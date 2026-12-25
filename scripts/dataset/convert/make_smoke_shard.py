#!/usr/bin/env python3
"""Generate synthetic training shards for an end-to-end smoke run.

Lets you exercise `scripts/train/run/train_distill.py` (dataset -> 5-channel input ->
backbone -> GQA + 2D/3D RoPE -> three losses -> backward -> checkpoint) on CPU
in about a minute, before spending GPU hours on the real cluster.

The shards follow docs/02 §4, except `teacher_special` (which the LingBot-Map 2.0
path cannot provide), so this also validates the "token distillation skipped" path.

Usage:
  python scripts/dataset/convert/make_smoke_shard.py --out-dir data/processed_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))


def make_sequence(
    frames: int,
    height: int,
    width: int,
    seed: int,
    step_m: float = 0.05,
    include_teacher: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    h_d, w_d = height // 4, width // 4

    images = rng.integers(0, 255, size=(frames, height, width, 3), dtype=np.uint8)

    # Pinhole intrinsics for the synthetic canvas.
    fx = fy = 0.8 * width
    intrinsics = np.tile(np.array([[fx, fy, width / 2, height / 2]], np.float32), (frames, 1))

    # Straight forward motion along +z with a gentle yaw, in metres.
    poses = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
    for i in range(frames):
        yaw = 0.02 * i
        c, s = np.cos(yaw), np.sin(yaw)
        poses[i, :3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
        poses[i, :3, 3] = np.array([0.0, 0.0, step_m * i], np.float32)

    depth = np.full((frames, h_d, w_d), 2.0, np.float32)
    depth += rng.normal(0.0, 0.01, size=depth.shape).astype(np.float32)
    conf = np.full((frames, h_d, w_d), 3.0, np.float16)

    payload = dict(
        images=images,
        intrinsics=intrinsics,
        pose_c2w_metric=poses,
        depth_metric=depth.astype(np.float16),
        depth_conf=conf,
        scale_valid=np.array(True),
    )
    if include_teacher:
        payload["teacher_special"] = rng.normal(size=(frames, 6, 2048)).astype(np.float16)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Create synthetic shards for a CPU smoke run.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_smoke"))
    parser.add_argument("--sequences", type=int, default=2)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--height", type=int, default=84, help="Must be divisible by 14 and 4.")
    parser.add_argument("--width", type=int, default=112, help="Must be divisible by 14 and 4.")
    parser.add_argument("--include-teacher", action="store_true", help="Add teacher_special [S,6,2048].")
    args = parser.parse_args()

    if args.height % 14 or args.width % 14 or args.height % 4 or args.width % 4:
        raise SystemExit("height/width must be divisible by both 14 and 4")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(args.sequences):
        payload = make_sequence(
            args.frames,
            args.height,
            args.width,
            seed=i,
            include_teacher=args.include_teacher,
        )
        path = args.out_dir / f"seq_{i:06d}.npz"
        np.savez_compressed(path, **payload)
        paths.append(str(path.as_posix()))
        print(f"[make] {path}  images={payload['images'].shape}")

    manifest = args.out_dir / "manifest_smoke.json"
    manifest.write_text(json.dumps({"sequences": paths}, indent=2), encoding="utf-8")
    print(f"[make] manifest -> {manifest} ({len(paths)} sequences)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
