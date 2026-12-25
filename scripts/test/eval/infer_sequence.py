#!/usr/bin/env python3
"""Run a trained GCT-Small-VO checkpoint over one shard and dump metric trajectories.

This is the piece that closes the loop ``train -> evaluate -> deploy``: the trainer
only reports loss terms, and ``eval_se3_metric.py`` needs a npz that contains
``pose_c2w_metric [S,4,4]``. This script produces both the prediction and the GT
slice in the format the evaluator expects.

Usage:
  python scripts/test/eval/infer_sequence.py \
      --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
      --shard data/processed/shard_0000.npz \
      --out   outputs/eval/shard_0000_pred.npz

  python scripts/test/eval/eval_se3_metric.py \
      --pred-npz outputs/eval/shard_0000_pred.npz \
      --gt-npz   outputs/eval/shard_0000_gt.npz

The clip is the first ``--max-frames`` frames (default 64). Frames beyond that need
clip stitching, which lives in ``scripts/test/odometry/run_odometry.py`` (continuous world frame).
Use that script when you want a real odometry stream; this one is for a single-clip
SE(3) metric check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_ROOT / "scripts" / "train" / "run"))

from lingbot_mono_vo.data.dataset import IMAGENET_MEAN, IMAGENET_STD, load_sequence  # noqa: E402
from lingbot_mono_vo.geometry.ray_map import build_ray_map, resize_crop_with_intrinsics  # noqa: E402
from lingbot_mono_vo.geometry.rotation6d import se3_from_t_rot6d  # noqa: E402

from train_distill import build_model_from_yaml, load_yaml  # noqa: E402


def build_clip(
    shard: Path, max_frames: int, target_hw: tuple[int, int], start: int = 0
) -> tuple[torch.Tensor, np.ndarray]:
    """Reproduce the *validation* preprocessing of ``FoldbackSequenceDataset``."""
    data = load_sequence(shard)
    images = data["images"]
    intrinsics = data["intrinsics"].astype(np.float32)
    poses = data["pose_c2w_metric"].astype(np.float32)
    total = int(images.shape[0])
    stop = min(total, start + max_frames)
    idxs = np.arange(start, stop)

    h_out, w_out = target_hw
    rgb = np.empty((len(idxs), h_out, w_out, 3), dtype=np.float32)
    intr = np.empty((len(idxs), 4), dtype=np.float32)
    for k, fi in enumerate(idxs):
        cropped, new_intr = resize_crop_with_intrinsics(images[fi], tuple(intrinsics[fi]), (h_out, w_out))
        rgb[k] = cropped.astype(np.float32) / 255.0
        intr[k] = np.asarray(new_intr, dtype=np.float32)

    rgb_t = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()
    rgb_t = (rgb_t - torch.from_numpy(IMAGENET_MEAN)) / torch.from_numpy(IMAGENET_STD)
    ray = build_ray_map(h_out, w_out, torch.from_numpy(intr), dtype=torch.float32)
    clip = torch.cat([rgb_t, ray], dim=1).unsqueeze(0)  # [1,S,5,H,W]
    return clip, poses[idxs]


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump metric poses for one shard.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True, help="npz shard built by convert_v2_npz.py")
    parser.add_argument("--out", type=Path, required=True, help="Where to write pose_c2w_metric (pred).")
    parser.add_argument("--gt-out", type=Path, default=None, help="Where to write the GT slice (default: <out>_gt.npz).")
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--height", type=int, default=None, help="Default: middle (2nd) train_resolutions bucket height.")
    parser.add_argument("--width", type=int, default=None)
    args = parser.parse_args()

    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)
    buckets = train_cfg["data"]["train_resolutions"]
    hw = (args.height, args.width)
    if hw[0] is None or hw[1] is None:
        bucket = buckets[min(1, len(buckets) - 1)]  # middle bucket by default
        hw = (int(bucket[0]), int(bucket[1]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_yaml(model_cfg, train_cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[ckpt] step={ckpt.get('step', '?') if isinstance(ckpt, dict) else '?'} best_val={ckpt.get('best_val', float('nan')) if isinstance(ckpt, dict) else float('nan')}")
    if missing or unexpected:
        print(f"[warn] missing={list(missing)[:6]} unexpected={list(unexpected)[:6]}")

    clip, gt = build_clip(args.shard, args.max_frames, hw, args.start_frame)
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        outputs = model(clip.to(device), run_depth=False)
    pose9d = outputs["pose9d"]
    assert isinstance(pose9d, torch.Tensor)
    pred = se3_from_t_rot6d(pose9d.float())[0].cpu().numpy().astype(np.float32)  # [S,4,4]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, pose_c2w_metric=pred)
    gt_out = args.gt_out or args.out.with_name(args.out.stem + "_gt.npz")
    np.savez_compressed(gt_out, pose_c2w_metric=gt.astype(np.float32))

    path = float(np.linalg.norm(np.diff(pred[:, :3, 3], axis=0), axis=-1).sum())
    gt_path = float(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=-1).sum())
    print(f"[pred] {pred.shape} -> {args.out}")
    print(f"[gt]   {gt.shape} -> {gt_out}")
    print(f"[path] predicted {path:.3f} m vs GT {gt_path:.3f} m ({hw[0]}x{hw[1]}, {len(pred)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
