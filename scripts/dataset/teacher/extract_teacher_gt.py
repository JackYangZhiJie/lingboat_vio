#!/usr/bin/env python3
"""[LEGACY / v1-only] Offline Teacher pseudo-GT & special-token extractor.

⚠️ The LingbotMap **v1 source tree is retired**. This script imports
`lingbot_map.models.gct_stream` and only works if that (now obsolete) repo is still
present locally. The supported path for LingBot-Map **2.0** is::

    # 1) run 2.0 inference (per LingBot-Map 2.0 doc)
    python infer.py --checkpoint ... --config ... --images data/frames \
        --output outputs/test --keyframe-interval N

    # 2) convert its npz into our shard format
    python scripts/dataset/teacher/probe_v2_repo.py --npz outputs/test
    python scripts/dataset/convert/convert_v2_npz.py --npz outputs/test --images data/frames \
        --known-distance 10.0 --out data/processed/corridor_001.npz

2.0 does not expose the 2048-d intermediate aggregator tokens, so shards produced
that way have no `teacher_special` and the token-distillation loss is skipped.

Legacy behaviour (if a v1 tree still exists): runs GCTStream on monocular videos or
image folders, calibrates true metric scale s = h_0 / d_pred via tilt-constrained
ground-plane RANSAC on the anchor frames (zero LiDAR / IMU / leg-odom required),
and saves compact .npz training shards.

Usage:
  python scripts/dataset/teacher/extract_teacher_gt.py \
      --video /path/to/corridor.mp4 \
      --model-path weights/lingbot-map.pt \
      --lingbot-repo /path/to/LingbotMap \
      --known-distance 10.0 \
      --output data/processed/corridor_001.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from lingbot_mono_vo.geometry.metric_scale import estimate_scale_from_route


def _extract_frames(video_path: Path | None, image_folder: Path | None, target_fps: float) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(src_fps / target_fps))
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()
    elif image_folder is not None:
        paths = sorted(
            [p for p in image_folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        for p in paths:
            bgr = cv2.imread(str(p))
            if bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    else:
        raise ValueError("Provide either --video or --image-folder.")
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract metric pseudo-GT using LingBot-Map v1.")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--image-folder", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=15.0, help="Sampling FPS for video input.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--lingbot-repo",
        type=Path,
        default=Path("/home/yangzhijie/Program/LingbotMap"),
        help="Path to local LingbotMap v1 repo.",
    )
    parser.add_argument("--known-distance", type=float, default=None, help="Known total walked distance (meters).")
    parser.add_argument("--image-size", type=int, default=518, help="Teacher width (keep <=518 on 16GB GPU).")
    parser.add_argument("--max-frames", type=int, default=256, help="Max frames per shard (16GB VRAM safe).")
    parser.add_argument("--use-sdpa", action="store_true", help="Use PyTorch SDPA instead of FlashInfer.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repo = Path(args.lingbot_repo)
    if not (repo / "lingbot_map").is_dir():
        print(
            f"[retired] LingbotMap v1 source tree not found under {repo}.\n"
            "The v1 tree is retired; use the LingBot-Map 2.0 flow instead:\n"
            "  1) python infer.py --checkpoint ... --config ... --images ... --output outputs/test\n"
            "  2) python scripts/dataset/teacher/probe_v2_repo.py --npz outputs/test\n"
            "  3) python scripts/dataset/convert/convert_v2_npz.py --npz outputs/test --images ... \\\n"
            "         --known-distance 10.0 --out data/processed/xxx_001.npz",
            file=sys.stderr,
        )
        return 2

    sys.path.insert(0, str(args.lingbot_repo))
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

    frames = _extract_frames(args.video, args.image_folder, args.fps)[: args.max_frames]
    if len(frames) < 8:
        raise RuntimeError(f"Need at least 8 frames, got {len(frames)}.")
    print(f"[extract] Loaded {len(frames)} frames.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    # Resize frames to multiples of 14 preserving aspect ratio (width = args.image_size)
    h0, w0 = frames[0].shape[:2]
    new_w = args.image_size
    new_h = round(h0 * (new_w / float(w0)) / 14) * 14
    resized = [cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA) for f in frames]
    images = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).float() / 255.0

    model = GCTStream(
        img_size=args.image_size,
        patch_size=14,
        enable_3d_rope=True,
        max_frame_num=1024,
        kv_cache_sliding_window=64,
        kv_cache_scale_frames=8,
        use_sdpa=args.use_sdpa,
        camera_num_iterations=4,
    )
    ckpt = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    model = model.to(device).eval()
    if dtype != torch.float32:
        model.aggregator = model.aggregator.to(dtype=dtype)

    # Hook aggregator to capture the 6 special context tokens from the last layer
    captured_special: List[torch.Tensor] = []

    def _agg_hook(_module, _inp, out):
        agg_list, _ = out
        captured_special.append(agg_list[-1][:, :, :6].detach().cpu().to(torch.float16))

    handle = model.aggregator.register_forward_hook(_agg_hook)
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            preds = model.inference_streaming(
                images,
                num_scale_frames=8,
                keyframe_interval=1,
                output_device=torch.device("cpu"),
            )
    finally:
        handle.remove()

    pose_enc = preds["pose_enc"][0]  # [S, 9]
    depth = preds["depth"][0, ..., 0].float().numpy()  # [S, H, W]
    depth_conf = preds["depth_conf"][0].float().numpy()  # [S, H, W]
    teacher_special = torch.cat(captured_special, dim=1)[0].numpy()  # [S, 6, 2048]

    # pose_enc in LingBot-Map v1 directly encodes C2W poses (paper Sec. 3.3)
    c2w_3x4, intr_3x3 = pose_encoding_to_extri_intri(pose_enc.unsqueeze(0), (new_h, new_w))
    c2w_3x4 = c2w_3x4[0].float().numpy()  # [S, 3, 4]
    intr_3x3 = intr_3x3[0].float().numpy()  # [S, 3, 3]

    S = len(frames)
    poses_c2w = np.broadcast_to(np.eye(4, dtype=np.float32), (S, 4, 4)).copy()
    poses_c2w[:, :3, :4] = c2w_3x4
    intrinsics_4 = np.stack(
        [intr_3x3[:, 0, 0], intr_3x3[:, 1, 1], intr_3x3[:, 0, 2], intr_3x3[:, 1, 2]], axis=-1
    ).astype(np.float32)

    # Pure-vision metric scale calibration from anchor frames (lower 45% image region)
    anchor_ground_pts = []
    v_start = int(0.55 * new_h)
    u_grid, v_grid = np.meshgrid(np.arange(new_w), np.arange(v_start, new_h))
    for i in range(min(8, S)):
        d_sub = depth[i, v_start:, :]
        c_sub = depth_conf[i, v_start:, :]
        mask = (c_sub > 1.5) & (d_sub > 0.05) & np.isfinite(d_sub)
        if mask.sum() < 50:
            continue
        fx, fy, cx, cy = intrinsics_4[i]
        z = d_sub[mask]
        x = (u_grid[mask] - cx) * z / fx
        y = (v_grid[mask] - cy) * z / fy
        pts_cam = np.stack([x, y, z], axis=-1)
        R, t = poses_c2w[i, :3, :3], poses_c2w[i, :3, 3]
        anchor_ground_pts.append(pts_cam @ R.T + t)

    if args.known_distance is not None:
        cal = estimate_scale_from_route(poses_c2w, known_distance=args.known_distance)
    else:
        cal = None

    scale = cal.scale if (cal is not None and cal.valid) else 1.0
    scale_valid = bool(cal is not None and cal.valid)
    print(
        f"[scale] valid={scale_valid}, scale={scale:.4f}, "
        f"inlier_ratio={(cal.inlier_ratio if cal else 0.0):.2f}"
    )

    poses_c2w[:, :3, 3] *= scale
    depth_metric = (depth * scale).astype(np.float16)

    # Downsample depth/conf to 1/4 for compact disk storage
    d_w, d_h = new_w // 4, new_h // 4
    depth_small = np.stack(
        [cv2.resize(d.astype(np.float32), (d_w, d_h), interpolation=cv2.INTER_NEAREST) for d in depth_metric]
    ).astype(np.float16)
    conf_small = np.stack(
        [cv2.resize(c.astype(np.float32), (d_w, d_h), interpolation=cv2.INTER_NEAREST) for c in depth_conf]
    ).astype(np.float16)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        images=np.stack(resized).astype(np.uint8),
        intrinsics=intrinsics_4,
        pose_c2w_metric=poses_c2w,
        depth_metric=depth_small,
        depth_conf=conf_small,
        teacher_special=teacher_special,
        scale_valid=np.array(scale_valid, dtype=np.bool_),
    )
    print(f"[done] Saved metric pseudo-GT shard -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
