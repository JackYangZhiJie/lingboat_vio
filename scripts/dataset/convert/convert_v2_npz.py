#!/usr/bin/env python3
"""Convert LingBot-Map 2.0 inference output into LingBot-Mono-VO training shards.

The v1 source tree (``lingbot_map`` package) is retired, so the teacher side now
goes through the 2.0 CLI (``infer.py`` -> ``*.npz`` + ``manifest.json``). This script
turns those npz files into the shard format consumed by
``FoldbackSequenceDataset`` (see docs/02 §4).

Teacher special tokens (``[S, 6, 2048]``) are NOT produced here — 2.0 does not expose
them. The shard is written without that field, and ``CompositeVOLoss`` skips the
token-distillation term automatically. Set ``lambda_token_distill: 0`` in
``configs/train_distill.yaml`` to make that explicit.

Canvas alignment: LingBot-Map 2.0 predicts depth/intrinsics on its own processed
canvas (default 512x288, cover-resize + center crop). Frames passed via ``--images``
are cropped with the same rule so that depth, intrinsics and RGB stay consistent.

Metric scale: 2.0 poses and depths share a single arbitrary scale. Because the
camera may be held at any height or angle (tilted, handheld, slopes, stairs),
ground-plane height assumptions are NOT used. Instead:
  1. ``--known-distance`` / ``--known-displacement`` (recommended): exact metric
     scale from a measured path length or straight-line distance.
  2. ``--metric-depth-model`` (optional, e.g. ``yolo26n-depth.pt``): estimates a
     single global scalar ``s = median(D_metric / D_teacher)`` over sampled
     frames while preserving LingBot-Map 2.0's multi-view consistent depth maps.
  3. Neither given -> ``scale_valid=False`` (trains relative geometry cleanly).

Usage:
  # inspect first
  python scripts/dataset/teacher/probe_v2_repo.py --npz outputs/test

  python scripts/dataset/convert/convert_v2_npz.py \
      --npz outputs/test --images data/frames \
      --out data/processed/corridor_001.npz --known-distance 10.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from lingbot_mono_vo.geometry.metric_scale import (  # noqa: E402
    estimate_scale_from_depth_maps,
    estimate_scale_from_route,
)

# Common key aliases across LingBot-Map revisions / export scripts.
ALIASES: Dict[str, Sequence[str]] = {
    "images": ("images", "image", "rgb", "rgbs"),
    "depth": ("depth_metric", "depth", "depths", "depth_pred", "metric_depth"),
    "conf": ("depth_conf", "depth_confidence", "conf", "confidence", "depth_sigma"),
    "pose_c2w": ("pose_c2w_metric", "pose_c2w", "poses_c2w", "c2w", "cam_c2w"),
    "pose_any": ("pose", "poses", "pose_enc", "extrinsic", "extrinsics", "extri"),
    "intrinsics": ("intrinsics", "intri", "intrinsic", "K", "camera_intrinsics"),
    "teacher": ("teacher_special",),
}


def pick(data: Dict[str, np.ndarray], names: Sequence[str]) -> Tuple[Optional[str], Optional[np.ndarray]]:
    for n in names:
        if n in data:
            return n, data[n]
    return None, None


def _as_pose_4x4(pose: np.ndarray) -> np.ndarray:
    """[S,3,4] / [3,4] / [S,4,4] -> [S,4,4] float32."""
    if pose.ndim == 2:
        pose = pose[None]
    if pose.shape[-2:] == (3, 4):
        bottom = np.broadcast_to(np.array([0, 0, 0, 1], dtype=pose.dtype), (pose.shape[0], 1, 4))
        pose = np.concatenate([pose, bottom], axis=1)
    if pose.shape[-2:] != (4, 4):
        raise ValueError(f"unsupported pose shape {pose.shape}")
    return pose.astype(np.float32)


def _as_intrinsics_4(intr: np.ndarray, s: int) -> np.ndarray:
    """-> [S,4] (fx, fy, cx, cy) float32."""
    if intr.ndim == 1:
        intr = np.broadcast_to(intr, (s, intr.shape[0]))
    if intr.shape[-1] == 4:
        return intr.astype(np.float32)
    if intr.shape[-2:] == (3, 3):
        k = intr
        return np.stack([k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2]], axis=-1).astype(np.float32)
    raise ValueError(f"unsupported intrinsics shape {intr.shape}")


def _as_depth(depth: np.ndarray) -> np.ndarray:
    """[S,H,W] / [H,W] / [S,H,W,1] -> [S,H,W] float32."""
    while depth.ndim > 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim == 2:
        depth = depth[None]
    if depth.ndim != 3:
        raise ValueError(f"unsupported depth shape {depth.shape}")
    return depth.astype(np.float32)


def _resize_to(depth: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    h, w = depth.shape[-2:]
    if (h, w) == hw:
        return depth
    return np.stack([cv2.resize(d, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) for d in depth])


def _metric_depth_model_scale(
    images: np.ndarray,
    teacher_depth: np.ndarray,
    teacher_conf: np.ndarray,
    model_path: str,
    num_samples: int = 16,
) -> Tuple[float, bool, str]:
    """Estimate a single global scale ``s = median(D_model / D_teacher)`` using an optional metric depth model.

    Supports Ultralytics YOLO depth models (e.g. ``yolo26n-depth.pt``) via lazy import.
    LingBot-Map 2.0's multi-view consistent depth maps are preserved and rescaled by ``s``.
    """
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            f"--metric-depth-model {model_path!r} requires `ultralytics` (pip install ultralytics): {exc}"
        ) from None

    s, h, w = teacher_depth.shape
    k = min(s, max(1, int(num_samples)))
    idxs = np.unique(np.round(np.linspace(0, s - 1, k)).astype(int))
    model = YOLO(model_path)

    ref_depths = []
    for idx in idxs:
        res = model.predict(images[idx], verbose=False)[0]
        depth_obj = getattr(res, "depth", None)
        if depth_obj is None:
            raise SystemExit(f"Model {model_path!r} did not return a `.depth` prediction.")
        d_raw = depth_obj.data if hasattr(depth_obj, "data") else depth_obj
        if hasattr(d_raw, "detach"):
            d_raw = d_raw.detach().cpu().numpy()
        d_arr = np.asarray(d_raw, dtype=np.float32).squeeze()
        if d_arr.shape != (h, w):
            d_arr = cv2.resize(d_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        ref_depths.append(d_arr)

    ref_stack = np.stack(ref_depths, axis=0)
    cal = estimate_scale_from_depth_maps(
        teacher_depth[idxs],
        ref_stack,
        teacher_conf=teacher_conf[idxs],
    )
    return cal.scale, cal.valid, f"yolo_depth({Path(model_path).name}, {cal.method})"


def _cover_resize_crop(img: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """Reproduce LingBot-Map 2.0 preprocessing: cover-resize (AREA) + center crop.

    2.0 resizes each frame so it *covers* the configured canvas (default 512x288,
    both dims multiples of 16) and then center-crops. Its predicted depth and
    intrinsics live on that cropped canvas, so training images must be cropped the
    same way — otherwise depth/pose supervision is silently misaligned.
    """
    h_t, w_t = hw
    h, w = img.shape[:2]
    scale = max(w_t / float(w), h_t / float(h))
    nw, nh = max(w_t, int(round(w * scale))), max(h_t, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0 = (nw - w_t) // 2
    y0 = (nh - h_t) // 2
    return resized[y0 : y0 + h_t, x0 : x0 + w_t]


def _stack_per_frame(items: List[np.ndarray], per_frame_ndim: int) -> np.ndarray:
    """Concatenate per-file arrays along the sequence axis, adding one if needed."""
    out = []
    for a in items:
        if a.ndim == per_frame_ndim:
            a = a[None]
        out.append(a)
    return np.concatenate(out, axis=0)


def _read_teacher_manifest(npz_dir: Path) -> Dict[str, object]:
    """Keep the small, relevant subset of ``infer.py``'s manifest for provenance.

    The GT trajectory depends on the teacher keyframe policy (Uniform320 vs a
    fixed interval). Storing it in the shard prevents silent A/B mix-ups where
    the same video produces two different “ground truth” lines.
    """
    path = npz_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    keep: Dict[str, object] = {}
    for key in (
        "keyframe_policy",
        "keyframe_interval",
        "input_count",
        "checkpoint_sha256",
        "temporal_capacity",
    ):
        if key in data:
            keep[key] = data[key]
    ids = data.get("persistent_raw_ids")
    if isinstance(ids, list):
        keep["persistent_count"] = len(ids)
    return keep


def _route_scale(
    poses: np.ndarray,
    known_distance: Optional[float] = None,
    known_displacement: Optional[float] = None,
) -> Tuple[float, bool, str]:
    """Calibrate metric scale from a known walked route length or start-to-end displacement."""
    try:
        res = estimate_scale_from_route(
            poses, known_distance=known_distance, known_displacement=known_displacement
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    return res.scale, res.valid, res.method


def convert(
    npz_paths: List[Path],
    images_dir: Optional[Path],
    out_path: Path,
    pose_convention: str = "auto",
    known_distance: Optional[float] = None,
    known_displacement: Optional[float] = None,
    metric_depth_model: Optional[str] = None,
    metric_depth_samples: int = 16,
) -> int:
    raw: Dict[str, List[np.ndarray]] = {}
    used_keys: Dict[str, str] = {}

    for p in npz_paths:
        with np.load(p, allow_pickle=False) as d:
            data = {k: np.array(d[k]) for k in d.files}
        for field, names in ALIASES.items():
            name, arr = pick(data, names)
            if name is None:
                continue
            if field == "pose_any" and "pose_c2w" in raw:
                continue
            used_keys.setdefault(field, f"{p.name}:{name}")
            raw.setdefault(field, []).append(arr)

    if "pose_c2w" not in raw and "pose_any" in raw:
        raw["pose_c2w"] = raw.pop("pose_any")
        used_keys["pose_c2w"] = used_keys.pop("pose_any")
    if "pose_c2w" not in raw:
        raise SystemExit("No pose key found. Run scripts/dataset/teacher/probe_v2_repo.py --npz and check the keys.")

    poses = _as_pose_4x4(_stack_per_frame(raw["pose_c2w"], 2))
    s = poses.shape[0]
    print(f"[read] {len(npz_paths)} npz file(s), S={s}")
    print(f"[keys] {used_keys}")

    if pose_convention == "w2c":
        poses = np.linalg.inv(poses)
        print("[pose] converted w2c -> c2w")
    elif pose_convention == "auto":
        print("[pose] assumed c2w (use --pose-convention w2c if the trajectory looks inverted)")

    # --- depth / conf: defines the teacher's processed canvas (default 512x288) ---
    if "depth" not in raw:
        raise SystemExit("No depth key found; depth supervision requires teacher depth maps.")
    depth = _as_depth(_stack_per_frame(raw["depth"], 2))
    th, tw = int(depth.shape[-2]), int(depth.shape[-1])
    print(f"[depth] {depth.shape} (teacher canvas {tw}x{th})")

    # --- images: align to the teacher canvas ---
    if "images" in raw:
        imgs = _stack_per_frame(raw["images"], 3)
        if imgs.ndim == 4 and imgs.shape[1] == 3 and imgs.shape[-1] != 3:  # [S,3,H,W]
            imgs = np.transpose(imgs, (0, 2, 3, 1))
        images = (imgs * 255).clip(0, 255).astype(np.uint8) if imgs.dtype.kind == "f" else imgs.astype(np.uint8)
    elif images_dir is not None:
        files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if len(files) < s:
            raise SystemExit(f"--images has {len(files)} frames but the npz holds S={s}")
        images = np.stack(
            [
                _cover_resize_crop(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), (th, tw))
                for f in files[:s]
            ]
        )
        print("[images] cover-resize + center-crop applied to match teacher canvas")
    else:
        raise SystemExit("No images in npz and no --images given (the shard schema needs RGB frames).")

    if (int(images.shape[1]), int(images.shape[2])) != (th, tw):
        print(f"[warn] npz images {images.shape[1:3]} != teacher canvas {(th, tw)}; resizing images to the canvas")
        images = np.stack([cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA) for im in images])

    h, w = th, tw
    print(f"[images] {images.shape}")

    # --- confidence ---
    if "conf" in raw:
        conf = _as_depth(_stack_per_frame(raw["conf"], 2))
        if conf.shape[-2:] != (h, w):
            conf = _resize_to(conf, (h, w))
    else:
        print("[warn] no confidence map; using a constant 2.0 (uniform weighting)")
        conf = np.full_like(depth, 2.0)

    # --- intrinsics ---
    if "intrinsics" in raw:
        items = [a[None] if (a.ndim == 1 or (a.ndim == 2 and a.shape == (3, 3))) else a for a in raw["intrinsics"]]
        intr = _as_intrinsics_4(np.concatenate(items, axis=0), s)
        if intr.shape[0] == 1:
            intr = np.broadcast_to(intr, (s, 4)).copy()
        elif intr.shape[0] != s:
            raise SystemExit(f"intrinsics count {intr.shape[0]} != frames {s}")
    else:
        print("[warn] no intrinsics; assuming fx=fy=0.8*W with the principal point at the image centre")
        intr = np.tile(np.array([0.8 * w, 0.8 * w, w / 2, h / 2], np.float32), (s, 1))

    # --- metric scale (viewpoint-agnostic, no ground-plane assumption) ---
    # Priority: explicit known route distance/displacement > optional metric depth model
    if known_distance is not None or known_displacement is not None:
        scale, valid, method = _route_scale(poses, known_distance=known_distance, known_displacement=known_displacement)
        print(f"[scale] method={method} valid={valid} scale={scale:.4f}")
    elif metric_depth_model:
        scale, valid, method = _metric_depth_model_scale(
            images, depth, conf, metric_depth_model, num_samples=metric_depth_samples
        )
        print(f"[scale] method={method} valid={valid} scale={scale:.4f}")
    else:
        scale, valid = 1.0, False
        print("[scale] method=none valid=False scale=1.0000")

    poses[:, :3, 3] *= scale
    depth = depth * scale

    d_h, d_w = h // 4, w // 4
    depth_small = np.stack([cv2.resize(d, (d_w, d_h), interpolation=cv2.INTER_NEAREST) for d in depth]).astype(np.float16)
    conf_small = np.stack([cv2.resize(c, (d_w, d_h), interpolation=cv2.INTER_NEAREST) for c in conf]).astype(np.float16)

    teacher_meta = _read_teacher_manifest(npz_paths[0].parent)
    if teacher_meta:
        print(f"[gt] teacher manifest: {teacher_meta}")
    else:
        print("[gt] teacher manifest.json not found; shard has no keyframe-policy provenance")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        images=images,
        intrinsics=intr.astype(np.float32),
        pose_c2w_metric=poses.astype(np.float32),
        depth_metric=depth_small,
        depth_conf=conf_small,
        scale_valid=np.array(valid),
        teacher_meta_json=np.array(json.dumps(teacher_meta, sort_keys=True)),
    )
    if "teacher" in raw:
        payload["teacher_special"] = np.concatenate(raw["teacher"], axis=0).astype(np.float16)
        print("[token] teacher_special found -> token distillation enabled")

    np.savez_compressed(out_path, **payload)
    print(f"[done] {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    if not valid:
        print("[note] scale_valid=False -> this shard only trains relative (scale-normalised) geometry.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LingBot-Map 2.0 npz -> LingBot-Mono-VO shard.")
    parser.add_argument("--npz", type=Path, nargs="+", required=True, help="npz file(s) or a directory.")
    parser.add_argument("--images", type=Path, default=None, help="Frame folder (jpg/png), sorted by name.")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz shard path.")
    parser.add_argument(
        "--known-distance",
        type=float,
        default=None,
        help="Known true total path length walked in this clip (metres).",
    )
    parser.add_argument(
        "--known-displacement",
        type=float,
        default=None,
        help="Known true straight-line distance between first and last frame (metres).",
    )
    parser.add_argument(
        "--metric-depth-model",
        type=str,
        default=None,
        help="Optional Ultralytics metric depth weights (e.g. yolo26n-depth.pt) to estimate global scale s without ground assumptions.",
    )
    parser.add_argument(
        "--metric-depth-samples",
        type=int,
        default=16,
        help="Number of frames sampled across the clip when using --metric-depth-model (default: 16).",
    )
    parser.add_argument(
        "--pose-convention",
        choices=["c2w", "w2c", "auto"],
        default="auto",
        help="Pose direction stored in the npz (default: assume c2w).",
    )
    args = parser.parse_args()

    if len(args.npz) == 1 and args.npz[0].is_dir():
        paths = sorted(args.npz[0].rglob("*.npz"))
    else:
        paths = list(args.npz)
    if not paths:
        raise SystemExit(f"no .npz found under {args.npz[0]}")
    return convert(
        paths,
        args.images,
        args.out,
        pose_convention=args.pose_convention,
        known_distance=args.known_distance,
        known_displacement=args.known_displacement,
        metric_depth_model=args.metric_depth_model,
        metric_depth_samples=args.metric_depth_samples,
    )


if __name__ == "__main__":
    raise SystemExit(main())
