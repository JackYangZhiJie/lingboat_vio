"""Viewpoint-agnostic pure-vision metric scale estimation (no ground-plane assumption).

Supports arbitrary camera tilt, handheld vertical motion, slopes, stairs, and
non-forward views:
  1. ``estimate_scale_from_route``: exact isotropic scale from a known walked
     path length (``known_distance``) or start-to-end straight-line distance
     (``known_displacement``).
  2. ``estimate_scale_from_depth_maps``: global median ratio between a reference
     metric depth map (e.g. from an optional monocular metric depth model such as
     YOLO26-Depth or a metric RGB-D sensor) and LingBot-Map's multi-view consistent
     unscaled depth map. Only estimates a single global scalar ``s`` so LingBot-Map's
     multi-view consistent geometry and depth maps are preserved without flicker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MetricScaleResult:
    scale: float
    valid: bool
    method: str
    valid_ratio: float = 0.0
    rel_mad: float = 0.0


def estimate_scale_from_route(
    poses_c2w: np.ndarray,
    *,
    known_distance: Optional[float] = None,
    known_displacement: Optional[float] = None,
) -> MetricScaleResult:
    """Recover isotropic metric scale from known walked path length or displacement."""
    centers = np.asarray(poses_c2w, dtype=np.float64)[:, :3, 3]
    if len(centers) < 2:
        return MetricScaleResult(1.0, False, "route_too_short")

    if known_distance is not None:
        if known_distance <= 0:
            raise ValueError(f"known_distance must be > 0, got {known_distance}")
        pred_len = float(np.sum(np.linalg.norm(np.diff(centers, axis=0), axis=-1)))
        if pred_len < 1e-4:
            return MetricScaleResult(1.0, False, f"known_distance(pred_len={pred_len:.6f} too small)")
        return MetricScaleResult(
            scale=float(known_distance / pred_len),
            valid=True,
            method=f"known_distance({pred_len:.3f}->{known_distance:.3f}m)",
            valid_ratio=1.0,
        )

    if known_displacement is not None:
        if known_displacement <= 0:
            raise ValueError(f"known_displacement must be > 0, got {known_displacement}")
        pred_disp = float(np.linalg.norm(centers[-1] - centers[0]))
        if pred_disp < 1e-4:
            return MetricScaleResult(
                1.0, False, f"known_displacement(pred_disp={pred_disp:.6f} too small)"
            )
        return MetricScaleResult(
            scale=float(known_displacement / pred_disp),
            valid=True,
            method=f"known_displacement({pred_disp:.3f}->{known_displacement:.3f}m)",
            valid_ratio=1.0,
        )

    return MetricScaleResult(1.0, False, "none")


def estimate_scale_from_depth_maps(
    teacher_depth: np.ndarray,
    metric_depth_ref: np.ndarray,
    teacher_conf: Optional[np.ndarray] = None,
    *,
    conf_thresh: float = 1.5,
    min_ref_depth_m: float = 0.2,
    max_ref_depth_m: float = 50.0,
    min_valid_pixels: int = 200,
    max_rel_mad: float = 0.35,
) -> MetricScaleResult:
    """Estimate a single global scale ``s = median(D_ref / D_teacher)`` over all views.

    Works at any camera pitch/roll/height without requiring a visible flat floor.
    """
    td = np.asarray(teacher_depth, dtype=np.float64)
    md = np.asarray(metric_depth_ref, dtype=np.float64)
    if td.shape != md.shape:
        raise ValueError(f"depth shape mismatch: teacher={td.shape} vs ref={md.shape}")

    valid = (
        np.isfinite(td)
        & np.isfinite(md)
        & (td > 1e-3)
        & (md >= min_ref_depth_m)
        & (md <= max_ref_depth_m)
    )
    if teacher_conf is not None:
        conf = np.asarray(teacher_conf, dtype=np.float64)
        valid = valid & np.isfinite(conf) & (conf >= conf_thresh)

    total = max(1, td.size)
    n_valid = int(valid.sum())
    valid_ratio = n_valid / float(total)
    if n_valid < min_valid_pixels:
        return MetricScaleResult(1.0, False, "metric_depth(too_few_pixels)", valid_ratio=valid_ratio)

    ratios = md[valid] / td[valid]
    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 1e-4:
        return MetricScaleResult(1.0, False, "metric_depth(invalid_scale)", valid_ratio=valid_ratio)

    mad = float(np.median(np.abs(ratios - scale)))
    rel_mad = mad / max(scale, 1e-8)
    ok = rel_mad <= max_rel_mad
    return MetricScaleResult(
        scale=scale if ok else 1.0,
        valid=ok,
        method=f"metric_depth(n={n_valid}, rel_mad={rel_mad:.3f})",
        valid_ratio=valid_ratio,
        rel_mad=rel_mad,
    )
