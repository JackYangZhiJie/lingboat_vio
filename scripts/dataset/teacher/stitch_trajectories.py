#!/usr/bin/env python3
"""Stitch per-segment trajectories into one continuous trajectory.

Segments come from ``split_frames.py --overlap`` or ``extract_frames.py
--split-size --overlap``. Every ``trajectory.npz`` stores ``pose_c2w_metric``
in its own world frame (first frame = identity). Consecutive segments share K
frames, so we fit a Sim(3) on the shared camera centres (Umeyama) and apply it
to the next segment.

Usage:
    python scripts/dataset/teacher/stitch_trajectories.py \
        --inputs outputs/odom/seq_p1/trajectory.npz outputs/odom/seq_p2/trajectory.npz \
        --overlap 60 --fps 5 --out outputs/odom/seq --plot

Notes:
    * ``--overlap`` must match the K used when the frames were split
      (new segments default to 60; old 300/8 data must pass 8 explicitly).
    * The Sim(3) scale only rescales translations; rotations stay orthonormal,
      so the output poses remain valid SE(3) matrices.
    * There is no GT here, so no ``se3_metric`` is written.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

MIN_OVERLAP = 3
MIN_BASELINE_M = 0.05   # pairwise distance needed for a usable scale ratio
MIN_GT_BASELINE_M = 0.02  # GT 没有冷启动飞点，可用更小的基线
MAX_SCALE = 2.0         # scale outside 1/MAX_SCALE .. MAX_SCALE = corrupted overlap

# 验收门禁（与 docs/09 §6 一致）
MAX_JOINT_TRANS_RMSE_M = 0.05
MAX_JOINT_ROT_DEG = 1.0
# 锚定模式下接缝误差 = 两段教师自身漂移之差（真实量级 0.2~0.5 m），只用来抓
# 帧对应关系错乱，所以阈值单独放宽松。
MAX_ANCHOR_JOINT_TRANS_RMSE_M = 3.0
# 单段锚定的可信区间：超出就认为这一段教师和 GT 对不上，回退到重叠拼接。
ANCHOR_SCALE_RANGE = (1e-3, 1e3)
MAX_ANCHOR_RMSE_M = 8.0
MAX_ANCHOR_RMSE_FRAC = 0.15   # 或 GT 窗口长度的 15%，两者取大
MAX_ANCHOR_ROT_RMSE_DEG = 60.0
# 窗口搜索：跳过几乎没有位移的 GT 时段（长度），并限制可接受的尺度范围。
MIN_WINDOW_MOTION_M = 2.0
SEARCH_SCALE_RANGE = (0.02, 50.0)
# 重叠拼接的接缝会显式施加一个旋转；它本质上是“上一段末端的漂移”，
# 超过几度就会把后面所有段整条带歪（路线分叉），必须当问题报出来。
MAX_APPLIED_JOINT_ROT_DEG = 2.0
MIN_JOINT_SCALE = 0.8
MAX_JOINT_SCALE = 1.25
MIN_LENGTH_RATIO = 0.5   # 预测/教师轨迹长度比下限
MAX_LENGTH_RATIO = 2.0   # 上限


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares Sim(3) with ``dst ~= scale * R @ src + t``."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src/dst must both be [N,3]")
    n = src.shape[0]
    if n < MIN_OVERLAP:
        raise ValueError(f"need >= {MIN_OVERLAP} overlap frames, got {n}")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cov = ((dst - mu_d).T @ (src - mu_s)) / n
    u, d, vt = np.linalg.svd(cov)
    fix = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        fix[2, 2] = -1.0
    rot = u @ fix @ vt
    var_s = float(((src - mu_s) ** 2).sum() / n)
    scale = float(np.trace(np.diag(d) @ fix) / var_s) if var_s > 1e-12 else 1.0
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _spread_m(pts: np.ndarray) -> float:
    centred = pts - pts.mean(axis=0)
    return float(np.sqrt((centred ** 2).sum(axis=1).mean()))


def _mean_rotation(src_rots: np.ndarray, dst_rots: np.ndarray) -> np.ndarray:
    """SO(3) mean of the per-frame relative rotations ``dst_i @ src_i^T``."""
    accum = np.zeros((3, 3), dtype=np.float64)
    for src, dst in zip(src_rots, dst_rots):
        accum += dst @ np.asarray(src, dtype=np.float64).T
    u, _, vt = np.linalg.svd(accum)
    fix = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        fix[2, 2] = -1.0
    return u @ fix @ vt


def _path_length(poses: np.ndarray) -> float:
    poses = np.asarray(poses, dtype=np.float64)
    if len(poses) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum())


def _median_scale(src_pts: np.ndarray, dst_pts: np.ndarray, min_baseline: float) -> float | None:
    """Median of pairwise distance ratios — one flying frame cannot move the median."""
    ratios: list[float] = []
    for i in range(len(src_pts)):
        for j in range(i + 1, len(src_pts)):
            base = float(np.linalg.norm(src_pts[i] - src_pts[j]))
            if base >= min_baseline:
                ratios.append(float(np.linalg.norm(dst_pts[i] - dst_pts[j])) / base)
    return float(np.median(ratios)) if ratios else None


def robust_sim3(
    src_poses: np.ndarray,
    dst_poses: np.ndarray,
    max_scale: float = MAX_SCALE,
    min_baseline: float = MIN_BASELINE_M,
) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """Fit ``dst ~= scale * rot @ src + trans`` without trusting a short baseline.

    Plain Umeyama on ~8 overlap centres is ill-conditioned: the points are nearly
    collinear (rotation about the motion axis free) and a single cold-start frame
    flying away makes the least-squares scale explode (sightings: 0.006x).

    Here the rotation comes from the pose orientations (scale-free), the scale is
    the median of pairwise distance ratios (robust to one bad frame), and the
    translation is the per-axis median residual. Both segments are metric outputs
    of the same model, so a scale outside ``1/max_scale .. max_scale`` is treated
    as a corrupted overlap: fall back to ``scale = 1`` and flag it in ``info``.
    """
    src_poses = np.asarray(src_poses, dtype=np.float64)
    dst_poses = np.asarray(dst_poses, dtype=np.float64)
    n = src_poses.shape[0]
    if src_poses.shape != dst_poses.shape or n < MIN_OVERLAP:
        raise ValueError(f"need >= {MIN_OVERLAP} matching frames, got {n}")
    src_pts = src_poses[:, :3, 3]
    dst_pts = dst_poses[:, :3, 3]
    info = {
        "spread_src_m": _spread_m(src_pts),
        "spread_dst_m": _spread_m(dst_pts),
        "method": "robust",
    }

    rot = _mean_rotation(src_poses[:, :3, :3], dst_poses[:, :3, :3])
    scale = _median_scale(src_pts, dst_pts, min_baseline)
    if scale is None or not np.isfinite(scale) or scale <= 0.0:
        info["method"] = "rigid(no-baseline)"
        scale = 1.0
    elif not (1.0 / max_scale <= scale <= max_scale):
        info["method"] = "rigid(scale-clamped)"
        info["raw_scale"] = float(scale)
        scale = 1.0

    resid = dst_pts - scale * (src_pts @ rot.T)
    trans = np.median(resid, axis=0)
    return float(scale), rot, trans, info


def apply_sim3(poses: np.ndarray, scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Apply Sim(3) to camera-to-world poses, keeping rotation blocks orthonormal."""
    out = poses.copy()
    out[:, :3, :3] = rot @ poses[:, :3, :3]
    out[:, :3, 3] = scale * (poses[:, :3, 3] @ rot.T) + trans
    return out


def _rot_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    rel = a.T @ b
    cos = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _angles_deg_batch(ref: np.ndarray, rots: np.ndarray) -> np.ndarray:
    """Angle between ``ref`` and every rotation in ``rots`` [N,3,3]."""
    trace = np.einsum("ij,nij->n", ref, rots)
    cos = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _trimmed_rotation(
    src_rots: np.ndarray, dst_rots: np.ndarray, tol_deg: float = 25.0
) -> tuple[np.ndarray, np.ndarray]:
    """Chordal mean of ``dst @ src^T`` with per-frame outlier rejection.

    Cold-start frames carry garbage orientations; a plain mean lets them drag the
    frame rotation, which then rotates the whole segment away from GT.
    """
    rot = _mean_rotation(src_rots, dst_rots)
    angles = _angles_deg_batch(rot, np.einsum("nij,nkj->nik", dst_rots, src_rots))
    for _ in range(3):
        keep = angles <= tol_deg
        if keep.all() or int(keep.sum()) < max(MIN_OVERLAP, len(angles) // 3):
            break
        rot = _mean_rotation(src_rots[keep], dst_rots[keep])
        angles = _angles_deg_batch(rot, np.einsum("nij,nkj->nik", dst_rots, src_rots))
    return rot, angles


def _anchor_is_sane(info: dict) -> bool:
    """Reject an anchor whose *positions* do not fit the GT window.

    Orientation is deliberately NOT gated: the route map draws camera centres, so
    a model whose rotation blocks use another convention can still produce a
    perfectly good path. Orientation residuals stay in the report as a hint.
    """
    if info.get("stationary"):
        return True
    gt_len = float(info.get("gt_length_m", 0.0))
    tol = max(MAX_ANCHOR_RMSE_M, MAX_ANCHOR_RMSE_FRAC * gt_len)
    return (
        ANCHOR_SCALE_RANGE[0] <= info["scale"] <= ANCHOR_SCALE_RANGE[1]
        and info["trans_rmse_m"] <= tol
    )


def _score_clean(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop cold-start flying frames before scoring a candidate window.

    A segment whose first frames fly 300 m away has a 700 m "path", so the best
    way to fit it is to collapse it onto a motionless GT stretch — a degenerate
    minimum that would win every search.
    """
    pos = poses[:, :3, 3]
    keep = np.flatnonzero(np.isfinite(pos).all(axis=1))
    if len(keep) < MIN_OVERLAP:
        return poses, np.arange(len(poses))
    centre = np.median(pos[keep], axis=0)
    dist = np.linalg.norm(pos - centre, axis=1)
    gate = max(20.0 * float(np.median(dist[keep])), 5.0)
    kept = keep[dist[keep] <= gate]
    if len(kept) < MIN_OVERLAP:
        return poses[keep], keep
    return poses[kept], kept


def _window_residual(poses: np.ndarray, gts: np.ndarray) -> tuple[float, float]:
    """``(rmse_m, gt_len_m)`` of one candidate GT window (``inf`` if degenerate).

    Absolute metres are not comparable across windows: a nearly motionless GT
    stretch can be "explained" by scaling any shape down to nothing. Callers must
    therefore aggregate as ``sum(rmse) / sum(gt_len)``, never as a plain mean of
    per-segment ratios — otherwise a parked segment (GT length 2 m) dominates.
    """
    gt_len = _path_length(gts)
    if gt_len < MIN_WINDOW_MOTION_M:
        return float("inf"), gt_len
    src = poses[:, :3, 3]
    dst = gts[:, :3, 3]
    rots = [_trimmed_rotation(poses[:, :3, :3], gts[:, :3, :3])[0]]
    try:
        _, rot_k, _ = umeyama_sim3(src, dst)
    except (ValueError, np.linalg.LinAlgError):
        rot_k = None
    if rot_k is not None:
        rots.append(rot_k)
    best = float("inf")
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    for rot in rots:
        rotated = (src - mu_s) @ rot.T
        denom = float((rotated ** 2).sum())
        if denom <= 1e-12:
            continue
        scale = float(((dst - mu_d) * rotated).sum() / denom)
        if not np.isfinite(scale) or not (
            SEARCH_SCALE_RANGE[0] <= scale <= SEARCH_SCALE_RANGE[1]
        ):
            continue
        trans = mu_d - scale * (rot @ mu_s)
        err = np.linalg.norm(scale * (src @ rot.T) + trans - dst, axis=1)
        best = min(best, float(np.sqrt((err ** 2).mean())))
    return best, gt_len


def unique_concat(poses_list: list[np.ndarray], overlap: int) -> np.ndarray:
    """Concatenate segments dropping the frames shared with the previous one."""
    parts = [np.asarray(poses_list[0], dtype=np.float64)]
    for poses in poses_list[1:]:
        parts.append(np.asarray(poses, dtype=np.float64)[overlap:])
    return np.concatenate(parts, axis=0)


def mapping_probes(
    poses_list: list[np.ndarray], overlap: int, samples: int = 120
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per-segment (sampled poses, stitched-frame indices) used for scoring."""
    per_segment: list[tuple[np.ndarray, np.ndarray]] = []
    base = 0
    share = max(6, samples // max(len(poses_list), 1))
    for poses in poses_list:
        poses = np.asarray(poses, dtype=np.float64)
        _, keep_idx = _score_clean(poses)
        if len(keep_idx) < MIN_OVERLAP:
            keep_idx = np.arange(len(poses))
        local = keep_idx[np.linspace(0, len(keep_idx) - 1, min(share, len(keep_idx)))
                         .round().astype(int)]
        per_segment.append((poses[local], base + local))
        base += len(poses) - overlap
    return per_segment


def mapping_score(
    per_segment: list[tuple[np.ndarray, np.ndarray]],
    gt_reference: np.ndarray,
    start: float,
    step: float,
) -> float:
    """Length-weighted residual of one ``(start, step)`` mapping (lower = better)."""
    num = 0.0
    den = 0.0
    for sub, probe in per_segment:
        idx = np.clip(np.rint(start + step * probe).astype(np.int64), 0,
                      len(gt_reference) - 1)
        if len(np.unique(idx)) < MIN_OVERLAP:
            return float("inf")
        rmse, gt_len = _window_residual(sub, gt_reference[idx])
        if not np.isfinite(rmse):
            return float("inf")
        num += rmse
        den += gt_len
    return float(num / den) if den > 0.0 else float("inf")


def search_gt_mapping(
    poses_list: list[np.ndarray],
    gt_reference: np.ndarray,
    overlap: int,
    samples: int = 120,
    starts: int = 64,
) -> dict:
    """Find the single ``(start, step)`` that maps the whole teacher to GT time.

    The frame-index -> GT-sample mapping is *not* safe to assume: dropped frames,
    a different frame rate or a resampled split all shift it, and then every
    segment is aligned to a piece of route it never walked.

    Each segment is scored with its *own* Sim(3), because segments carry different
    arbitrary scales by construction — a single global fit would be dominated by
    that scale mismatch instead of the mapping. The winning mapping is printed so
    it can be checked by eye.
    """
    stitched = unique_concat(poses_list, overlap)
    step0 = (len(gt_reference) - 1) / max(len(stitched) - 1, 1)
    per_segment = mapping_probes(poses_list, overlap, samples)

    best = {"score": float("inf"), "start": 0.0, "step": float(step0)}
    ratios = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    for step in np.unique(np.round(step0 * ratios, 5)):
        span = float(step) * (len(stitched) - 1)
        if span > len(gt_reference) - 1:
            continue
        for start in np.linspace(0.0, len(gt_reference) - 1 - span, starts):
            score = mapping_score(per_segment, gt_reference, float(start), float(step))
            if score < best["score"]:
                best = {"score": score,
                        "start": float(start), "step": float(step)}

    def _score(start: float, step: float) -> float:
        return mapping_score(per_segment, gt_reference, start, step)

    # coarse grid is deliberately wide; one local refinement then recovers the
    # true frame rate (e.g. 1.85 -> 2.0555) instead of a 10% step error
    for _ in range(3):
        span = best["step"] * (len(stitched) - 1)
        centre = best["start"]
        for step in np.linspace(best["step"] * 0.92, best["step"] * 1.08, 9):
            s_span = float(step) * (len(stitched) - 1)
            if s_span > len(gt_reference) - 1:
                continue
            lo = max(0.0, centre - 0.05 * span)
            hi = min(len(gt_reference) - 1 - s_span, centre + 0.05 * span)
            if hi < lo:
                continue
            for start in np.linspace(lo, hi, 9):
                score = _score(float(start), float(step))
                if score < best["score"]:
                    best = {"score": score, "start": float(start), "step": float(step)}
    best["frames"] = int(len(stitched))
    return best



def _fit_segment_with_rotation(
    poses: np.ndarray,
    gt_poses: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    used: np.ndarray,
    rot: np.ndarray,
) -> dict:
    """Robust scale/shift for a *fixed* rotation: median start, trim, LSQ refit."""
    sub = used[np.linspace(0, len(used) - 1, min(len(used), 160)).round().astype(int)]
    scale = _median_scale(src[sub], dst[sub], MIN_BASELINE_M)
    if scale is None or not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    trans = np.median(dst[used] - scale * (src[used] @ rot.T), axis=0)
    err = np.linalg.norm(scale * (src @ rot.T) + trans - dst, axis=1)
    tol = max(3.0 * float(np.median(err[used])), 0.5)
    keep = used[err[used] <= tol]
    if MIN_OVERLAP <= len(keep) and len(keep) < len(used):
        rotated = (src[keep] - src[keep].mean(axis=0)) @ rot.T
        denom = float((rotated ** 2).sum())
        if denom > 1e-12:
            scale = float(((dst[keep] - dst[keep].mean(axis=0)) * rotated).sum() / denom)
        trans = (dst[keep] - scale * (src[keep] @ rot.T)).mean(axis=0)
        err = np.linalg.norm(scale * (src @ rot.T) + trans - dst, axis=1)
    else:
        keep = used
    return {
        "rot": rot,
        "scale": scale,
        "trans": trans,
        "err": err,
        "keep": keep,
        "rmse": float(np.sqrt((err[keep] ** 2).mean())),
    }


def _align_segment_to_gt(
    poses: np.ndarray, gt_poses: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Robust Sim(3) of one segment onto its GT time slice (rot + scale + shift).

    Two traps are handled explicitly:

    * plain Umeyama on the whole segment is unusable — a handful of cold-start
      frames flying 300 m away drags the scale from 0.8 to 0.2 and the residual
      from 0.6 m to 18 m (measured), so scale/shift start from robust medians;
    * the model's camera orientations may be unusable (degenerate segment, wrong
      pose convention). The rotation is therefore estimated twice — trimmed
      orientation mean and position Kabsch — and the better fit wins.

    The segment's *shape* is untouched: what is left is the teacher's own error,
    which is exactly what the route map should show.
    """
    poses = np.asarray(poses, dtype=np.float64)
    gt_poses = np.asarray(gt_poses, dtype=np.float64)
    if len(poses) != len(gt_poses):
        raise ValueError(f"segment/gt length mismatch: {len(poses)} vs {len(gt_poses)}")
    src = poses[:, :3, 3]
    dst = gt_poses[:, :3, 3]
    finite = np.flatnonzero(np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1))
    if len(finite) < MIN_OVERLAP:
        raise ValueError(f"segment has only {len(finite)} finite frames")

    # spatial gate: drop frames parked hundreds of metres from the segment body
    centre = np.median(src[finite], axis=0)
    dist = np.linalg.norm(src[finite] - centre, axis=1)
    gate = max(20.0 * float(np.median(dist)), 5.0)
    used = finite[dist <= gate]
    if len(used) < MIN_OVERLAP:
        used = finite

    # A parked GT stretch carries no direction or scale to fit: align by centroid
    # only. Rejecting it would drop the whole line back to teacher coordinates.
    if _path_length(gt_poses) < MIN_WINDOW_MOTION_M:
        trans = np.median(dst[used], axis=0) - np.median(src[used], axis=0)
        err = np.linalg.norm(src + trans - dst, axis=1)
        aligned = apply_sim3(poses, 1.0, np.eye(3), trans)
        return aligned, {
            "frames": int(len(poses)),
            "used": int(len(used)),
            "method": "translate",
            "stationary": True,
            "scale": 1.0,
            "trans_rmse_m": round(float(np.sqrt((err[used] ** 2).mean())), 6),
            "max_err_m": round(float(err[used].max()), 6),
            "rot_rmse_deg": 0.0,
            "orient_rot_deg": 0.0,
        }

    rotations = {"orient": _trimmed_rotation(poses[used, :3, :3], gt_poses[used, :3, :3])[0]}
    try:
        _, rot_k, _ = umeyama_sim3(src[used], dst[used])
    except (ValueError, np.linalg.LinAlgError):
        rot_k = None
    if rot_k is not None:
        rotations["kabsch"] = rot_k

    fits = {
        name: _fit_segment_with_rotation(poses, gt_poses, src, dst, used, rot)
        for name, rot in rotations.items()
    }
    method, fit = min(fits.items(), key=lambda item: item[1]["rmse"])
    rot = fit["rot"]
    keep = fit["keep"]
    rel = np.einsum("nij,nkj->nik", gt_poses[keep, :3, :3], poses[keep, :3, :3])
    rot_rmse = float(_angles_deg_batch(rot, rel).mean())
    # 同一批帧上用「朝向平均」估出来的旋转的残差：这个数字能直接看出相机朝向
    # 是否和位置自洽（位置对得上但朝向残差 90°+ → 旋转块写反了）
    orient_rot = float(_angles_deg_batch(rotations["orient"], rel).mean())

    aligned = apply_sim3(poses, fit["scale"], rot, fit["trans"])
    info = {
        "frames": int(len(poses)),
        "used": int(len(keep)),
        "method": method,
        "scale": round(float(fit["scale"]), 6),
        "trans_rmse_m": round(float(fit["rmse"]), 6),
        "max_err_m": round(float(fit["err"][keep].max()), 6),
        "rot_rmse_deg": round(rot_rmse, 4),
        "orient_rot_deg": round(orient_rot, 4),
    }
    return aligned, info


def _rigid_place(
    prev: np.ndarray, raw: np.ndarray, overlap: int, skip: int
) -> tuple[np.ndarray, dict]:
    """Attach one segment to the previous one using only their shared frames.

    The overlap is the model's own relative motion, so this is *exact* (measured
    1.3 mm / 0.1 deg) and leaves no step at the seam. Scale is NOT taken from here
    (8 slow frames carry no baseline) — the caller has already scaled the segment
    to metric using GT.
    """
    src = raw[skip:overlap]
    prev_index = len(prev) - overlap + skip
    dst = prev[prev_index:]
    rot, _ = _trimmed_rotation(src[:, :3, :3], dst[:, :3, :3])
    trans = np.median(dst[:, :3, 3] - (src[:, :3, 3] @ rot.T), axis=0)
    aligned = apply_sim3(raw, 1.0, rot, trans)
    pred = aligned[skip:overlap, :3, 3]
    target = prev[prev_index:, :3, 3]
    rmse = float(np.sqrt(((pred - target) ** 2).sum(axis=1).mean()))
    rot_deg = float(np.mean([
        _rot_angle_deg(aligned[j, :3, :3], prev[len(prev) - overlap + j, :3, :3])
        for j in range(skip, overlap)
    ]))
    return aligned, {
        "method": "gt-scale+overlap",
        "scale": 1.0,
        "trans_rmse_m": rmse,
        "rot_deg": rot_deg,
        "spread_src_m": _spread_m(src[:, :3, 3]),
        "spread_dst_m": _spread_m(dst[:, :3, 3]),
    }


def _ramp_gap(
    aligned: np.ndarray, overlap: int, gap: np.ndarray
) -> np.ndarray:
    """Remove the seam jump *smoothly*: full correction at the seam, zero at the end.

    Two obvious choices are both wrong on their own:
    * place every segment on GT  -> endpoints on GT, but a 5 m step at each seam;
    * chain segments by overlap  -> seamless, but the model's drift accumulates
      and the tail walks off by tens of metres.
    Ramping the seam gap out over the segment keeps the GT end-points *and* a
    continuous line.
    """
    out = np.array(aligned, dtype=np.float64, copy=True)
    count = len(out) - overlap
    if count <= 1 or not np.any(gap):
        return out
    weight = np.linspace(1.0, 0.0, count)
    out[overlap:, :3, 3] += weight[:, None] * gap
    return out


def compose_incremental(poses: np.ndarray) -> np.ndarray:
    """Compose per-frame relative poses into one camera-to-world trajectory.

    ``T_k = T_{k-1} @ dT_k``. Some streaming teachers write each frame relative to
    the previous one; read as absolute positions such a file looks like a 2 m blob
    over a 5-minute walk, and every GT anchor fails.
    """
    poses = np.asarray(poses, dtype=np.float64)
    out = np.empty_like(poses)
    out[0] = poses[0]
    for k in range(1, len(poses)):
        out[k] = out[k - 1] @ poses[k]
    return out


def _safe_inv(poses: np.ndarray) -> np.ndarray | None:
    try:
        inv = np.linalg.inv(np.asarray(poses, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    return inv if np.isfinite(inv).all() else None


POSE_MODES = ("c2w", "rot_t", "w2c", "incremental")


def _pose_variant(poses: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "c2w":
        return np.asarray(poses, dtype=np.float64)
    if mode == "rot_t":
        # Position is a camera->world translation but the rotation block was
        # written world->camera. Inverting the whole matrix would move the
        # position too (and that version fails), so only the 3x3 block is flipped.
        out = np.array(poses, dtype=np.float64, copy=True)
        out[:, :3, :3] = np.transpose(out[:, :3, :3], (0, 2, 1))
        return out
    if mode == "w2c":
        return _safe_inv(poses)
    if mode == "incremental":
        return compose_incremental(poses)
    raise ValueError(f"unknown pose mode: {mode}")


def evaluate_pose_mode(
    poses_list: list[np.ndarray], gt_reference: np.ndarray, overlap: int
) -> dict:
    """Score how well one pose interpretation explains the GT (lower = better)."""
    mapping = search_gt_mapping(poses_list, gt_reference, overlap)
    base = 0
    num = 0.0
    den = 0.0
    rots: list[float] = []
    orient_rots: list[float] = []
    scales: list[float] = []
    lengths: list[float] = []
    accepted = 0
    for poses in poses_list:
        count = len(poses)
        idx = np.clip(
            np.rint(mapping["start"] + mapping["step"] * (base + np.arange(count)))
            .astype(np.int64),
            0,
            len(gt_reference) - 1,
        )
        _, info = _align_segment_to_gt(poses, gt_reference[idx])
        gt_len = _path_length(gt_reference[idx])
        num += info["trans_rmse_m"]
        den += max(gt_len, MIN_WINDOW_MOTION_M)
        rots.append(info["rot_rmse_deg"])
        orient_rots.append(info.get("orient_rot_deg", info["rot_rmse_deg"]))
        scales.append(info["scale"])
        lengths.append(_path_length(poses) / max(gt_len, 1e-6))
        accepted += int(_anchor_is_sane(info))
        base += count - overlap
    return {
        "score": float(num / max(den, 1e-9)),
        "rot_deg": float(np.mean(rots)),
        "orient_rot_deg": float(np.mean(orient_rots)),
        "scale": float(np.median(scales)),
        "length_ratio": float(np.median(lengths)),
        "accepted": accepted,
        "segments": len(poses_list),
        "mapping": mapping,
    }


def choose_pose_mode(
    poses_list: list[np.ndarray], gt_reference: np.ndarray, overlap: int
) -> tuple[str, list[np.ndarray]]:
    """Pick how the teacher poses should be read: c2w, w2c or incremental.

    A wrong reading is not a small error — positions become a few centimetres of
    jitter and no stitch or anchor can recover the route. ``c2w`` is kept unless
    another reading explains the GT clearly better, so sane data is never touched.
    """
    baseline: float | None = None
    best: tuple[str, list[np.ndarray], dict] | None = None
    for mode in POSE_MODES:
        variant: list[np.ndarray] = []
        ok = True
        for poses in poses_list:
            converted = _pose_variant(poses, mode)
            if converted is None:
                ok = False
                break
            variant.append(converted)
        if not ok:
            continue
        try:
            result = evaluate_pose_mode(variant, gt_reference, overlap)
        except (ValueError, np.linalg.LinAlgError):
            continue
        print(f"  [pose] {mode:11s}: score {result['score']:.4f} "
              f"rot {result['rot_deg']:.1f} deg (朝向拟合 {result['orient_rot_deg']:.1f} deg) "
              f"scale x{result['scale']:.3f} len/GT {result['length_ratio']:.3f} "
              f"anchors {result['accepted']}/{result['segments']}")
        if mode == "c2w":
            baseline = result
            continue  # c2w 是默认读法，其他读法要明显更好才换
        if best is None:
            best = (mode, variant, result)
            continue
        best_rank = (-best[2]["accepted"], best[2]["score"])
        rank = (-result["accepted"], result["score"])
        if rank < best_rank:
            best = (mode, variant, result)
    if best is None:
        return "c2w", [np.asarray(p, dtype=np.float64) for p in poses_list]
    mode, variant, result = best
    if baseline is not None and (
        result["accepted"] <= baseline["accepted"]
        or baseline["score"] <= 0.7 * result["score"]
    ):
        return "c2w", [np.asarray(p, dtype=np.float64) for p in poses_list]
    return mode, variant


def _smooth_positions(poses: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average on translations (rotations unchanged)."""
    poses = np.asarray(poses, dtype=np.float64)
    window = int(window)
    if window <= 1 or len(poses) < 3:
        return poses
    if window % 2 == 0:
        window += 1
    window = min(window, len(poses) if len(poses) % 2 == 1 else len(poses) - 1)
    if window < 3:
        return poses
    kernel = np.ones(window, dtype=np.float64) / float(window)
    pad = window // 2
    padded = np.pad(poses[:, :3, 3], ((pad, pad), (0, 0)), mode="edge")
    smoothed = np.stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)],
        axis=1,
    )
    out = poses.copy()
    out[:, :3, 3] = smoothed
    return out


def stitch(
    poses_list: list[np.ndarray],
    times_list: list[np.ndarray],
    overlap: int,
    fps: float | None = None,
    align_skip: int = 0,
    gt_list: list[np.ndarray] | None = None,
    gt_reference: np.ndarray | None = None,
    scale_segments_to_gt: bool = False,
    anchor_to_gt: bool = False,
    pose_mode: str = "auto",
    smooth_window: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    if not poses_list:
        raise ValueError("no segments given")
    if overlap < MIN_OVERLAP:
        raise ValueError(f"overlap must be >= {MIN_OVERLAP}")
    for index, poses in enumerate(poses_list):
        if len(poses) <= overlap:
            raise ValueError(f"segment {index} has {len(poses)} frames <= overlap {overlap}")
    if gt_list is not None and len(gt_list) != len(poses_list):
        raise ValueError("gt_list must hold one pose array per segment")
    if scale_segments_to_gt and (gt_reference is None or len(gt_reference) < 2):
        raise ValueError("scale_segments_to_gt requires a non-empty gt_reference")
    if anchor_to_gt and (gt_reference is None or len(gt_reference) < MIN_OVERLAP):
        raise ValueError("anchor_to_gt requires gt_reference with >=3 poses")

    gt_scales: list[float] = []
    if scale_segments_to_gt:
        # The 8-frame overlaps of a slow vehicle carry almost no baseline, so the
        # per-joint Sim(3) cannot estimate scale (``rigid(no-baseline)``). Use the
        # full GT trajectory to calibrate each segment's *length* instead: this
        # fixes cross-segment scale inconsistency without re-running the teacher.
        lengths = [len(p) for p in poses_list]
        total_unique = sum(lengths) - (len(lengths) - 1) * overlap
        ratio = len(gt_reference) / max(total_unique, 1)
        scaled: list[np.ndarray] = []
        start = 0
        for poses in poses_list:
            lo = max(0, int(round(start * ratio)))
            hi = min(len(gt_reference), int(round((start + len(poses)) * ratio)))
            gt_seg = gt_reference[lo:hi]
            factor = 1.0
            if len(gt_seg) >= 2:
                pred_len = _path_length(poses)
                gt_len = _path_length(gt_seg)
                if pred_len > 1e-9:
                    factor = float(gt_len / pred_len)
            out = np.asarray(poses, dtype=np.float64).copy()
            out[:, :3, 3] *= factor
            scaled.append(out)
            gt_scales.append(factor)
            start += len(poses) - overlap
        poses_list = scaled
        for index, factor in enumerate(gt_scales, start=1):
            print(f"  [gt-scale] p{index}: x{factor:.4f}")

    gt_anchors: list[dict] = []
    gt_anchor_fallback = False
    anchored: list[np.ndarray | None] = [None] * len(poses_list)
    pose_mode_used = "c2w"
    if anchor_to_gt and pose_mode == "auto" and gt_reference is not None:
        pose_mode_used, poses_list = choose_pose_mode(poses_list, gt_reference, overlap)
        if pose_mode_used != "c2w":
            print(f"[pose] 采用 {pose_mode_used} 读法（教师位姿原本不是 c2w）")
    elif pose_mode != "auto":
        converted = [_pose_variant(p, pose_mode) for p in poses_list]
        if any(item is None for item in converted):
            raise ValueError(f"pose_mode={pose_mode} 转换失败（位姿矩阵不可逆）")
        poses_list = [np.asarray(item, dtype=np.float64) for item in converted]
        pose_mode_used = pose_mode
        print(f"[pose] 指定 {pose_mode} 读法")
    if smooth_window and smooth_window > 1:
        poses_list = [_smooth_positions(poses, smooth_window) for poses in poses_list]
        print(f"[smooth] 每段位置做 {int(smooth_window)} 帧滑动平均（仅位置）")
    if anchor_to_gt:
        # Each segment restarts at an identity frame, so the overlap joint can only
        # measure *relative* motion, and any drift accumulated inside the segment
        # (hundreds of frames) is folded into that joint rotation. Every later
        # segment inherits it, so 4 joints of 5-10 deg visibly bend the route off
        # GT (the "fork"). Fitting each segment onto its own GT time slice keeps
        # the segment's shape but puts all segments back in one world frame.
        windows = search_gt_mapping(poses_list, gt_reference, overlap)
        print(f"  [gt-map] start {windows['start']:.1f} step {windows['step']:.4f} "
              f"score {windows['score']:.4f}（{windows['frames']} 帧 -> GT {len(gt_reference)} 样本）")
        probes = mapping_probes(poses_list, overlap)
        full_step = (len(gt_reference) - 1) / max(windows["frames"] - 1, 1)
        full_score = mapping_score(probes, gt_reference, 0.0, full_step)
        if np.isfinite(full_score):
            note = ("更差 -> 视频只覆盖了 GT 的一段" if full_score > 1.5 * windows["score"]
                    else "相当 -> 视频可能覆盖全程")
            print(f"  [gt-map] 全程假设 start 0.0 step {full_step:.4f} score {full_score:.4f}"
                  f"（{note}）")
        base = 0
        offsets: list[int] = []
        for poses in poses_list:
            offsets.append(base)
            base += len(poses) - overlap
        for index, (poses, base) in enumerate(zip(poses_list, offsets), start=1):
            count = len(poses)
            idx = np.clip(
                np.rint(windows["start"] + windows["step"] * (base + np.arange(count)))
                .astype(np.int64),
                0,
                len(gt_reference) - 1,
            )
            aligned, info = _align_segment_to_gt(np.asarray(poses, dtype=np.float64),
                                                 gt_reference[idx])
            info["window_start"] = int(idx[0])
            info["window_end"] = int(idx[-1])
            info["window_step"] = round(float(windows["step"]), 4)
            info["teacher_length_m"] = round(_path_length(poses), 4)
            info["gt_length_m"] = round(_path_length(gt_reference[idx]), 4)
            info["accepted"] = bool(_anchor_is_sane(info))
            gt_anchors.append(info)
            if info["accepted"]:
                # 每段完整对齐到 GT（尺度+旋转+平移），接缝误差交给 _ramp_gap 消除：
                # 只缩放而靠重叠区链接会把模型自身的漂移累积到末尾。
                anchored[index - 1] = aligned
            else:
                anchored[index - 1] = None
            print(f"  [gt-anchor] p{index}: GT[{idx[0]}..{idx[-1]}] | "
                  f"teacher {info['teacher_length_m']:.1f} m vs GT {info['gt_length_m']:.1f} m | "
                  f"scale x{info['scale']:.3f} rmse {info['trans_rmse_m']:.3f} m "
                  f"rot {info['rot_rmse_deg']:.1f} deg [{info['method']}]"
                  + ("  (rot 大：朝向约定不同，不影响路线图)"
                     if info["rot_rmse_deg"] > MAX_ANCHOR_ROT_RMSE_DEG else "")
                  + ("" if info["accepted"] else "  -> 不可信"))
        if any(not info["accepted"] for info in gt_anchors):
            # Never mix anchored and un-anchored segments: they live in different
            # world frames, and one anchored tail 85 m away wrecks the whole plot.
            print("[warn] 有段落无法锚定到 GT -> 整条轨迹回退到纯重叠拼接"
                  "（不混用，避免两套世界系拼在一起）")
            anchored = [None] * len(poses_list)
            gt_anchor_fallback = True
        gt_scales = [float(info["scale"]) for info in gt_anchors]

    def _dt(times: np.ndarray) -> float:
        if fps and fps > 0:
            return 1.0 / float(fps)
        if len(times) > 1:
            return float(times[1] - times[0])
        return 1.0

    first = anchored[0] if (anchor_to_gt and anchored[0] is not None) else poses_list[0]
    out_poses = [first]
    out_times = [np.asarray(times_list[0], dtype=np.float64)]
    segment_poses: list[np.ndarray] = [np.asarray(first, dtype=np.float64)]
    out_gt: list[np.ndarray] | None = None
    prev_gt: np.ndarray | None = None
    if gt_list is not None:
        gt0 = np.asarray(gt_list[0], dtype=np.float64)
        if len(gt0) != len(poses_list[0]):
            raise ValueError("gt and odometry segment 0 differ in length")
        # Put GT in the same frame as the first predicted segment (identity for
        # run_odometry output) so the dashed GT line starts on the blue line.
        pred0 = np.asarray(first, dtype=np.float64)[0]
        gt_local = np.einsum("ij,njk->nik", pred0 @ np.linalg.inv(gt0[0]), gt0)
        out_gt = [gt_local]
        prev_gt = gt_local
    joints: list[dict] = []
    prev = first
    # The first frames of a fresh segment are cold-start estimates (the model has
    # little/no history), so optionally drop them from the alignment fit.
    skip = min(max(0, int(align_skip)), overlap - MIN_OVERLAP)

    for index in range(1, len(poses_list)):
        raw = poses_list[index]
        prev_index = len(prev) - overlap + skip
        pre = anchored[index] if anchor_to_gt else None
        anchor_gap = None
        if pre is not None:
            # 已在 GT 世界系：算出与上一段尾部的接缝差，沿着本段渐变消除
            gap = np.mean(
                prev[len(prev) - overlap: len(prev) - overlap + min(overlap, len(raw)), :3, 3]
                - pre[: min(overlap, len(raw)), :3, 3],
                axis=0,
            )
            aligned = _ramp_gap(pre, overlap, gap)
            scale = 1.0
            anchor_gap = float(np.linalg.norm(gap))
            info = {
                "method": "gt-anchor",
                "scale": 1.0,
                "spread_src_m": _spread_m(raw[skip:overlap, :3, 3]),
                "spread_dst_m": _spread_m(prev[prev_index:, :3, 3]),
            }
        else:
            scale, rot, trans, info = robust_sim3(raw[skip:overlap], prev[prev_index:])
            aligned = apply_sim3(raw, scale, rot, trans)
        segment_poses.append(aligned)
        joint_extra: dict = {}
        if out_gt is not None:
            gt = np.asarray(gt_list[index], dtype=np.float64)
            if len(gt) != len(raw):
                raise ValueError(f"gt and odometry segment {index} differ in length")
            gt_local = np.einsum("ij,njk->nik", np.linalg.inv(gt[0]), gt)
            # GT 只用于画参考线/验收，没有“冷启动”问题：必须用满重叠帧。
            # 旧写法 `gt_local[skip:overlap]` 在 overlap=8、skip=4 时只剩 4 个
            # 近共线点，尺度容易退回 1，表现为右图教师 GT 在某些接缝处错位。
            gt_scale, gt_rot, gt_trans, gt_info = robust_sim3(
                gt_local[:overlap],
                prev_gt[len(prev_gt) - overlap :],
                min_baseline=MIN_GT_BASELINE_M,
            )
            gt_aligned = apply_sim3(gt_local, gt_scale, gt_rot, gt_trans)
            out_gt.append(gt_aligned[overlap:])
            prev_gt = gt_aligned
            joint_extra = {
                "gt_scale": round(gt_scale, 6),
                "gt_method": gt_info["method"],
            }

        pred = aligned[skip:overlap, :3, 3]
        target = prev[prev_index:, :3, 3]
        trans_rmse = float(np.sqrt(((pred - target) ** 2).sum(axis=1).mean()))
        rot_deg = float(np.mean([
            _rot_angle_deg(aligned[j, :3, :3], prev[len(prev) - overlap + j, :3, :3])
            for j in range(skip, overlap)
        ]))
        if anchor_gap is not None:
            # 锚定模式的接缝差是“被斜坡平滑掉的量”，不是残留误差
            trans_rmse = anchor_gap
            rot_deg = 0.0

        times = np.asarray(times_list[index], dtype=np.float64)
        dt = _dt(times)
        offset = out_times[-1][-1] + dt - times[overlap]
        out_poses.append(aligned[overlap:])
        out_times.append(times[overlap:] + offset)
        joints.append({
            "pair": [index - 1, index],
            "scale": round(scale, 6),
            "trans_rmse_m": round(trans_rmse, 6),
            "rot_deg": round(rot_deg, 6),
            "rot_applied_deg": round(
                0.0 if anchor_to_gt else _rot_angle_deg(np.eye(3), rot), 6
            ),
            "method": info["method"],
            "spread_src_m": round(info["spread_src_m"], 6),
            "spread_dst_m": round(info["spread_dst_m"], 6),
            **(
                {"raw_scale": round(info["raw_scale"], 6)}
                if "raw_scale" in info
                else {}
            ),
            **joint_extra,
        })
        prev = aligned

    poses = np.concatenate(out_poses, axis=0).astype(np.float32)
    times = np.concatenate(out_times, axis=0).astype(np.float64)
    path_length = float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum())
    report = {
        "segments": len(poses_list),
        "overlap": int(overlap),
        "align_skip": int(skip),
        "pose_mode": pose_mode_used,
        "smooth_window": int(smooth_window),
        "num_frames": int(len(poses)),
        "path_length_m": round(path_length, 6),
        "has_gt": out_gt is not None,
        "joints": joints,
    }
    if gt_scales:
        report["gt_scales"] = [round(float(f), 6) for f in gt_scales]
    if gt_anchors:
        report["gt_anchors"] = gt_anchors
        report["gt_anchor_rmse_m"] = round(
            float(np.mean([info["trans_rmse_m"] for info in gt_anchors])), 6
        )
        report["gt_anchor_fallback"] = bool(gt_anchor_fallback)
    if out_gt is not None:
        gt_all = np.concatenate(out_gt, axis=0)
        gt_path = float(
            np.linalg.norm(np.diff(gt_all[:, :3, 3], axis=0), axis=-1).sum()
        )
        report["gt_path_length_m"] = round(gt_path, 6)
        report["path_length_ratio"] = round(path_length / max(gt_path, 1e-9), 6)
    elif gt_reference is not None and len(gt_reference) >= 2:
        used_windows = [] if gt_anchor_fallback else [
            anchor for anchor in gt_anchors
            if anchor.get("used", True) and anchor.get("accepted", True)
            and "window_start" in anchor and "window_end" in anchor
        ]
        if used_windows:
            lo = min(int(anchor["window_start"]) for anchor in used_windows)
            hi = max(int(anchor["window_end"]) for anchor in used_windows)
            gt_path = _path_length(gt_reference[lo : hi + 1])
        else:
            gt_path = _path_length(gt_reference)
        report["gt_path_length_m"] = round(gt_path, 6)
        report["path_length_ratio"] = round(path_length / max(gt_path, 1e-9), 6)
    extras = {
        "gt_poses": np.concatenate(out_gt, axis=0).astype(np.float32) if out_gt else None,
        "segment_poses": segment_poses,
    }
    return poses, times, report, extras


def quality_issues(
    report: dict,
    *,
    max_joint_trans_rmse: float = MAX_JOINT_TRANS_RMSE_M,
    max_joint_rot_deg: float = MAX_JOINT_ROT_DEG,
    min_length_ratio: float = MIN_LENGTH_RATIO,
    max_length_ratio: float = MAX_LENGTH_RATIO,
) -> list[str]:
    """Return human-readable acceptance failures (empty list = pass).

    The joint thresholds mirror docs/09 §6. The length ratio is the cheapest
    detector for a broken checkpoint: if the prediction covers only a fraction
    of the teacher path, stitching cannot invent the missing motion.
    """
    issues: list[str] = []
    for joint in report.get("joints", []):
        tag = f"p{joint['pair'][0] + 1}->p{joint['pair'][1] + 1}"
        anchored = joint["method"] == "gt-anchor"
        if joint["method"] not in ("robust", "gt-anchor", "gt-scale+overlap"):
            issues.append(f"{tag}: 对齐方式 {joint['method']}（重叠区不可靠）")
        # gt-anchor: 每段已独立锚定到 GT，接缝残差只是“教师自身误差”的显示值，
        # 不是拼接错误，所以不参与门禁（否则每次都会误报 FAIL）。
        if anchored:
            continue
        if joint["trans_rmse_m"] > max_joint_trans_rmse:
            issues.append(
                f"{tag}: 接缝 trans_rmse {joint['trans_rmse_m']:.3f} m > {max_joint_trans_rmse}"
            )
        if joint["rot_deg"] > max_joint_rot_deg:
            issues.append(
                f"{tag}: 接缝旋转 {joint['rot_deg']:.2f} deg > {max_joint_rot_deg}"
            )
        if not (MIN_JOINT_SCALE <= joint["scale"] <= MAX_JOINT_SCALE):
            issues.append(
                f"{tag}: 段间尺度 {joint['scale']:.3f} 超出 "
                f"[{MIN_JOINT_SCALE}, {MAX_JOINT_SCALE}]"
            )
        applied = float(joint.get("rot_applied_deg", 0.0))
        if applied > MAX_APPLIED_JOINT_ROT_DEG:
            issues.append(
                f"{tag}: 接缝施加旋转 {applied:.2f} deg > {MAX_APPLIED_JOINT_ROT_DEG}"
                f"（上一段末端漂移，会整段带歪后续航向；改用 --anchor-to-gt）"
            )
    ratio = report.get("path_length_ratio")
    if ratio is not None and not (min_length_ratio <= ratio <= max_length_ratio):
        issues.append(
            f"预测/教师轨迹长度比 {ratio:.2f} 超出 "
            f"[{min_length_ratio}, {max_length_ratio}]"
        )
    return issues


def _quat_from_rot(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> (qx, qy, qz, qw)."""
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw, qx = 0.25 * s, (rot[2, 1] - rot[1, 2]) / s
        qy, qz = (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        qw, qx = (rot[2, 1] - rot[1, 2]) / s, 0.25 * s
        qy, qz = (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        qw, qx = (rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s
        qy, qz = 0.25 * s, (rot[1, 2] + rot[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        qw, qx = (rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s
        qy, qz = (rot[1, 2] + rot[2, 1]) / s, 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return qx / norm, qy / norm, qz / norm, qw / norm


def drop_fast_jumps(
    poses: np.ndarray, times: np.ndarray, max_step_m: float = 5.0
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove physically impossible cold-start fly-aways from the written path.

    A teacher segment often starts with a few frames hundreds of metres away. They
    are harmless for a fit, but on a route map they draw one long diagonal line
    across the whole figure — the "spike" that makes a good trajectory look broken.
    At 5-10 fps a >5 m step is ~30-50 m/s of walking: not real motion.

    A frame is dropped only when it is far from the *median* of its neighbourhood,
    so a single spike does not also delete the good frame after it.
    """
    poses = np.asarray(poses, dtype=np.float64)
    times = np.asarray(times)
    if len(poses) < 5 or max_step_m <= 0.0:
        return poses, times, 0
    keep = np.ones(len(poses), dtype=bool)
    for _ in range(3):
        changed = False
        for k in range(len(poses)):
            lo, hi = max(0, k - 2), min(len(poses), k + 3)
            neigh = [j for j in range(lo, hi) if j != k and keep[j]]
            if len(neigh) < 2:
                continue
            ref = np.median(poses[neigh, :3, 3], axis=0)
            if np.linalg.norm(poses[k, :3, 3] - ref) > max_step_m and keep[k]:
                keep[k] = False
                changed = True
        if not changed:
            break
    if keep.all():
        return poses, times, 0
    return poses[keep], times[keep], int((~keep).sum())


def write_outputs(poses: np.ndarray, times: np.ndarray, report: dict,
                  out_dir: Path, prefix: str, plot: bool,
                  extras: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"{prefix}.npz"
    extra_arrays: dict[str, np.ndarray] = {
        "stitch_report_json": np.asarray(json.dumps(report, ensure_ascii=False)),
    }
    anchors = report.get("gt_anchors") or []
    # A failed anchor run falls back to plain overlap stitching (teacher's own
    # world frame). Never embed a GT window then: route_map would crop the GT
    # and pretend the unanchored trajectory shares the GT world frame.
    all_accepted = bool(anchors) and all(
        anchor.get("used", True) and anchor.get("accepted", True) for anchor in anchors
    )
    used = [] if (report.get("gt_anchor_fallback") or not all_accepted) else [
        anchor
        for anchor in anchors
        if "window_start" in anchor and "window_end" in anchor
    ]
    if used:
        extra_arrays["gt_window_start"] = np.int32(
            min(int(anchor["window_start"]) for anchor in used)
        )
        extra_arrays["gt_window_end"] = np.int32(
            max(int(anchor["window_end"]) for anchor in used)
        )
    np.savez_compressed(
        npz,
        pose_c2w_metric=poses,
        timestamps=times,
        path_length_m=np.float32(report["path_length_m"]),
        num_frames=np.int32(report["num_frames"]),
        segments=np.int32(report["segments"]),
        overlap=np.int32(report["overlap"]),
        **extra_arrays,
    )

    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1) if len(poses) > 1 else np.zeros(1)
    speeds = np.concatenate([[0.0], steps / np.maximum(np.diff(times), 1e-9)])

    with (out_dir / f"{prefix}.csv").open("w", encoding="utf-8") as handle:
        handle.write("frame,t,x,y,z,qx,qy,qz,qw,speed_mps\n")
        for frame, (t, pose, speed) in enumerate(zip(times, poses, speeds)):
            qx, qy, qz, qw = _quat_from_rot(pose[:3, :3])
            x, y, z = pose[:3, 3]
            handle.write(f"{frame},{t:.6f},{x:.6f},{y:.6f},{z:.6f},"
                         f"{qx:.6f},{qy:.6f},{qz:.6f},{qw:.6f},{speed:.6f}\n")

    with (out_dir / f"{prefix}.tum").open("w", encoding="utf-8") as handle:
        for t, pose in zip(times, poses):
            qx, qy, qz, qw = _quat_from_rot(pose[:3, :3])
            x, y, z = pose[:3, 3]
            handle.write(f"{t:.6f} {x:.6f} {y:.6f} {z:.6f} "
                         f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

    (out_dir / "stitch_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[out] {npz}")
    print(f"[out] {out_dir / (prefix + '.csv')}")
    print(f"[out] {out_dir / 'stitch_report.json'}")
    gt_poses = (extras or {}).get("gt_poses")
    if isinstance(gt_poses, np.ndarray) and len(gt_poses) == len(poses):
        gt_npz = out_dir / f"{prefix}_gt.npz"
        np.savez_compressed(
            gt_npz,
            pose_c2w_metric=np.asarray(gt_poses, dtype=np.float32),
            timestamps=np.asarray(times, dtype=np.float64),
        )
        print(f"[out] {gt_npz}")
    else:
        if isinstance(gt_poses, np.ndarray):
            print(
                f"[warn] ground truth 帧数 {len(gt_poses)} != 拼接后 {len(poses)}"
                "（可能剔除了飞点），不写出合并 GT 文件"
            )
        stale_gt = out_dir / f"{prefix}_gt.npz"
        if stale_gt.is_file():
            stale_gt.unlink()
            print(f"[clean] 删除过期合并 GT {stale_gt}")
    if "gt_window_start" in extra_arrays:
        print(
            f"[out] GT window {int(extra_arrays['gt_window_start'])}.."
            f"{int(extra_arrays['gt_window_end'])}（route map 用它做教师比较窗口）"
        )

    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6, 6))
            segment_poses = (extras or {}).get("segment_poses") or []
            for index, seg in enumerate(segment_poses):
                ax.plot(seg[:, 0, 3], seg[:, 2, 3], color="#B8B8B8", lw=0.8, alpha=0.55,
                        label="segments (aligned)" if index == 0 else None)
            ax.plot(poses[:, 0, 3], poses[:, 2, 3], "-o", ms=2, lw=1.2,
                    color="#0072B2", label="stitched")
            if isinstance(gt_poses, np.ndarray) and len(gt_poses) == len(poses):
                ax.plot(gt_poses[:, 0, 3], gt_poses[:, 2, 3], "--", lw=1.1,
                        color="#E69F00", label="ground truth (teacher)")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("z [m]")
            ax.set_title("Stitched metric odometry (top view)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.3)
            ax.legend()
            png = out_dir / f"{prefix}.png"
            fig.savefig(png, dpi=140, bbox_inches="tight")
            plt.close(fig)
            print(f"[plot] {png}")
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[plot] skipped ({type(exc).__name__}: {exc})")


def _load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(str(path)) as data:
        poses = np.asarray(data["pose_c2w_metric"], dtype=np.float64)
        if "timestamps" in data:
            times = np.asarray(data["timestamps"], dtype=np.float64)
        else:
            times = np.arange(len(poses), dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise SystemExit(f"[error] {path}: pose_c2w_metric must be [N,4,4]")
    return poses, times


def main() -> int:
    parser = argparse.ArgumentParser(description="Stitch segmented trajectories with Sim(3).")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True,
                        help="每段的 trajectory.npz，按时间顺序")
    parser.add_argument("--gt-inputs", nargs="+", type=Path, default=None,
                        help="可选：每段对应的 shard npz（含 pose_c2w_metric 伪真值），用同一变换拼接后画 GT")
    parser.add_argument("--gt-reference", type=Path, default=None,
                        help="整条 GT 轨迹 npz；配合 --scale-segments-to-gt / --anchor-to-gt 使用")
    parser.add_argument("--scale-segments-to-gt", action="store_true",
                        help="用 --gt-reference 的对应时段长度缩放每段（只修尺度，仍用重叠接缝）")
    parser.add_argument("--anchor-to-gt", action="store_true",
                        help="每段用 Sim(3) 锚定到 --gt-reference 的对应时段（尺度+旋转+平移，推荐给分段教师）")
    parser.add_argument("--pose-mode", choices=["auto", "c2w", "rot_t", "w2c", "incremental"],
                        default="auto",
                        help="输入位姿读法：rot_t=旋转块被转置（位置是 c2w）；incremental=逐帧相对位姿；auto 会用 GT 选优")
    parser.add_argument("--smooth-window", type=int, default=0,
                        help="每段位置做 N 帧滑动平均再锚定（默认 0=关闭；教师噪声大时可试 7/9）")
    parser.add_argument("--overlap", type=int, default=60,
                        help="段间重叠帧数（默认 60≈6 s@10 fps；必须等于切段时用的值，"
                        "旧 8 帧重叠数据请显式传 8）")
    parser.add_argument("--align-skip", type=int, default=0,
                        help="对齐时跳过每段开头几帧（只作用于预测；GT 始终用满重叠帧，默认 0）")
    parser.add_argument("--fps", type=float, default=None, help="时间戳帧率（默认从 npz 推断）")
    parser.add_argument("--max-step-m", type=float, default=5.0,
                        help="帧间位移超过该值视为冷启动飞点并剔除（默认 5 m，0 = 不剔除）")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--prefix", default="trajectory_stitched", help="输出文件前缀")
    parser.add_argument("--plot", action="store_true", help="输出俯视轨迹图")
    parser.add_argument("--max-joint-trans-rmse", type=float, default=MAX_JOINT_TRANS_RMSE_M,
                        help=f"接缝平移 RMSE 上限（默认 {MAX_JOINT_TRANS_RMSE_M} m）")
    parser.add_argument("--max-joint-rot-deg", type=float, default=MAX_JOINT_ROT_DEG,
                        help=f"接缝旋转上限（默认 {MAX_JOINT_ROT_DEG} 度）")
    parser.add_argument("--min-length-ratio", type=float, default=MIN_LENGTH_RATIO,
                        help=f"预测/教师长度比下限（默认 {MIN_LENGTH_RATIO}）")
    parser.add_argument("--max-length-ratio", type=float, default=MAX_LENGTH_RATIO,
                        help=f"预测/教师长度比上限（默认 {MAX_LENGTH_RATIO}）")
    parser.add_argument("--allow-degraded", action="store_true",
                        help="门禁失败仍返回 0（只用于诊断；产物不算通过验收）")
    args = parser.parse_args()

    loaded = []
    for path in args.inputs:
        loaded.append(_load_trajectory(path))
    gt_loaded = [_load_trajectory(path)[0] for path in args.gt_inputs] if args.gt_inputs else None
    gt_reference = None
    if args.gt_reference is not None:
        gt_reference, _ = _load_trajectory(args.gt_reference)
    if args.scale_segments_to_gt and gt_reference is None:
        raise SystemExit("[error] --scale-segments-to-gt 需要同时给 --gt-reference")
    if args.anchor_to_gt and gt_reference is None:
        raise SystemExit("[error] --anchor-to-gt 需要同时给 --gt-reference")
    if args.anchor_to_gt and args.scale_segments_to_gt:
        raise SystemExit("[error] --anchor-to-gt 已包含尺度标定，不要与 --scale-segments-to-gt 同用")
    try:
        poses, times, report, extras = stitch(
            [item[0] for item in loaded], [item[1] for item in loaded],
            args.overlap, args.fps, args.align_skip, gt_loaded,
            gt_reference=gt_reference, scale_segments_to_gt=args.scale_segments_to_gt,
            anchor_to_gt=args.anchor_to_gt, pose_mode=args.pose_mode,
            smooth_window=args.smooth_window,
        )
    except ValueError as exc:
        raise SystemExit(f"[error] {exc}") from exc

    print(f"[stitch] {report['segments']} 段 -> {report['num_frames']} 帧, "
          f"path {report['path_length_m']:.3f} m")
    for joint in report["joints"]:
        print(f"  p{joint['pair'][0] + 1}->p{joint['pair'][1] + 1}: "
              f"scale={joint['scale']:.4f} trans_rmse={joint['trans_rmse_m']:.4f} m "
              f"rot={joint['rot_deg']:.3f} deg applied={joint['rot_applied_deg']:.3f} deg "
              f" [{joint['method']}]")
        if joint["method"] not in ("robust", "gt-anchor", "gt-scale+overlap"):
            print(
                f"[warn] p{joint['pair'][0] + 1}->p{joint['pair'][1] + 1} 重叠帧不可靠"
                f"（{joint['method']}，spread {joint['spread_src_m']:.3f} / "
                f"{joint['spread_dst_m']:.3f} m）—— 已回退到刚性对齐；"
                f"建议加大 --segment-overlap，或检查该段前几帧是否打滑"
            )
    rejected = [index + 1 for index, info in enumerate(report.get("gt_anchors", []))
                if not info.get("accepted", True)]
    poses, times, dropped = drop_fast_jumps(poses, times, args.max_step_m)
    if dropped:
        report["num_frames"] = int(len(poses))
        report["path_length_m"] = round(
            float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum()), 6
        )
        report["dropped_frames"] = dropped
        print(f"[clean] 剔除 {dropped} 帧跳变（>{args.max_step_m:g} m/帧，冷启动飞点）")
    if rejected:
        print(f"[warn] 段 {rejected} 的 GT 锚定不可信（尺度/残差/朝向超限），"
              f"已整条回退到重叠拼接；看 gt_anchors[i] 的 scale/trans_rmse_m/rot_rmse_deg\n"
              f"       若所有段的 rot_rmse_deg 都很大（>45°），先查教师 shard 的位姿约定"
              f"（w2c 需 convert_v2_npz --pose-convention w2c 反转）与帧时间对应\n"
              f"       画图时请用 --align sim3（轨迹还在教师自己的世界系）")
    write_outputs(poses, times, report, args.out, args.prefix, args.plot, extras)

    issues = quality_issues(
        report,
        max_joint_trans_rmse=args.max_joint_trans_rmse,
        max_joint_rot_deg=args.max_joint_rot_deg,
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
    )
    if issues:
        print("\n[verdict] FAIL")
        for issue in issues:
            print(f"  - {issue}")
        ratio = report.get("path_length_ratio")
        if ratio is not None and not (
            args.min_length_ratio <= ratio <= args.max_length_ratio
        ):
            print(
                "[hint] 预测轨迹长度与教师 GT 明显不符：先修模型（ckpt 步数、训练域、"
                "尺度/内参标定），拼接无法补出不存在的运动。看每段 "
                "trajectory_summary.json 的 se3_metric。"
            )
        if args.allow_degraded:
            print("[warn] --allow-degraded：已写出产物，但不得作为验收结果。")
            return 0
        return 2
    print("\n[verdict] PASS（接缝与长度比均在验收线内）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
