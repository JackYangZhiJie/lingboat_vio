#!/usr/bin/env python3
"""End-to-end annotation / odometry consistency validator.

Validates that the teacher pseudo-GT, the converted training shard and the
student trajectory outputs describe the *same* sequence under the *same*
convention, scale, timestamps and frame order — without assuming any of those
up front (conventions are probed and reported).

Pipeline artifacts (default layout):

    <project>/data/frames/<seq>/                     extracted RGB frames
    <teacher>/outputs/<seq>/{manifest.json,*.npz}    LingBot-Map 2.0 output
    <project>/data/processed/<seq>.npz               training shard
    <project>/outputs/odom/<seq>/trajectory.{npz,csv,tum}
    <project>/outputs/odom/<seq>/trajectory_summary.json

What is compared strictly (must match):

    teacher poses/intrinsics ──► shard pose_c2w_metric/intrinsics/depth
    trajectory.npz ──► trajectory.tum / trajectory.csv / trajectory_summary.json
    sequence list ──► frames dir ──► teacher manifest/chunks ──► shard ──► manifests

Sliced artifacts (``<base>_p1 .. <base>_pN``) are supported:

  * split copies of one trajectory (e.g. convert_tartan_gt --frames-per-shard /
    manage_shards auto-split): parts keep the original world frame; validated as a
    group with contiguous numbering, exact reference-slice equality (against
    data/processed_unsplit/<base>.npz, full teacher output, or --reference-npz),
    coverage, order and boundary-continuity / no-re-anchor checks;
  * independent teacher segments (split_frames / extract_frames --split-size /
    auto_odometry): each part is a standalone teacher session; per-part checks run
    as usual and the group adds overlap-frame content checks, full-frame coverage,
    and stitched-output (outputs/odom/<base>/ + stitch_report.json) checks.

What is compared loosely (convention + quality, NOT equality):

    student trajectory vs shard/teacher pose — the student is a prediction, so
    only frame count, timestamps, metadata provenance and recomputed metrics
    are checked; ATE/RPE/scale are reported as diagnostics.

Usage:

    python scripts/dataset/validate/verify_annotation_consistency.py \
        --data-root ~/Program/lingbot_mono_vo \
        --teacher-root ~/Program/lingbot/lingbot-map-v2 \
        --shard-root data/processed \
        --seq seq_0001 --sample 200 \
        --out reports/annotation_consistency/report.json

    # all sequences (100 GB batch), quick sample of 200 frames per seq:
    python scripts/dataset/validate/verify_annotation_consistency.py \
        --data-root ~/Program/lingbot_mono_vo \
        --teacher-root ~/Program/lingbot/lingbot-map-v2 \
        --sample 200 --jobs 4

Exit codes: 0 = no FAIL/ERROR, 1 = at least one FAIL/ERROR, 2 = CLI/IO error.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
TRAINING_SHARD_KEYS = ("images", "intrinsics", "pose_c2w_metric", "depth_metric", "depth_conf")
TEACHER_META_KEYS = (
    "keyframe_policy",
    "keyframe_interval",
    "input_count",
    "checkpoint_sha256",
    "temporal_capacity",
)
TEACHER_POSE_KEYS = ("poses_c2w", "pose_c2w", "poses_c2w_metric", "c2w")
TEACHER_INTR_KEYS = ("intrinsics", "intrinsic")
TUM_COLUMNS = ("t", "tx", "ty", "tz", "qx", "qy", "qz", "qw")
CSV_HEADER = ["frame", "t", "x", "y", "z", "qx", "qy", "qz", "qw", "speed_mps"]
SE3_FIELDS = (
    "ate_se3_m",
    "gt_length_m",
    "pred_length_m",
    "scale_error_pct",
    "rpe_trans_m",
    "rpe_rot_deg",
)

# Tolerance definitions.  "Same" means: equal up to float32/text rounding,
# NOT approximate geometric equality.
TOL = {
    # 3x3 rotation matrices / homogeneous bottom row (dimensionless)
    "rot_elem_atol": 1e-6,
    "rot_angle_deg": 1e-3,
    "ortho_atol": 1e-5,
    "det_atol": 1e-5,
    "homog_atol": 1e-6,
    # metric translations and scale (metres, relative)
    "trans_atol": 1e-6,
    "trans_rtol": 1e-6,
    "scale_rel_atol": 1e-5,
    "scale_anisotropy_atol": 1e-5,
    "depth_scale_rel_atol": 0.01,
    # intrinsics in pixels
    "intr_atol": 1e-4,
    "intr_rtol": 1e-7,
    # quaternions (unit, xyzw)
    "quat_norm_atol": 1e-5,
    "quat_comp_atol": 1e-6,
    "quat_angle_deg": 1e-4,
    # timestamps (seconds, relative)
    "ts_text_atol": 1e-6,
    "ts_uniform_atol": 2e-6,
    "fps_atol": 1e-4,
    # CSV speed (m/s)
    "speed_atol": 1e-5,
    # summary JSON / recomputed metrics
    "summary_rel_atol": 1e-5,
    "summary_abs_atol": 1e-5,
    # depth / confidence float16 comparisons
    "depth_atol": 1e-3,
    "depth_rtol": 2e-3,
    # image pixel check (optional)
    "image_max_abs": 2.0,
    "image_mean_abs": 0.5,
}


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------


def _clean(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def make_check(
    check_id: str,
    name: str,
    category: str,
    stage: str,
    status: str,
    *,
    tolerance: Any = None,
    metrics: dict[str, Any] | None = None,
    message: str = "",
    **extra: Any,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": check_id,
        "name": name,
        "category": category,
        "stage": stage,
        "status": status,
    }
    if tolerance is not None:
        item["tolerance"] = tolerance
    if metrics is not None:
        item["metrics"] = metrics
    if message:
        item["message"] = message
    item.update(extra)
    return item


class IssueSink:
    """Per-sequence mismatch locator with a hard output cap."""

    def __init__(self, seq_id: str, max_issues: int = 200) -> None:
        self.seq_id = seq_id
        self.max_issues = max(0, int(max_issues))
        self.items: list[dict[str, Any]] = []
        self.total = 0

    def add(
        self,
        frame_id: int | None,
        field: str,
        *,
        expected: Any = None,
        actual: Any = None,
        abs_diff: float | None = None,
        tolerance: Any = None,
        stage: str,
        check_id: str,
        severity: str = "ERROR",
        frame_name: str | None = None,
        detail: str | None = None,
        seq_id: str | None = None,
        part_id: str | None = None,
        global_frame_id: int | None = None,
    ) -> None:
        self.total += 1
        if len(self.items) >= self.max_issues:
            return
        item: dict[str, Any] = {
            "seq_id": seq_id or self.seq_id,
            "frame_id": frame_id,
            "frame_name": frame_name,
            "field": field,
            "abs_diff": abs_diff,
            "tolerance": tolerance,
            "stage": stage,
            "check_id": check_id,
            "severity": severity,
        }
        if part_id is not None:
            item["part_id"] = part_id
        if global_frame_id is not None:
            item["global_frame_id"] = int(global_frame_id)
        if expected is not None:
            item["expected"] = expected
        if actual is not None:
            item["actual"] = actual
        if detail:
            item["detail"] = detail
        self.items.append(item)


def aggregate_status(checks: Sequence[dict[str, Any]]) -> str:
    statuses = {c["status"] for c in checks}
    if "ERROR" in statuses or "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    if "PASS" in statuses:
        return "PASS"
    return "SKIP"


def _abs_stats(diff: np.ndarray) -> dict[str, float]:
    arr = np.asarray(diff, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    ad = np.abs(arr)
    return {
        "n": int(arr.size),
        "max_abs_diff": float(ad.max()),
        "mean_abs_diff": float(ad.mean()),
        "rmse": float(np.sqrt(np.mean(arr * arr))),
        "p95_abs_diff": float(np.percentile(ad, 95)),
    }


def _safe_ratio(value: float, reference: float) -> float:
    return float(value / max(abs(float(reference)), 1e-12))


# ---------------------------------------------------------------------------
# CLI sampling helpers
# ---------------------------------------------------------------------------


def parse_sample_spec(text: str | float | int) -> dict[str, Any]:
    s = str(text).strip().lower()
    if s in {"", "0", "0.0", "all", "full", "none"}:
        return {"mode": "full", "value": 0}
    try:
        v = float(s)
    except ValueError as exc:
        raise ValueError(f"--sample expects 0/all, N frames, or fraction in (0,1): {text!r}") from exc
    if not math.isfinite(v) or v <= 0:
        return {"mode": "full", "value": 0}
    if 0.0 < v < 1.0:
        return {"mode": "fraction", "value": v}
    return {"mode": "count", "value": int(round(v))}


def sample_indices(n: int, spec: dict[str, Any]) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    mode = spec.get("mode", "full")
    if mode == "full":
        return np.arange(n, dtype=np.int64)
    if mode == "fraction":
        k = max(1, int(math.ceil(n * float(spec["value"]))))
    else:
        k = max(1, int(spec["value"]))
    k = min(n, k)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, k).round().astype(np.int64))


# ---------------------------------------------------------------------------
# NPZ header-only schema inspection
# ---------------------------------------------------------------------------


def npz_header_info(path: Path) -> dict[str, dict[str, Any]]:
    """Read shape/dtype of every .npy member without decompressing payloads."""
    info: dict[str, dict[str, Any]] = {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".npy"):
                    continue
                key = name[:-4]
                try:
                    with zf.open(name) as fh:
                        version = np.lib.format.read_magic(fh)
                        if version == (1, 0):
                            shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
                        elif version == (2, 0):
                            shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
                        else:
                            # NPY 3.0 is rare; fall back to the internal reader
                            # when available, else mark unreadable.
                            try:
                                from numpy.lib._format_impl import _read_array_header

                                shape, fortran, dtype = _read_array_header(fh, version)
                            except Exception as exc:  # pragma: no cover
                                info[key] = {"error": f"unsupported npy version {version}: {exc}"}
                                continue
                        info[key] = {
                            "shape": list(shape),
                            "dtype": str(dtype),
                            "fortran_order": bool(fortran),
                        }
                except Exception as exc:
                    info[key] = {"error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        info["__error__"] = {"error": f"{type(exc).__name__}: {exc}"}
    return info


def decode_scalar_text(raw: Any) -> str:
    arr = np.asarray(raw)
    if arr.shape == ():
        val = arr.item()
    elif arr.size == 1:
        val = arr.reshape(-1)[0].item()
    else:
        val = arr.tolist()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def decode_teacher_meta(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        text = decode_scalar_text(raw)
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# pose / quaternion / matrix helpers
# ---------------------------------------------------------------------------


def quat_xyzw_to_R(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q[None]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R[0] if single else R


def R_to_quat_xyzw(T: np.ndarray) -> np.ndarray:
    """Same branch logic as runtime.trajectory.pose_to_quat_xyzw (single frame)."""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (degrees) between batches Ra and Rb."""
    Ra = np.asarray(Ra, dtype=np.float64)
    Rb = np.asarray(Rb, dtype=np.float64)
    Rd = np.einsum("nji,njk->nik", Ra, Rb)
    tr = np.einsum("nii->n", Rd)
    skew = 0.5 * np.stack(
        [
            Rd[:, 2, 1] - Rd[:, 1, 2],
            Rd[:, 0, 2] - Rd[:, 2, 0],
            Rd[:, 1, 0] - Rd[:, 0, 1],
        ],
        axis=-1,
    )
    return np.degrees(np.arctan2(np.linalg.norm(skew, axis=-1), 0.5 * (tr - 1.0)))


def normalize_pose_batch(raw: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """[N,3,4] / [N,4,4] -> [N,4,4] float64; also detect a transposed layout."""
    arr = np.asarray(raw)
    info: dict[str, Any] = {"input_shape": list(arr.shape), "input_dtype": str(arr.dtype)}
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"unsupported pose array shape {arr.shape}")
    if arr.shape[-2:] == (3, 4):
        arr = arr.astype(np.float64, copy=False)
        bottom = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (arr.shape[0], 1, 4))
        arr = np.concatenate([arr, bottom], axis=1)
        info["layout"] = "3x4_padded"
    elif arr.shape[-2:] == (4, 4):
        arr = arr.astype(np.float64, copy=False)
        info["layout"] = "4x4"
    else:
        raise ValueError(f"unsupported pose matrix shape {arr.shape}")
    bottom_err = np.abs(arr[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])).max(axis=-1) if len(arr) else np.zeros(0)
    # A transposed homogeneous transform has its [0,0,0,1] in the last column.
    col_hom = np.array([0.0, 0.0, 0.0, 1.0])
    col_err = np.abs(arr[:, :, 3] - col_hom).max(axis=-1) if len(arr) else np.zeros(0)
    if len(arr) and float(np.max(bottom_err)) > TOL["homog_atol"] and float(np.max(col_err)) <= TOL["homog_atol"]:
        arr = np.transpose(arr, (0, 2, 1))
        info["layout"] = "4x4_transposed_detected"
        info["transposed_detected"] = True
        bottom_err = col_err
    info["max_bottom_row_err"] = float(np.max(bottom_err)) if len(arr) else 0.0
    return arr, info


def pose_array_sanity(T: np.ndarray, name: str) -> dict[str, Any]:
    """Orthonormality / determinant / finiteness probe for [N,4,4]."""
    R = T[:, :3, :3]
    finite = bool(np.isfinite(T).all())
    ortho = np.abs(np.einsum("nji,njk->nik", R, R) - np.eye(3)[None]).max(axis=(1, 2)) if len(T) else np.zeros(0)
    det = np.linalg.det(R) if len(T) else np.zeros(0)
    bottom = np.abs(T[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])).max(axis=-1) if len(T) else np.zeros(0)
    return {
        "name": name,
        "n_frames": int(len(T)),
        "finite": finite,
        "max_orthonormality_err": float(ortho.max()) if len(ortho) else 0.0,
        "det_min": float(det.min()) if len(det) else None,
        "det_max": float(det.max()) if len(det) else None,
        "max_det_deviation": float(np.abs(det - 1.0).max()) if len(det) else 0.0,
        "right_handed": bool(len(det) > 0 and np.all(det > 0)),
        "max_bottom_row_err": float(bottom.max()) if len(bottom) else 0.0,
        "first_pose_identity": bool(len(T) > 0 and float(np.abs(T[0] - np.eye(4)).max()) <= 1e-5),
        "path_length_m": float(
            np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=-1).sum() if len(T) > 1 else 0.0
        ),
        "first_translation": T[0, :3, 3].tolist() if len(T) else None,
        "last_translation": T[-1, :3, 3].tolist() if len(T) else None,
    }


def pose_array_sanity_check(sanity: dict[str, Any], check_id: str, stage: str) -> dict[str, Any]:
    problems: list[str] = []
    if not sanity["finite"]:
        problems.append("non-finite values")
    if sanity["max_bottom_row_err"] > TOL["homog_atol"]:
        problems.append(f"bottom row err {sanity['max_bottom_row_err']:.3g}")
    if sanity["max_orthonormality_err"] > TOL["ortho_atol"]:
        problems.append(f"rotation not orthonormal (err {sanity['max_orthonormality_err']:.3g})")
    if sanity["max_det_deviation"] > TOL["det_atol"]:
        problems.append(f"det(R) deviates from +1 (max {sanity['max_det_deviation']:.3g})")
    if not sanity["right_handed"]:
        problems.append("rotation is not right-handed (det<=0)")
    return make_check(
        check_id,
        f"{sanity['name']} pose matrix convention sanity",
        "convention",
        stage,
        "FAIL" if problems else "PASS",
        tolerance={
            "ortho_atol": TOL["ortho_atol"],
            "det_atol": TOL["det_atol"],
            "homog_atol": TOL["homog_atol"],
        },
        metrics={k: v for k, v in sanity.items() if k not in {"name"}},
        message="; ".join(problems) if problems else "finite, row-major 4x4, R^T R=I, det=+1",
    )


def transform_pose_candidates(T: np.ndarray) -> dict[str, np.ndarray]:
    """Candidate pose-direction/rotation interpretations, probed not assumed."""
    out: dict[str, np.ndarray] = {"identity": T}
    try:
        out["inverse"] = np.linalg.inv(T)
    except np.linalg.LinAlgError:
        out["inverse"] = np.full_like(T, np.nan)
    rt = T.copy()
    rt[:, :3, :3] = np.transpose(T[:, :3, :3], (0, 2, 1))
    out["rot_transpose"] = rt
    inc = np.empty_like(T)
    cur = np.eye(4, dtype=np.float64)
    for i in range(len(T)):
        cur = cur @ T[i]
        inc[i] = cur
    out["incremental"] = inc
    return out


def compare_pose_batches(
    ref: np.ndarray,
    cand: np.ndarray,
    idx: np.ndarray,
    *,
    fit_scale: bool = True,
) -> dict[str, Any]:
    """Compare cand (teacher) against ref (shard) on sampled frames."""
    if len(idx) == 0:
        return {"n": 0}
    idx = np.clip(idx, 0, min(len(ref), len(cand)) - 1)
    R_ref = ref[idx, :3, :3]
    R_c = cand[idx, :3, :3]
    t_ref = ref[idx, :3, 3]
    t_c = cand[idx, :3, 3]

    rot_elem_diff = np.abs(R_ref - R_c)
    rot_angles = rotation_angle_deg(R_c, R_ref)

    denom = float(np.sum(t_c * t_c))
    scale_identifiable = bool(fit_scale and denom > 1e-18)
    scale = float(np.sum(t_c * t_ref) / denom) if scale_identifiable else 1.0
    if not math.isfinite(scale) or scale <= 0:
        scale_fit_ok = False
        scale = 1.0
    else:
        scale_fit_ok = True

    scaled_t_c = scale * t_c
    resid = t_ref - scaled_t_c
    comp_abs = np.abs(resid)
    tol_comp = TOL["trans_atol"] + TOL["trans_rtol"] * np.maximum(np.abs(scaled_t_c), np.abs(t_ref))
    norm_ratio = comp_abs / tol_comp
    frame_l2 = np.linalg.norm(resid, axis=-1)

    # per-frame rotation tolerance ratio
    rot_elem_frame = rot_elem_diff.max(axis=(1, 2))
    rot_ratio = np.maximum(
        rot_elem_frame / TOL["rot_elem_atol"],
        rot_angles / TOL["rot_angle_deg"],
    )
    trans_ratio = norm_ratio.max(axis=1)

    # scale anisotropy / per-axis consistency
    axis_scales: dict[str, float | None] = {}
    max_axis_energy = float(np.max(np.sum(t_c * t_c, axis=0))) if len(t_c) else 0.0
    for j, axis in enumerate("xyz"):
        e = float(np.sum(t_c[:, j] * t_c[:, j]))
        if e > max(1e-18, 1e-12 * max(1.0, max_axis_energy)):
            axis_scales[axis] = float(np.sum(t_c[:, j] * t_ref[:, j]) / e)
        else:
            axis_scales[axis] = None
    valid_axes = [v for v in axis_scales.values() if v is not None]
    anisotropy = None
    if len(valid_axes) >= 2 and min(valid_axes) > 0:
        anisotropy = float(max(valid_axes) / min(valid_axes) - 1.0)

    norms_c = np.linalg.norm(t_c, axis=-1)
    norms_ref = np.linalg.norm(t_ref, axis=-1)
    mask = norms_c > max(1e-6, 1e-3 * float(norms_c.max()) if len(norms_c) else 1e-6)
    frame_ratios = norms_ref[mask] / norms_c[mask] if np.any(mask) else np.zeros(0)
    ratio_stats = None
    if len(frame_ratios):
        med = float(np.median(frame_ratios))
        ratio_stats = {
            "median": med,
            "min": float(frame_ratios.min()),
            "max": float(frame_ratios.max()),
            "max_rel_dev_vs_scale": float(np.max(np.abs(frame_ratios - scale)) / max(abs(scale), 1e-12)),
        }

    return {
        "n": int(len(idx)),
        "scale_est": scale,
        "scale_identifiable": scale_identifiable,
        "scale_fit_ok": scale_fit_ok,
        "scale_axis": axis_scales,
        "scale_anisotropy_rel": anisotropy,
        "scale_ratio_stats": ratio_stats,
        "rotation": {
            "max_abs_elem": float(rot_elem_diff.max()),
            "mean_abs_elem": float(rot_elem_diff.mean()),
            "rmse_elem": float(np.sqrt(np.mean(rot_elem_diff * rot_elem_diff))),
            "max_angle_deg": float(rot_angles.max()),
            "mean_angle_deg": float(rot_angles.mean()),
            "rmse_angle_deg": float(np.sqrt(np.mean(rot_angles * rot_angles))),
            "per_frame_ratio": rot_ratio,
            "per_frame_angle_deg": rot_angles,
            "per_frame_max_elem": rot_elem_frame,
        },
        "translation": {
            "max_abs_diff": float(comp_abs.max()),
            "mean_abs_diff": float(comp_abs.mean()),
            "rmse": float(np.sqrt(np.mean(resid * resid))),
            "max_l2": float(frame_l2.max()),
            "mean_l2": float(frame_l2.mean()),
            "rmse_l2": float(np.sqrt(np.mean(frame_l2 * frame_l2))),
            "per_frame_ratio": trans_ratio,
            "per_frame_l2": frame_l2,
            "per_frame_resid": resid,
            "per_frame_comp_abs": comp_abs,
            "scaled_cand_t": scaled_t_c,
        },
        "matrix": {
            "max_abs_diff": float(max(rot_elem_diff.max(), comp_abs.max())),
            "mean_abs_diff": float(np.mean(np.concatenate([rot_elem_diff.reshape(-1), comp_abs.reshape(-1)]))),
        },
    }


def _candidate_score(stats: dict[str, Any], ref_norm: float, cand_norm: float) -> float:
    if stats.get("n", 0) == 0:
        return float("inf")
    norm_scale = max(ref_norm, cand_norm, 1e-6)
    return float(stats["rotation"]["max_angle_deg"] / 1.0 + stats["translation"]["mean_l2"] / norm_scale)


# ---------------------------------------------------------------------------
# filesystem / sequence helpers
# ---------------------------------------------------------------------------


def resolve_layout(args: argparse.Namespace) -> dict[str, Any]:
    data_root = Path(args.data_root).expanduser()
    if not data_root.is_absolute():
        data_root = (Path.cwd() / data_root).resolve()
    else:
        data_root = data_root.resolve()

    if (data_root / "data").is_dir():
        project_root = data_root
        data_dir = data_root / "data"
    elif data_root.name == "data" or (data_root / "processed").is_dir() or (data_root / "frames").is_dir():
        data_dir = data_root
        project_root = data_root.parent
    else:
        project_root = data_root
        data_dir = data_root / "data"

    frames_root = data_dir / "frames"

    def resolve_cli(raw: str | Path | None, default: Path) -> Path:
        if raw is None:
            return default
        p = Path(raw).expanduser()
        if p.is_absolute():
            return p.resolve()
        for base in (project_root, data_dir, Path.cwd()):
            cand = (base / p).resolve()
            if cand.exists():
                return cand
        return (project_root / p).resolve()

    shard_root = resolve_cli(args.shard_root, data_dir / "processed")
    student_root = resolve_cli(getattr(args, "student_root", None), project_root / "outputs" / "odom")

    teacher_root_raw = getattr(args, "teacher_root", None)
    if teacher_root_raw is not None:
        teacher_root = resolve_cli(teacher_root_raw, project_root.parent / "lingbot" / "lingbot-map-v2")
    else:
        teacher_root = (project_root.parent / "lingbot" / "lingbot-map-v2").resolve()
    if teacher_root.name == "outputs":
        teacher_outputs = teacher_root
    elif (teacher_root / "outputs").is_dir() or (teacher_root / "infer.py").is_file():
        teacher_outputs = teacher_root / "outputs"
    else:
        teacher_outputs = teacher_root

    calib_raw = getattr(args, "calib", None)
    if calib_raw is not None:
        calib = resolve_cli(calib_raw, project_root / "configs" / "camera_calib.yaml")
    else:
        candidate = project_root / "configs" / "camera_calib.yaml"
        calib = candidate if candidate.is_file() else None

    unsplit_default = shard_root.parent / "processed_unsplit"
    unsplit_root = resolve_cli(getattr(args, "unsplit_root", None), unsplit_default)
    reference_raw = getattr(args, "reference_npz", None)
    reference_npz = resolve_cli(reference_raw, Path("")) if reference_raw is not None else None

    return {
        "project_root": project_root,
        "data_dir": data_dir,
        "frames_root": frames_root,
        "shard_root": shard_root,
        "unsplit_root": unsplit_root,
        "reference_npz": reference_npz,
        "student_root": student_root,
        "teacher_root": teacher_root,
        "teacher_outputs": teacher_outputs,
        "calib": calib,
    }


def discover_sequences(layout: dict[str, Any]) -> list[str]:
    ids: set[str] = set()
    frames_root: Path = layout["frames_root"]
    if frames_root.is_dir():
        ids.update(
            p.name
            for p in frames_root.iterdir()
            if p.is_dir() and not p.name.startswith((".", "_"))
        )
    teacher_out: Path = layout["teacher_outputs"]
    if teacher_out.is_dir():
        ids.update(
            p.name
            for p in teacher_out.iterdir()
            if p.is_dir()
            and not p.name.startswith((".", "_"))
            and (p / "manifest.json").is_file()
        )
    shard_root: Path = layout["shard_root"]
    shard_parts: dict[str, set[str]] = {}
    if shard_root.is_dir():
        for p in shard_root.glob("*.npz"):
            if p.name.startswith((".", "_")) or p.stem.endswith("_teacher"):
                continue
            ids.add(p.stem)
            parsed = split_slice_name(p.stem)
            if parsed:
                shard_parts.setdefault(parsed[0], set()).add(p.stem)
    student_root: Path = layout["student_root"]
    if student_root.is_dir():
        ids.update(
            p.name
            for p in student_root.iterdir()
            if p.is_dir()
            and not p.name.startswith((".", "_"))
            and ((p / "trajectory.npz").is_file() or (p / "trajectory.csv").is_file())
        )
    # A slice base (e.g. ``tg_x`` when only ``tg_x_p1..pN.npz`` exist) is not a
    # standalone sequence: the slice-group validator handles it from its parts.
    for base, part_stems in shard_parts.items():
        if part_stems and not (shard_root / f"{base}.npz").is_file():
            ids.discard(base)
    return sorted(ids)


def scan_frames_dir(frames_dir: Path) -> dict[str, Any]:
    if not frames_dir.is_dir():
        return {"exists": False, "count": 0, "files": []}
    files = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    names = [p.name for p in files]
    nums: list[int | None] = []
    for p in files:
        matches = re.findall(r"\d+", p.stem)
        nums.append(int(matches[-1]) if matches else None)
    numeric_order = sorted(
        zip([n if n is not None else 10**18 for n in nums], names),
        key=lambda pair: (pair[0], pair[1]),
    )
    numeric_names = [name for _, name in numeric_order]
    gaps: list[int] = []
    contiguous = None
    start = None
    if files and all(n is not None for n in nums):
        uniq = sorted(set(n for n in nums if n is not None))
        start = uniq[0]
        contiguous = uniq == list(range(start, start + len(uniq)))
        if not contiguous:
            full = set(range(start, uniq[-1] + 1))
            gaps = sorted(full - set(uniq))[:50]
    return {
        "exists": True,
        "count": len(files),
        "files": names,
        "first": names[0] if names else None,
        "last": names[-1] if names else None,
        "numeric_start": start,
        "contiguous_numbers": contiguous,
        "missing_numbers": gaps,
        "duplicate_numbers": len([n for n in nums if n is not None]) - len(set(n for n in nums if n is not None)),
        "lexicographic_matches_numeric": names == numeric_names,
        "numeric_order_example": numeric_names[:10],
    }


# ---------------------------------------------------------------------------
# teacher loader
# ---------------------------------------------------------------------------


def _teacher_meta_from_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in TEACHER_META_KEYS:
        if k in manifest:
            out[k] = manifest[k]
    ids = manifest.get("persistent_raw_ids")
    if isinstance(ids, list):
        out["persistent_count"] = len(ids)
    return out


def load_teacher_sequence(seq_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exists": seq_dir.is_dir(),
        "dir": str(seq_dir),
        "manifest": None,
        "manifest_error": None,
        "manifest_path": str(seq_dir / "manifest.json"),
        "chunks": [],
        "poses": None,
        "intrinsics": None,
        "raw_indices": None,
        "frame_indices": None,
        "chunk_map": [],
        "pose_key": None,
        "errors": [],
    }
    if not result["exists"]:
        return result
    manifest_path = seq_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            result["manifest"] = manifest if isinstance(manifest, dict) else None
            if not isinstance(manifest, dict):
                result["manifest_error"] = "manifest.json is not a JSON object"
        except Exception as exc:
            result["manifest_error"] = f"{type(exc).__name__}: {exc}"
    else:
        result["manifest_error"] = "manifest.json missing"

    npz_files = sorted(p for p in seq_dir.glob("*.npz") if not p.name.startswith("."))
    result["chunks"] = [p.name for p in npz_files]
    poses_list: list[np.ndarray] = []
    intr_list: list[np.ndarray] = []
    raw_list: list[np.ndarray] = []
    frame_idx_list: list[np.ndarray] = []
    chunk_map: list[tuple[str, int]] = []
    have_all_raw = bool(npz_files)
    have_all_frame_idx = bool(npz_files)
    intr_ok = True
    for path in npz_files:
        try:
            with np.load(path, allow_pickle=False) as data:
                keys = list(data.files)
                pose_key = next((k for k in TEACHER_POSE_KEYS if k in keys), None)
                if pose_key is None:
                    result["errors"].append(f"{path.name}: no pose key in {keys}")
                    continue
                result["pose_key"] = result["pose_key"] or pose_key
                p_raw = np.asarray(data[pose_key])
                if p_raw.ndim == 2:
                    p_raw = p_raw[None]
                if p_raw.shape[-2:] == (3, 4):
                    bottom = np.broadcast_to(
                        np.array([0.0, 0.0, 0.0, 1.0], dtype=p_raw.dtype), (p_raw.shape[0], 1, 4)
                    )
                    p_raw = np.concatenate([p_raw, bottom], axis=1)
                if p_raw.shape[-2:] != (4, 4):
                    result["errors"].append(f"{path.name}: unsupported pose shape {p_raw.shape}")
                    continue
                n = int(p_raw.shape[0])
                poses_list.append(p_raw.astype(np.float64))
                chunk_map.extend((str(path), i) for i in range(n))
                intr_key = next((k for k in TEACHER_INTR_KEYS if k in keys), None)
                if intr_key is not None:
                    intr = np.asarray(data[intr_key], dtype=np.float64)
                    if intr.ndim == 2:
                        intr = intr[None]
                    if intr.shape[-2:] == (3, 3):
                        k4 = np.stack(
                            [
                                intr[:, 0, 0],
                                intr[:, 1, 1],
                                intr[:, 0, 2],
                                intr[:, 1, 2],
                            ],
                            axis=-1,
                        )
                    elif intr.shape[-1] == 4:
                        k4 = intr
                    else:
                        result["errors"].append(
                            f"{path.name}: unsupported intrinsics shape {intr.shape}"
                        )
                        k4 = None
                    if k4 is not None:
                        if len(k4) == 1 and n > 1:
                            k4 = np.repeat(k4, n, axis=0)
                        if len(k4) != n:
                            result["errors"].append(
                                f"{path.name}: intrinsics count {len(k4)} != frames {n}"
                            )
                            intr_ok = False
                        else:
                            intr_list.append(k4)
                    else:
                        intr_ok = False
                else:
                    intr_ok = False

                if "raw_indices" in keys:
                    raw_list.append(np.asarray(data["raw_indices"]).reshape(-1))
                else:
                    have_all_raw = False
                if "frame_indices" in keys:
                    frame_idx_list.append(np.asarray(data["frame_indices"]).reshape(-1))
                else:
                    have_all_frame_idx = False
        except Exception as exc:
            result["errors"].append(f"{path.name}: {type(exc).__name__}: {exc}")

    if poses_list:
        result["poses"] = np.concatenate(poses_list, axis=0)
    if intr_ok and intr_list and poses_list:
        cand_intr = np.concatenate(intr_list, axis=0)
        total_pose_frames = int(sum(len(a) for a in poses_list))
        if len(cand_intr) == total_pose_frames:
            result["intrinsics"] = cand_intr
        else:
            result["errors"].append(
                f"intrinsics count {len(cand_intr)} != teacher pose frames {total_pose_frames}"
            )
    if have_all_raw and raw_list:
        result["raw_indices"] = np.concatenate(raw_list, axis=0)
    if have_all_frame_idx and frame_idx_list:
        result["frame_indices"] = np.concatenate(frame_idx_list, axis=0)
    result["chunk_map"] = chunk_map
    return result


def teacher_depth_samples(
    teacher: dict[str, Any], sample_idx: Iterable[int]
) -> dict[int, tuple[np.ndarray | None, np.ndarray | None]]:
    """Load teacher depth/conf only for sampled global frames (grouped by chunk)."""
    chunk_map = teacher.get("chunk_map") or []
    by_chunk: dict[str, list[tuple[int, int]]] = {}
    for gi in sample_idx:
        gi = int(gi)
        if gi < 0 or gi >= len(chunk_map):
            continue
        path, li = chunk_map[gi]
        by_chunk.setdefault(path, []).append((gi, li))
    out: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
    for path, pairs in by_chunk.items():
        try:
            with np.load(path, allow_pickle=False) as data:
                keys = data.files
                depth = np.asarray(data["depth"], dtype=np.float64) if "depth" in keys else None
                conf = (
                    np.asarray(data["depth_conf"], dtype=np.float64)
                    if "depth_conf" in keys
                    else None
                )
        except Exception:
            continue
        if depth is not None:
            while depth.ndim > 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if depth.ndim == 2:
                depth = depth[None]
        if conf is not None:
            while conf.ndim > 3 and conf.shape[-1] == 1:
                conf = conf[..., 0]
            if conf.ndim == 2:
                conf = conf[None]
        for gi, li in pairs:
            dval = depth[li] if depth is not None and li < len(depth) else None
            cval = conf[li] if conf is not None and li < len(conf) else None
            out[gi] = (dval, cval)
    return out


# ---------------------------------------------------------------------------
# shard loader
# ---------------------------------------------------------------------------


def load_shard(path: Path, *, need_depth: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exists": path.is_file(),
        "path": str(path),
        "header": {},
        "keys": [],
        "poses": None,
        "intrinsics": None,
        "depth": None,
        "depth_conf": None,
        "scale_valid": None,
        "teacher_meta": {},
        "teacher_meta_raw": None,
        "images_shape": None,
        "errors": [],
    }
    if not result["exists"]:
        return result
    result["header"] = npz_header_info(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)
            result["keys"] = keys
            if "pose_c2w_metric" in keys:
                result["poses"] = np.asarray(data["pose_c2w_metric"], dtype=np.float64)
            if "intrinsics" in keys:
                result["intrinsics"] = np.asarray(data["intrinsics"], dtype=np.float64)
            if "scale_valid" in keys:
                result["scale_valid"] = bool(np.asarray(data["scale_valid"]).reshape(-1)[0])
            if "teacher_meta_json" in keys:
                result["teacher_meta_raw"] = data["teacher_meta_json"]
                result["teacher_meta"] = decode_teacher_meta(data["teacher_meta_json"])
            if "images" in keys:
                result["images_shape"] = list(data["images"].shape)
            if need_depth and "depth_metric" in keys:
                result["depth"] = np.asarray(data["depth_metric"], dtype=np.float64)
            if need_depth and "depth_conf" in keys:
                result["depth_conf"] = np.asarray(data["depth_conf"], dtype=np.float64)
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


def shard_schema_checks(shard: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    header = shard.get("header", {})
    keys = list(shard.get("keys", []))
    if "__error__" in header:
        checks.append(
            make_check(
                "format.shard_zip",
                "shard npz zip readable",
                "format",
                "转 shard",
                "FAIL",
                message=header["__error__"].get("error", "unreadable npz"),
            )
        )
        return checks, {}

    expected = {
        "images": ("uint8", 0),
        "intrinsics": ("float32", 0),
        "pose_c2w_metric": ("float32", 0),
        "depth_metric": ("float16", 0),
        "depth_conf": ("float16", 0),
        "scale_valid": ("bool", 0),
        "teacher_meta_json": ("str", 0),
    }
    missing = [k for k in TRAINING_SHARD_KEYS if k not in keys]
    shape = {k: header.get(k, {}).get("shape") for k in keys}
    dtype = {k: header.get(k, {}).get("dtype") for k in keys}
    problems: list[str] = []
    if missing:
        problems.append(f"missing training keys: {missing}")

    def _dtype_kind(dt: str | None) -> str:
        if not dt:
            return "?"
        if dt.startswith("uint8") or dt == "uint8":
            return "uint8"
        if dt in {"float32", "<f4", ">f4"}:
            return "float32"
        if dt in {"float16", "<f2", ">f2"}:
            return "float16"
        if dt in {"bool"}:
            return "bool"
        if dt.startswith("<U") or dt.startswith(">U") or dt.startswith("S") or dt == "str":
            return "str"
        return dt

    dtype_problems: list[str] = []
    for k in TRAINING_SHARD_KEYS + ("scale_valid", "teacher_meta_json"):
        if k not in keys or k == "teacher_meta_json":
            continue
        want = expected[k][0]
        got = _dtype_kind(dtype.get(k))
        if got != want:
            dtype_problems.append(f"{k}: dtype {dtype.get(k)!r} != {want}")
    if "teacher_meta_json" in keys:
        got = _dtype_kind(dtype.get("teacher_meta_json"))
        if got not in {"str"}:
            dtype_problems.append(f"teacher_meta_json: dtype {dtype.get('teacher_meta_json')!r} not string")
    if "teacher_special" in keys:
        ts_shape = shape.get("teacher_special") or []
        if len(ts_shape) != 3 or ts_shape[1:] != [6, 2048] or _dtype_kind(dtype.get("teacher_special")) != "float16":
            dtype_problems.append(f"teacher_special unexpected shape/dtype {ts_shape}/{dtype.get('teacher_special')}")
    if dtype_problems:
        problems.extend(dtype_problems)

    # shape consistency
    s_candidates = {}
    for k in ("images", "intrinsics", "pose_c2w_metric", "depth_metric", "depth_conf"):
        sh = shape.get(k)
        if sh:
            s_candidates[k] = int(sh[0])
    if len(set(s_candidates.values())) > 1:
        problems.append(f"frame count mismatch across keys: {s_candidates}")
    if shape.get("images") and len(shape["images"]) == 4:
        h, w = int(shape["images"][1]), int(shape["images"][2])
        for k in ("depth_metric", "depth_conf"):
            dsh = shape.get(k)
            if dsh and len(dsh) == 3:
                if dsh[1:] != [h // 4, w // 4]:
                    problems.append(f"{k} shape {dsh[1:]} != expected [{h // 4}, {w // 4}]")
    for k in ("intrinsics",):
        sh = shape.get(k)
        if sh and len(sh) != 2:
            problems.append(f"{k} shape {sh} should be [S,4]")
    for k in ("pose_c2w_metric",):
        sh = shape.get(k)
        if sh and (len(sh) != 3 or sh[1:] != [4, 4]):
            problems.append(f"{k} shape {sh} should be [S,4,4]")
    for k in ("scale_valid", "teacher_meta_json"):
        sh = shape.get(k)
        if sh is not None and len(sh) != 0:
            problems.append(f"{k} should be scalar, got shape {sh}")

    metrics = {
        "keys": keys,
        "shapes": shape,
        "dtypes": dtype,
        "frames": next(iter(set(s_candidates.values())), None),
        "missing_keys": missing,
    }
    checks.append(
        make_check(
            "format.shard_schema",
            "shard npz keys / dtypes / shapes",
            "format",
            "转 shard",
            "FAIL" if problems else "PASS",
            tolerance={"schema": "exact keys+dtypes+shapes"},
            metrics=metrics,
            message="; ".join(problems) if problems else "all required keys present with expected dtypes",
        )
    )
    return checks, metrics


# ---------------------------------------------------------------------------
# teacher <-> shard numeric checks
# ---------------------------------------------------------------------------


def _compare_intrinsics(
    shard_intr: np.ndarray,
    teacher_intr: np.ndarray,
    idx: np.ndarray,
    issues: IssueSink,
) -> tuple[dict[str, Any], list[tuple[int, float]]]:
    if shard_intr is None or teacher_intr is None or len(idx) == 0:
        return {"n": 0}, []
    n = min(len(shard_intr), len(teacher_intr))
    valid_idx = idx[idx < n]
    if len(valid_idx) == 0:
        return {"n": 0}, []
    a = shard_intr[valid_idx]
    b = teacher_intr[valid_idx]
    diff = np.abs(a - b)
    tol = TOL["intr_atol"] + TOL["intr_rtol"] * np.maximum(np.abs(a), np.abs(b))
    ratio = (diff / tol).max(axis=1)
    bad = np.where(ratio > 1.0)[0]
    bad_records: list[tuple[int, float]] = []
    names = ("fx", "fy", "cx", "cy")
    for local in bad[: min(len(bad), 50)]:
        fi = int(valid_idx[local])
        comp = int(np.argmax(diff[local] / tol[local]))
        bad_records.append((fi, float(diff[local, comp])))
        issues.add(
            fi,
            f"intrinsics.{names[comp]}",
            expected=float(b[local, comp]),
            actual=float(a[local, comp]),
            abs_diff=float(diff[local, comp]),
            tolerance=float(tol[local, comp]),
            stage="转 shard",
            check_id="num.intrinsics_teacher_vs_shard",
        )
    metrics = {
        **_abs_stats(diff),
        "max_rel_to_tol": float(ratio.max()) if len(ratio) else 0.0,
        "n_bad_frames": int(len(bad)),
    }
    return metrics, bad_records


def compare_teacher_shard(
    seq_id: str,
    teacher: dict[str, Any],
    shard: dict[str, Any],
    sample_spec: dict[str, Any],
    issues: IssueSink,
    *,
    frames_info: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    conv: dict[str, Any] = {}
    t_poses_raw = teacher.get("poses")
    s_poses_raw = shard.get("poses")
    if t_poses_raw is None or s_poses_raw is None:
        checks.append(
            make_check(
                "num.teacher_shard_inputs",
                "teacher -> shard pose comparison",
                "numeric",
                "转 shard",
                "SKIP",
                message="teacher poses or shard pose_c2w_metric unavailable",
            )
        )
        return checks, conv

    t_poses, t_layout = normalize_pose_batch(t_poses_raw)
    s_poses, s_layout = normalize_pose_batch(s_poses_raw)
    conv["teacher_layout"] = t_layout
    conv["shard_layout"] = s_layout

    # sanity checks
    t_sanity = pose_array_sanity(t_poses, "teacher poses_c2w")
    s_sanity = pose_array_sanity(s_poses, "shard pose_c2w_metric")
    checks.append(pose_array_sanity_check(t_sanity, "conv.teacher_pose_sanity", "教师推理"))
    checks.append(pose_array_sanity_check(s_sanity, "conv.shard_pose_sanity", "转 shard"))
    conv["teacher_sanity"] = t_sanity
    conv["shard_sanity"] = s_sanity
    if t_layout.get("transposed_detected") or s_layout.get("transposed_detected"):
        checks.append(
            make_check(
                "conv.pose_layout",
                "homogeneous transform layout is row-major 4x4",
                "convention",
                "转 shard",
                "FAIL",
                metrics={"teacher_layout": t_layout, "shard_layout": s_layout},
                message="transposed homogeneous layout detected (canonical is [N,4,4] with bottom row [0,0,0,1])",
            )
        )

    n_common = min(len(t_poses), len(s_poses))
    idx = sample_indices(n_common, sample_spec)
    conv["n_sampled"] = int(len(idx))
    if n_common == 0:
        checks.append(
            make_check(
                "num.teacher_shard_inputs",
                "teacher -> shard pose comparison",
                "numeric",
                "转 shard",
                "FAIL",
                message="empty pose array",
            )
        )
        return checks, conv

    # --- probe direction/rotation mapping instead of assuming c2w -----------------
    manifest = teacher.get("manifest") or {}
    declared_conv = str(manifest.get("pose_convention", "") or "").strip().upper()
    if declared_conv == "C2W":
        expected_mapping = "identity"
    elif declared_conv == "W2C":
        expected_mapping = "inverse"
    else:
        expected_mapping = "identity"
    conv["teacher_manifest_pose_convention"] = declared_conv or None
    conv["expected_teacher_to_shard_mapping"] = expected_mapping

    candidates = transform_pose_candidates(t_poses)
    cand_stats: dict[str, dict[str, Any]] = {}
    cand_scores: dict[str, float] = {}
    ref_norm = float(np.linalg.norm(s_poses[idx, :3, 3], axis=-1).max()) if len(idx) else 0.0
    for name, arr in candidates.items():
        if not np.isfinite(arr).all():
            cand_stats[name] = {"n": 0, "error": "non-finite"}
            cand_scores[name] = float("inf")
            continue
        st = compare_pose_batches(s_poses, arr, idx, fit_scale=True)
        cand_stats[name] = st
        cand_norm = float(np.linalg.norm(arr[idx, :3, 3], axis=-1).max()) if len(idx) else 0.0
        cand_scores[name] = _candidate_score(st, ref_norm, cand_norm)
    detected_mapping = min(cand_scores, key=cand_scores.get)
    sorted_scores = sorted(cand_scores.items(), key=lambda kv: kv[1])
    ambiguous = (
        len(sorted_scores) >= 2
        and math.isfinite(sorted_scores[0][1])
        and sorted_scores[1][1] <= max(sorted_scores[0][1] * 2.0, 1e-6)
        and sorted_scores[0][0] != sorted_scores[1][0]
    )
    conv["detected_teacher_to_shard_mapping"] = detected_mapping
    conv["mapping_scores"] = {
        k: {
            "score": float(v),
            "max_angle_deg": cand_stats[k].get("rotation", {}).get("max_angle_deg"),
            "mean_l2": cand_stats[k].get("translation", {}).get("mean_l2"),
            "scale_est": cand_stats[k].get("scale_est"),
        }
        for k, v in cand_scores.items()
    }
    conv["mapping_ambiguous"] = bool(ambiguous)

    mapping_ok = detected_mapping == expected_mapping
    checks.append(
        make_check(
            "conv.teacher_shard_pose_mapping",
            "teacher -> shard pose direction / rotation convention probe",
            "convention",
            "转 shard",
            "PASS" if mapping_ok else "FAIL",
            tolerance={"expected_mapping": expected_mapping},
            metrics={
                "declared_pose_convention": declared_conv or None,
                "expected_mapping": expected_mapping,
                "detected_mapping": detected_mapping,
                "ambiguous": bool(ambiguous),
                "scores": conv["mapping_scores"],
            },
            message=(
                f"detected={detected_mapping}, expected={expected_mapping} (manifest={declared_conv or 'missing'})"
                + ("; close runner-up — inspect mapping_scores" if ambiguous else "")
            ),
        )
    )
    if not mapping_ok:
        issues.add(
            None,
            "pose_c2w_metric.pose_convention",
            expected=expected_mapping,
            actual=detected_mapping,
            stage="转 shard",
            check_id="conv.teacher_shard_pose_mapping",
            detail=(
                "candidate mappings: identity=c2w as-is, inverse=inv(teacher), "
                "rot_transpose=R^T only, incremental=cumulative per-frame poses"
            ),
        )

    stats = cand_stats.get(expected_mapping) or cand_stats[detected_mapping]
    best_stats = cand_stats[detected_mapping]
    conv["pose_comparison_expected_mapping"] = {
        "mapping": expected_mapping,
        "scale_est": stats.get("scale_est"),
        "rotation": {k: v for k, v in stats.get("rotation", {}).items() if not k.startswith("per_frame")},
        "translation": {
            k: v
            for k, v in stats.get("translation", {}).items()
            if not k.startswith("per_frame") and k != "per_frame_resid"
        },
        "matrix": stats.get("matrix"),
    }
    conv["pose_comparison_best_mapping"] = {
        "mapping": detected_mapping,
        "scale_est": best_stats.get("scale_est"),
        "rotation": {
            k: v for k, v in best_stats.get("rotation", {}).items() if not k.startswith("per_frame")
        },
        "translation": {
            k: v
            for k, v in best_stats.get("translation", {}).items()
            if not k.startswith("per_frame") and k != "per_frame_resid"
        },
    }

    # rotation check (expected mapping)
    has_stats = bool(stats.get("n", 0))
    rot = stats.get("rotation", {})
    rot_bad_frames = np.where(rot.get("per_frame_ratio", np.zeros(0)) > 1.0)[0] if has_stats else np.zeros(0)
    rot_status = (
        "PASS"
        if has_stats
        and rot.get("max_abs_elem", 0.0) <= TOL["rot_elem_atol"]
        and rot.get("max_angle_deg", 0.0) <= TOL["rot_angle_deg"]
        else "FAIL"
    )
    checks.append(
        make_check(
            "num.pose_rotation_teacher_vs_shard",
            "teacher vs shard rotation matrices (per-frame)",
            "numeric",
            "转 shard",
            rot_status,
            tolerance={"max_abs_elem": TOL["rot_elem_atol"], "max_angle_deg": TOL["rot_angle_deg"]},
            metrics={
                "n_sampled": int(stats.get("n", 0)),
                "mapping": expected_mapping,
                "max_abs_diff": rot.get("max_abs_elem"),
                "mean_abs_diff": rot.get("mean_abs_elem"),
                "rmse": rot.get("rmse_elem"),
                "max_angle_deg": rot.get("max_angle_deg"),
                "mean_angle_deg": rot.get("mean_angle_deg"),
                "n_bad_frames": int(len(rot_bad_frames)),
            },
            message=(
                f"max_abs={rot.get('max_abs_elem', 0.0):.3g}, max_angle={rot.get('max_angle_deg', 0.0):.3g} deg"
            ),
        )
    )
    R_ref = s_poses[idx, :3, :3]
    R_cand = candidates[expected_mapping][idx, :3, :3] if expected_mapping in candidates else t_poses[idx, :3, :3]
    elem_bad = np.abs(R_ref - R_cand).reshape(len(idx), -1)
    for local in (rot_bad_frames if len(rot_bad_frames) else np.array([], dtype=int))[:50]:
        local = int(local)
        fi = int(idx[local])
        worst = int(np.argmax(elem_bad[local]))
        rr, cc = divmod(worst, 3)
        issues.add(
            fi,
            f"pose_c2w_metric.R[{rr},{cc}]",
            expected=float(R_cand[local, rr, cc]),
            actual=float(R_ref[local, rr, cc]),
            abs_diff=float(elem_bad[local, worst]),
            tolerance=TOL["rot_elem_atol"],
            stage="转 shard",
            check_id="num.pose_rotation_teacher_vs_shard",
        )

    # translation check (expected mapping), allowing one global isotropic scale
    trans = stats.get("translation", {})
    scale_est = float(stats.get("scale_est", 1.0) or 1.0)
    trans_bad_frames = (
        np.where(trans.get("per_frame_ratio", np.zeros(0)) > 1.0)[0] if stats.get("n") else np.zeros(0)
    )
    rot_ok = rot_status == "PASS"
    scale_isotropy_ok = True
    if stats.get("scale_anisotropy_rel") is not None:
        scale_isotropy_ok = float(stats["scale_anisotropy_rel"]) <= TOL["scale_anisotropy_atol"]
    scale_identifiable = bool(stats.get("scale_identifiable", True))
    scale_positive = (not scale_identifiable) or (
        bool(stats.get("scale_fit_ok", False)) and scale_est > 0
    )
    trans_ok = (
        trans.get("max_abs_diff", 0.0) == 0.0
        or bool(np.all(trans.get("per_frame_ratio", np.ones(1)) <= 1.0))
    )
    trans_status = (
        "PASS" if (has_stats and trans_ok and rot_ok and scale_isotropy_ok and scale_positive) else "FAIL"
    )
    checks.append(
        make_check(
            "num.pose_translation_teacher_vs_shard",
            "teacher vs shard translations after fitted isotropic scale (per-frame)",
            "numeric",
            "转 shard",
            trans_status,
            tolerance={
                "atol_m": TOL["trans_atol"],
                "rtol": TOL["trans_rtol"],
                "scale_anisotropy_rel": TOL["scale_anisotropy_atol"],
            },
            metrics={
                "n_sampled": int(stats.get("n", 0)),
                "mapping": expected_mapping,
                "scale_est": scale_est,
                "scale_axis_est": stats.get("scale_axis"),
                "scale_anisotropy_rel": stats.get("scale_anisotropy_rel"),
                "scale_ratio_stats": stats.get("scale_ratio_stats"),
                "max_abs_diff": trans.get("max_abs_diff"),
                "mean_abs_diff": trans.get("mean_abs_diff"),
                "rmse": trans.get("rmse"),
                "max_l2": trans.get("max_l2"),
                "mean_l2": trans.get("mean_l2"),
                "n_bad_frames": int(len(trans_bad_frames)),
            },
            message=(
                f"scale={scale_est:.6g}, max_abs={trans.get('max_abs_diff', 0.0):.3g} m, "
                f"max_l2={trans.get('max_l2', 0.0):.3g} m"
            ),
        )
    )
    if stats.get("n"):
        t_ref = s_poses[idx, :3, 3]
        t_scaled = trans.get("scaled_cand_t")
        if t_scaled is not None:
            for local in trans_bad_frames[:50]:
                local = int(local)
                fi = int(idx[local])
                resid = trans["per_frame_resid"][local]
                comp = int(np.argmax(np.abs(resid)))
                tol_comp = TOL["trans_atol"] + TOL["trans_rtol"] * max(
                    abs(t_scaled[local, comp]), abs(t_ref[local, comp])
                )
                issues.add(
                    fi,
                    f"pose_c2w_metric.translation.{('xyz')[comp]}",
                    expected=float(t_scaled[local, comp]),
                    actual=float(t_ref[local, comp]),
                    abs_diff=float(abs(resid[comp])),
                    tolerance=float(tol_comp),
                    stage="转 shard",
                    check_id="num.pose_translation_teacher_vs_shard",
                    detail=f"fitted scale={scale_est:.9g}",
                )

    # matrix-level summary check
    check_status = "PASS" if (rot_status == "PASS" and trans_status == "PASS") else "FAIL"
    checks.append(
        make_check(
            "num.pose_matrix_teacher_vs_shard",
            "complete [4,4] pose matrix elementwise error (per-frame)",
            "numeric",
            "转 shard",
            check_status,
            tolerance={
                "rot_elem_atol": TOL["rot_elem_atol"],
                "trans_atol": TOL["trans_atol"],
                "trans_rtol": TOL["trans_rtol"],
            },
            metrics={
                "n_sampled": int(stats.get("n", 0)),
                "max_abs_diff": stats.get("matrix", {}).get("max_abs_diff"),
                "mean_abs_diff": stats.get("matrix", {}).get("mean_abs_diff"),
                "rotation_max_abs": rot.get("max_abs_elem"),
                "rotation_mean_abs": rot.get("mean_abs_elem"),
                "translation_max_abs": trans.get("max_abs_diff"),
                "translation_mean_abs": trans.get("mean_abs_diff"),
                "translation_max_l2": trans.get("max_l2"),
                "translation_mean_l2": trans.get("mean_l2"),
            },
        )
    )

    # --- scale_valid consistency + depth scale agreement -----------------------
    scale_valid = shard.get("scale_valid")
    scale_problems: list[str] = []
    if scale_valid is False and scale_identifiable and abs(scale_est - 1.0) > TOL["scale_rel_atol"]:
        scale_problems.append(
            f"scale_valid=False but fitted translation scale={scale_est:.9g} (expected 1.0)"
        )
    if scale_valid is True and not scale_positive:
        scale_problems.append(f"scale_valid=True but fitted scale is non-positive ({scale_est})")
    if shard.get("teacher_meta"):
        expected_meta = _teacher_meta_from_manifest(manifest) if manifest else {}
        if expected_meta:
            diffs: dict[str, Any] = {}
            for key in sorted(set(expected_meta) | set(shard["teacher_meta"])):
                exp_present = key in expected_meta
                got_present = key in shard["teacher_meta"]
                if exp_present != got_present or expected_meta.get(key) != shard["teacher_meta"].get(key):
                    diffs[key] = {"manifest": expected_meta.get(key), "shard": shard["teacher_meta"].get(key)}
            checks.append(
                make_check(
                    "conv.teacher_meta_provenance",
                    "shard teacher_meta_json matches teacher manifest subset",
                    "convention",
                    "转 shard",
                    "FAIL" if diffs else "PASS",
                    metrics={"diffs": diffs, "shard_meta": shard["teacher_meta"], "manifest_meta": expected_meta},
                    message="teacher provenance mismatch" if diffs else "keyframe policy / persistent count / hash match",
                )
            )
        else:
            checks.append(
                make_check(
                    "conv.teacher_meta_provenance",
                    "shard teacher_meta_json matches teacher manifest subset",
                    "convention",
                    "转 shard",
                    "SKIP",
                    message="teacher manifest missing or empty; cannot compare provenance",
                )
            )
    else:
        checks.append(
            make_check(
                "conv.teacher_meta_provenance",
                "shard teacher_meta_json matches teacher manifest subset",
                "convention",
                "转 shard",
                "WARN",
                message="shard has no teacher_meta_json (old shard or non-teacher GT shard)",
            )
        )

    depth_check, depth_conv = _compare_teacher_shard_depth(
        teacher, shard, idx, scale_est, issues
    )
    checks.extend(depth_check)
    conv.update(depth_conv)
    if depth_conv.get("depth_scale_rel_err") is not None:
        rel = depth_conv["depth_scale_rel_err"]
        if rel > TOL["depth_scale_rel_atol"]:
            scale_problems.append(
                f"pose scale {scale_est:.9g} vs depth median ratio {depth_conv.get('depth_scale_median'):.9g} "
                f"(rel err {rel:.3g})"
            )
    checks.append(
        make_check(
            "conv.scale_consistency",
            "scale_valid + isotropic scale + depth/pose scale agreement",
            "convention",
            "转 shard",
            "FAIL" if scale_problems else "PASS",
            tolerance={
                "scale_valid_false_requires_s": 1.0,
                "scale_anisotropy_rel": TOL["scale_anisotropy_atol"],
                "depth_scale_rel": TOL["depth_scale_rel_atol"],
            },
            metrics={
                "scale_valid": scale_valid,
                "scale_est": scale_est,
                "scale_identifiable": scale_identifiable,
                "scale_axis": stats.get("scale_axis"),
                "scale_anisotropy_rel": stats.get("scale_anisotropy_rel"),
                "depth_scale_median": depth_conv.get("depth_scale_median"),
                "depth_scale_rel_err": depth_conv.get("depth_scale_rel_err"),
            },
            message="; ".join(scale_problems) if scale_problems else "scale is uniform, finite and consistent with depth",
        )
    )

    # --- frame offset diagnostic (best integer lag) ----------------------------
    offset = _probe_frame_offset(s_poses, t_poses, idx)
    conv["frame_offset_probe"] = offset
    checks.append(
        make_check(
            "num.frame_offset_probe",
            "integer frame-offset probe (diagnostic)",
            "numeric",
            "抽帧/教师推理",
            "PASS" if offset.get("best_lag") == 0 else ("WARN" if offset.get("improves") else "PASS"),
            metrics=offset,
            message=(
                f"best_lag={offset.get('best_lag')}: "
                + ("no shift improves residual" if not offset.get("improves") else "a frame shift improves residual")
            ),
        )
    )
    if offset.get("improves"):
        issues.add(
            None,
            "sequence.frame_offset",
            expected=0,
            actual=offset.get("best_lag"),
            stage="抽帧",
            check_id="num.frame_offset_probe",
            severity="WARN",
        )

    # --- intrinsics ------------------------------------------------------------
    intr_metrics, _ = _compare_intrinsics(
        shard.get("intrinsics"), teacher.get("intrinsics"), idx, issues
    )
    intr_status = "SKIP"
    if intr_metrics.get("n", 0) > 0:
        intr_status = "PASS" if intr_metrics.get("max_rel_to_tol", 0.0) <= 1.0 else "FAIL"
    checks.append(
        make_check(
            "num.intrinsics_teacher_vs_shard",
            "teacher (3x3) vs shard intrinsics [fx,fy,cx,cy] (pixels)",
            "numeric",
            "转 shard",
            intr_status,
            tolerance={"atol_px": TOL["intr_atol"], "rtol": TOL["intr_rtol"]},
            metrics=intr_metrics,
        )
    )

    return checks, conv


def _compare_teacher_shard_depth(
    teacher: dict[str, Any],
    shard: dict[str, Any],
    idx: np.ndarray,
    scale_est: float,
    issues: IssueSink,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    conv: dict[str, Any] = {}
    shard_depth = shard.get("depth")
    shard_conf = shard.get("depth_conf")
    if shard_depth is None or len(idx) == 0:
        checks.append(
            make_check(
                "num.depth_teacher_vs_shard",
                "teacher depth -> shard depth_metric (sampled)",
                "numeric",
                "转 shard",
                "SKIP",
                message="shard depth_metric unavailable",
            )
        )
        return checks, conv
    try:
        import cv2
    except Exception:
        checks.append(
            make_check(
                "num.depth_teacher_vs_shard",
                "teacher depth -> shard depth_metric (sampled)",
                "numeric",
                "转 shard",
                "SKIP",
                message="opencv not available for nearest-neighbour downsampling",
            )
        )
        return checks, conv

    samples = teacher_depth_samples(teacher, idx.tolist())
    h4, w4 = int(shard_depth.shape[1]), int(shard_depth.shape[2])
    t_depths: list[np.ndarray] = []
    t_confs: list[np.ndarray] = []
    s_depths: list[np.ndarray] = []
    s_confs: list[np.ndarray] = []
    ratios: list[float] = []
    used_idx: list[int] = []
    for local, gi in enumerate(idx):
        gi = int(gi)
        pair = samples.get(gi)
        if pair is None or pair[0] is None:
            continue
        td, tc = pair
        td = np.asarray(td, dtype=np.float64)
        while td.ndim > 2 and td.shape[-1] == 1:
            td = td[..., 0]
        if td.ndim != 2:
            continue
        td_raw_small = cv2.resize(
            td.astype(np.float32), (w4, h4), interpolation=cv2.INTER_NEAREST
        ).astype(np.float64)
        td_small = td_raw_small * scale_est
        sd = np.asarray(shard_depth[gi], dtype=np.float64)
        if sd.shape != td_small.shape:
            issues.add(
                gi,
                "depth_metric.shape",
                expected=list(td_small.shape),
                actual=list(sd.shape),
                stage="转 shard",
                check_id="num.depth_teacher_vs_shard",
            )
            continue
        t_depths.append(td_small.astype(np.float64))
        s_depths.append(sd)
        if tc is not None:
            tc = np.asarray(tc, dtype=np.float64)
            while tc.ndim > 2 and tc.shape[-1] == 1:
                tc = tc[..., 0]
            if tc.ndim == 2:
                tc_small = cv2.resize(tc.astype(np.float32), (w4, h4), interpolation=cv2.INTER_NEAREST)
                if shard_conf is not None:
                    t_confs.append(tc_small.astype(np.float64))
                    s_confs.append(np.asarray(shard_conf[gi], dtype=np.float64))
        valid_raw = (
            np.isfinite(td_raw_small)
            & np.isfinite(sd)
            & (td_raw_small > 1e-6)
            & (sd > 1e-6)
        )
        if np.any(valid_raw):
            # shard depth is scale * raw teacher depth; median ratio estimates scale
            r = float(np.median(sd[valid_raw] / td_raw_small[valid_raw]))
            if math.isfinite(r) and r > 0:
                ratios.append(r)
        used_idx.append(gi)

    if not t_depths:
        checks.append(
            make_check(
                "num.depth_teacher_vs_shard",
                "teacher depth -> shard depth_metric (sampled)",
                "numeric",
                "转 shard",
                "SKIP",
                message="no matching teacher depth samples found (depth disabled or chunks missing)",
            )
        )
        return checks, conv

    td_arr = np.stack(t_depths)
    sd_arr = np.stack(s_depths)
    diff = np.abs(sd_arr - td_arr)
    tol_elem = TOL["depth_atol"] + TOL["depth_rtol"] * np.maximum(np.abs(td_arr), np.abs(sd_arr))
    bad = diff > tol_elem
    n_bad = int(bad.sum())
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    depth_scale_median = float(np.median(ratios)) if ratios else None
    depth_scale_rel = (
        abs(depth_scale_median - scale_est) / max(abs(scale_est), 1e-12)
        if depth_scale_median is not None
        else None
    )
    conv["depth_scale_median"] = depth_scale_median
    conv["depth_scale_rel_err"] = depth_scale_rel
    depth_status = (
        "PASS"
        if n_bad == 0 and (depth_scale_rel is None or depth_scale_rel <= TOL["depth_scale_rel_atol"])
        else "FAIL"
    )
    checks.append(
        make_check(
            "num.depth_teacher_vs_shard",
            "teacher depth (x scale, /4 nearest, f16) vs shard depth_metric",
            "numeric",
            "转 shard",
            depth_status,
            tolerance={
                "atol": TOL["depth_atol"],
                "rtol": TOL["depth_rtol"],
                "scale_rel": TOL["depth_scale_rel_atol"],
            },
            metrics={
                "n_sampled_frames": int(len(used_idx)),
                "n_bad_elements": n_bad,
                "max_abs_diff": max_diff,
                "mean_abs_diff": mean_diff,
                "depth_scale_median": depth_scale_median,
                "pose_scale_est": scale_est,
                "depth_scale_rel_err": depth_scale_rel,
            },
            message=f"sampled frames={len(used_idx)}, max_diff={max_diff:.3g}, median ratio={depth_scale_median}",
        )
    )
    if n_bad:
        # Locate worst sampled frames (cap)
        frame_bad = bad.reshape(len(used_idx), -1).any(axis=1)
        for local in np.where(frame_bad)[0][:30]:
            local = int(local)
            fi = int(used_idx[local])
            frame_diff = diff[local]
            worst = int(np.argmax(frame_diff))
            issues.add(
                fi,
                "depth_metric",
                expected=float(td_arr[local].reshape(-1)[worst]),
                actual=float(sd_arr[local].reshape(-1)[worst]),
                abs_diff=float(frame_diff.max()),
                tolerance=float(tol_elem[local].max()),
                stage="转 shard",
                check_id="num.depth_teacher_vs_shard",
            )

    if t_confs and s_confs:
        tc_arr = np.stack(t_confs)
        sc_arr = np.stack(s_confs)
        cdiff = np.abs(sc_arr - tc_arr)
        ctol = TOL["depth_atol"] + TOL["depth_rtol"] * np.maximum(np.abs(tc_arr), np.abs(sc_arr))
        cbad = cdiff > ctol
        checks.append(
            make_check(
                "num.conf_teacher_vs_shard",
                "teacher depth_conf (/4 nearest, f16) vs shard depth_conf",
                "numeric",
                "转 shard",
                "PASS" if not cbad.any() else "FAIL",
                tolerance={"atol": TOL["depth_atol"], "rtol": TOL["depth_rtol"]},
                metrics={
                    "n_sampled_frames": int(len(t_confs)),
                    "n_bad_elements": int(cbad.sum()),
                    "max_abs_diff": float(cdiff.max()),
                    "mean_abs_diff": float(cdiff.mean()),
                },
            )
        )
    else:
        checks.append(
            make_check(
                "num.conf_teacher_vs_shard",
                "teacher depth_conf (/4 nearest, f16) vs shard depth_conf",
                "numeric",
                "转 shard",
                "SKIP",
                message="teacher depth_conf missing in sampled chunks",
            )
        )
    return checks, conv


def _probe_frame_offset(shard_poses: np.ndarray, teacher_poses: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    """Check whether a small integer frame shift explains a pose mismatch."""
    if len(idx) == 0:
        return {"best_lag": 0, "improves": False, "n": 0}
    base = compare_pose_batches(shard_poses, teacher_poses, idx, fit_scale=True)
    base_err = base["translation"]["mean_l2"]
    base_rot = base["rotation"]["max_angle_deg"]
    best_lag = 0
    best_err = base_err
    best_rot = base_rot
    n_t = len(teacher_poses)
    n_s = len(shard_poses)
    for lag in range(-3, 4):
        if lag == 0:
            continue
        pairs_s = []
        pairs_t = []
        for gi in idx:
            ti = int(gi) + lag
            if 0 <= gi < n_s and 0 <= ti < n_t:
                pairs_s.append(int(gi))
                pairs_t.append(ti)
        if len(pairs_s) < max(4, len(idx) // 4):
            continue
        # compare same-index slices via direct gather
        s_sub = shard_poses[pairs_s]
        t_sub = teacher_poses[pairs_t]
        local_idx = np.arange(len(pairs_s))
        st = compare_pose_batches(s_sub, t_sub, local_idx, fit_scale=True)
        err = st["translation"]["mean_l2"]
        rot = st["rotation"]["max_angle_deg"]
        score = rot + 1000.0 * err / max(1.0, float(np.linalg.norm(s_sub[:, :3, 3], axis=-1).max()))
        base_score = base_rot + 1000.0 * base_err / max(
            1.0, float(np.linalg.norm(shard_poses[idx, :3, 3], axis=-1).max())
        )
        if score < base_score * 0.5 and err < best_err * 0.5:
            best_lag, best_err, best_rot = lag, err, rot
    improves = best_lag != 0 and best_err < base_err * 0.5
    return {
        "n": int(len(idx)),
        "lag0_mean_l2": float(base_err),
        "lag0_max_angle_deg": float(base_rot),
        "best_lag": int(best_lag),
        "best_mean_l2": float(best_err),
        "best_max_angle_deg": float(best_rot),
        "improves": bool(improves),
    }


# ---------------------------------------------------------------------------
# TUM / CSV readers
# ---------------------------------------------------------------------------


def read_tum_file(path: Path, wanted: set[int] | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exists": path.is_file(),
        "rows_total": 0,
        "malformed": [],
        "blank_lines": 0,
        "non_increasing_ts": 0,
        "duplicate_ts": 0,
        "ts_first": None,
        "ts_last": None,
        "dt_min": None,
        "dt_max": None,
        "rows": {},
    }
    if not result["exists"]:
        return result
    prev_ts: float | None = None
    dt_min: float | None = None
    dt_max: float | None = None
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                result["blank_lines"] += 1
                continue
            if line.startswith("#"):
                result["malformed"].append({"line": lineno, "reason": "comment line in TUM"})
                continue
            parts = line.split()
            idx = result["rows_total"]
            if len(parts) != 8:
                if len(result["malformed"]) < 20:
                    result["malformed"].append(
                        {"line": lineno, "reason": f"expected 8 columns, got {len(parts)}"}
                    )
                result["rows_total"] += 1
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                if len(result["malformed"]) < 20:
                    result["malformed"].append({"line": lineno, "reason": "non-numeric value"})
                result["rows_total"] += 1
                continue
            if not all(math.isfinite(v) for v in vals):
                if len(result["malformed"]) < 20:
                    result["malformed"].append({"line": lineno, "reason": "non-finite value"})
            ts = vals[0]
            if result["ts_first"] is None:
                result["ts_first"] = ts
            result["ts_last"] = ts
            if prev_ts is not None:
                dt = ts - prev_ts
                if dt < 0:
                    result["non_increasing_ts"] += 1
                elif dt == 0:
                    result["duplicate_ts"] += 1
                else:
                    dt_min = dt if dt_min is None else min(dt_min, dt)
                    dt_max = dt if dt_max is None else max(dt_max, dt)
            prev_ts = ts
            if wanted is None or idx in wanted:
                result["rows"][idx] = vals
            result["rows_total"] += 1
    result["dt_min"] = dt_min
    result["dt_max"] = dt_max
    return result


def read_csv_file(path: Path, wanted: set[int] | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exists": path.is_file(),
        "header": None,
        "header_ok": False,
        "rows_total": 0,
        "malformed": [],
        "frame_index_bad": 0,
        "rows": {},
    }
    if not result["exists"]:
        return result
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            result["malformed"].append({"line": 1, "reason": "empty CSV"})
            return result
        result["header"] = header
        result["header_ok"] = header == CSV_HEADER
        for lineno, row in enumerate(reader, start=2):
            if not row:
                continue
            idx = result["rows_total"]
            if len(row) != len(CSV_HEADER):
                if len(result["malformed"]) < 20:
                    result["malformed"].append(
                        {"line": lineno, "reason": f"expected {len(CSV_HEADER)} columns, got {len(row)}"}
                    )
                result["rows_total"] += 1
                continue
            try:
                frame = int(row[0])
                vals = [float(x) for x in row[1:]]
            except ValueError:
                if len(result["malformed"]) < 20:
                    result["malformed"].append({"line": lineno, "reason": "non-numeric value"})
                result["rows_total"] += 1
                continue
            if frame != idx:
                result["frame_index_bad"] += 1
            if not all(math.isfinite(v) for v in vals):
                if len(result["malformed"]) < 20:
                    result["malformed"].append({"line": lineno, "reason": "non-finite value"})
            if wanted is None or idx in wanted:
                result["rows"][idx] = [frame, *vals]
            result["rows_total"] += 1
    return result


def read_trajectory_npz(path: Path) -> dict[str, Any]:
    res: dict[str, Any] = {
        "exists": path.is_file(),
        "path": str(path),
        "header": npz_header_info(path) if path.is_file() else {},
        "keys": [],
        "poses": None,
        "timestamps": None,
        "path_length_m": None,
        "base_poses": None,
        "errors": [],
    }
    if not res["exists"]:
        return res
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)
            res["keys"] = keys
            if "pose_c2w_metric" in keys:
                res["poses"] = np.asarray(data["pose_c2w_metric"])
            if "timestamps" in keys:
                res["timestamps"] = np.asarray(data["timestamps"], dtype=np.float64)
            if "path_length_m" in keys:
                res["path_length_m"] = float(np.asarray(data["path_length_m"]).reshape(-1)[0])
            if "pose_base2world_metric" in keys:
                res["base_poses"] = np.asarray(data["pose_base2world_metric"])
    except Exception as exc:
        res["errors"].append(f"{type(exc).__name__}: {exc}")
    return res


# ---------------------------------------------------------------------------
# student trajectory checks
# ---------------------------------------------------------------------------


def _evaluate_se3(pred_poses: np.ndarray, gt_poses: np.ndarray) -> dict[str, float]:
    """Same math as scripts/eval_se3_metric.evaluate_se3_metric."""
    def align(poses: np.ndarray) -> np.ndarray:
        T0_inv = np.linalg.inv(poses[0])
        return np.einsum("ij,njk->nik", T0_inv, poses)

    pred = align(pred_poses)
    gt = align(gt_poses)
    diff = pred[:, :3, 3] - gt[:, :3, 3]
    ate = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))
    pred_len = float(np.sum(np.linalg.norm(np.diff(pred[:, :3, 3], axis=0), axis=-1)))
    gt_len = float(np.sum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=-1)))
    scale_err = 100.0 * abs(pred_len - gt_len) / max(gt_len, 1e-6)
    pred_rel = np.matmul(np.linalg.inv(pred[:-1]), pred[1:])
    gt_rel = np.matmul(np.linalg.inv(gt[:-1]), gt[1:])
    err = np.matmul(np.linalg.inv(gt_rel), pred_rel)
    rpe_trans = float(np.sqrt(np.mean(np.sum(err[:, :3, 3] ** 2, axis=-1))))
    angles = rotation_angle_deg(err[:, :3, :3], np.repeat(np.eye(3)[None], len(err), axis=0))
    rpe_rot = float(np.sqrt(np.mean(angles**2)))
    return {
        "ate_se3_m": ate,
        "gt_length_m": gt_len,
        "pred_length_m": pred_len,
        "scale_error_pct": scale_err,
        "rpe_trans_m": rpe_trans,
        "rpe_rot_deg": rpe_rot,
    }


def _trajectory_schema_checks(traj: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    keys = traj.get("keys", [])
    header = traj.get("header", {})
    problems: list[str] = []
    if traj.get("errors"):
        problems.extend(traj["errors"])
    for key in ("pose_c2w_metric", "timestamps", "path_length_m"):
        if key not in keys:
            problems.append(f"missing key {key}")
    if "pose_c2w_metric" in keys:
        sh = header.get("pose_c2w_metric", {}).get("shape")
        dt = header.get("pose_c2w_metric", {}).get("dtype")
        if sh is None or len(sh) != 3 or sh[1:] != [4, 4]:
            problems.append(f"pose_c2w_metric shape {sh} != [N,4,4]")
        if dt not in {"float32", "<f4", ">f4"}:
            problems.append(f"pose_c2w_metric dtype {dt} != float32")
    if "timestamps" in keys:
        sh = header.get("timestamps", {}).get("shape")
        dt = header.get("timestamps", {}).get("dtype")
        if sh is None or len(sh) != 1:
            problems.append(f"timestamps shape {sh} != [N]")
        if dt not in {"float64", "<f8", ">f8"}:
            problems.append(f"timestamps dtype {dt} != float64")
    if "path_length_m" in keys:
        sh = header.get("path_length_m", {}).get("shape")
        if sh is not None and len(sh) != 0:
            problems.append(f"path_length_m should be scalar, got {sh}")
    if "pose_base2world_metric" in keys:
        sh = header.get("pose_base2world_metric", {}).get("shape")
        if sh is None or len(sh) != 3 or sh[1:] != [4, 4]:
            problems.append(f"pose_base2world_metric shape {sh} != [N,4,4]")
    checks.append(
        make_check(
            "format.student_npz_schema",
            "trajectory.npz keys / dtypes / shapes",
            "format",
            "学生推理",
            "FAIL" if problems else "PASS",
            tolerance={"schema": "pose_c2w_metric float32 [N,4,4], timestamps float64 [N], path_length_m scalar"},
            metrics={"keys": keys, "header": header},
            message="; ".join(problems) if problems else "schema OK",
        )
    )
    return checks


def compare_student_outputs(
    seq_id: str,
    student_dir: Path,
    shard: dict[str, Any] | None,
    frames_info: dict[str, Any] | None,
    calib_path: Path | None,
    issues: IssueSink,
    sample_spec: dict[str, Any],
    expect_fps: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], int | None]:
    checks: list[dict[str, Any]] = []
    conv: dict[str, Any] = {}
    npz_path = student_dir / "trajectory.npz"
    csv_path = student_dir / "trajectory.csv"
    tum_path = student_dir / "trajectory.tum"
    summary_path = student_dir / "trajectory_summary.json"
    base_tum_path = student_dir / "trajectory_base.tum"

    present = {
        "npz": npz_path.is_file(),
        "csv": csv_path.is_file(),
        "tum": tum_path.is_file(),
        "summary": summary_path.is_file(),
        "base_tum": base_tum_path.is_file(),
    }
    checks.append(
        make_check(
            "seq.student_artifacts",
            "student trajectory artifact files present",
            "sequence",
            "学生推理",
            "PASS" if present["npz"] and present["csv"] and present["tum"] and present["summary"] else "FAIL",
            metrics=present,
            message="trajectory.{npz,csv,tum} + trajectory_summary.json required",
        )
    )
    if not present["npz"]:
        return checks, conv, None

    traj = read_trajectory_npz(npz_path)
    checks.extend(_trajectory_schema_checks(traj))
    poses_raw = traj.get("poses")
    if poses_raw is None:
        checks.append(
            make_check(
                "num.student_pose_input",
                "student trajectory pose array",
                "numeric",
                "学生推理",
                "FAIL",
                message="trajectory.npz has no pose_c2w_metric",
            )
        )
        return checks, conv, None
    poses_arr, layout = normalize_pose_batch(poses_raw)
    ns = len(poses_arr)
    ts_npz = traj.get("timestamps")
    if ts_npz is None or len(ts_npz) != ns:
        checks.append(
            make_check(
                "time.student_timestamps",
                "student npz timestamps length",
                "timestamp",
                "学生推理",
                "FAIL",
                metrics={"n_pose": ns, "n_ts": None if ts_npz is None else int(len(ts_npz))},
                message="timestamps missing or length != N",
            )
        )
        ts_npz = None
    conv["student_pose_layout"] = layout
    sanity = pose_array_sanity(poses_arr, "student trajectory.npz")
    checks.append(pose_array_sanity_check(sanity, "conv.student_pose_sanity", "学生推理"))
    conv["student_pose_sanity"] = sanity

    idx = sample_indices(ns, sample_spec)
    wanted = set(int(i) for i in idx)

    # ---- cross-format: TUM -----------------------------------------------------
    tum = read_tum_file(tum_path, wanted) if present["tum"] else {"exists": False}
    csv_res = read_csv_file(csv_path, wanted) if present["csv"] else {"exists": False}

    if present["tum"]:
        tum_problems: list[str] = []
        if tum["malformed"]:
            tum_problems.append(f"malformed lines: {tum['malformed'][:3]}")
        if tum["rows_total"] != ns:
            tum_problems.append(f"row count {tum['rows_total']} != npz N {ns}")
        if tum["non_increasing_ts"] or tum["duplicate_ts"]:
            tum_problems.append(
                f"non_increasing={tum['non_increasing_ts']}, duplicate={tum['duplicate_ts']}"
            )
        checks.append(
            make_check(
                "format.tum_schema",
                "trajectory.tum 8-column TUM schema / row count",
                "format",
                "学生推理",
                "FAIL" if tum_problems else "PASS",
                tolerance={"ts_text_atol": TOL["ts_text_atol"]},
                metrics={
                    "rows": tum["rows_total"],
                    "malformed": tum["malformed"][:5],
                    "blank_lines": tum["blank_lines"],
                    "non_increasing_ts": tum["non_increasing_ts"],
                    "duplicate_ts": tum["duplicate_ts"],
                    "dt_min": tum["dt_min"],
                    "dt_max": tum["dt_max"],
                    "ts_first": tum["ts_first"],
                    "ts_last": tum["ts_last"],
                },
                message="; ".join(tum_problems) if tum_problems else "TUM format OK",
            )
        )
        rows = [tum["rows"][int(i)] for i in idx if int(i) in tum["rows"]]
        if len(rows) == len(idx) and np.all([len(r) == 8 for r in rows]):
            tum_vals = np.asarray(rows, dtype=np.float64)
            tum_ts = tum_vals[:, 0]
            tum_xyz = tum_vals[:, 1:4]
            tum_q = tum_vals[:, 4:8]
            # cross-check timestamps
            if ts_npz is not None:
                td = np.abs(tum_ts - ts_npz[idx])
                tstatus = "PASS" if td.max() <= TOL["ts_text_atol"] else "FAIL"
                checks.append(
                    make_check(
                        "time.tum_vs_npz",
                        "trajectory.tum timestamps vs trajectory.npz",
                        "timestamp",
                        "学生推理",
                        tstatus,
                        tolerance={"atol_s": TOL["ts_text_atol"]},
                        metrics={"n": int(len(td)), "max_abs_diff": float(td.max()), "mean_abs_diff": float(td.mean())},
                    )
                )
                for local in np.where(td > TOL["ts_text_atol"])[0][:20]:
                    local_i = int(local)
                    fi = int(idx[local_i])
                    issues.add(
                        fi,
                        "trajectory.tum.timestamp",
                        expected=float(ts_npz[fi]),
                        actual=float(tum_ts[local_i]),
                        abs_diff=float(td[local_i]),
                        tolerance=TOL["ts_text_atol"],
                        stage="学生推理",
                        check_id="time.tum_vs_npz",
                    )
            # translation error
            tdiff = np.abs(tum_xyz - poses_arr[idx, :3, 3])
            tmax = float(tdiff.max())
            tstatus = "PASS" if tmax <= TOL["ts_text_atol"] else "FAIL"
            checks.append(
                make_check(
                    "num.student_npz_vs_tum_translation",
                    "trajectory.npz vs trajectory.tum translation (per-frame)",
                    "numeric",
                    "学生推理",
                    tstatus,
                    tolerance={"atol_m": TOL["ts_text_atol"]},
                    metrics={**_abs_stats(tdiff), "max_l2": float(np.linalg.norm(tdiff, axis=-1).max())},
                )
            )
            for local in np.where(tdiff.max(axis=1) > TOL["ts_text_atol"])[0][:30]:
                local_i = int(local)
                fi = int(idx[local_i])
                comp = int(np.argmax(tdiff[local_i]))
                issues.add(
                    fi,
                    f"trajectory.tum.translation.{('xyz')[comp]}",
                    expected=float(poses_arr[fi, :3, 3][comp]),
                    actual=float(tum_xyz[local_i, comp]),
                    abs_diff=float(tdiff[local_i, comp]),
                    tolerance=TOL["ts_text_atol"],
                    stage="学生推理",
                    check_id="num.student_npz_vs_tum_translation",
                )
            # quaternion order probe: xyzw (declared TUM standard) vs wxyz
            qnorm = np.linalg.norm(tum_q, axis=-1)
            qnorm_bad = bool(np.any(np.abs(qnorm - 1.0) > TOL["quat_norm_atol"]))
            order_scores: dict[str, dict[str, float]] = {}
            # column layout -> xyzw permutation: xyzw=[0,1,2,3], wxyz=[1,2,3,0]
            for order_name, perm in (("xyzw", [0, 1, 2, 3]), ("wxyz", [1, 2, 3, 0])):
                q_cand = tum_q[:, perm]
                R_cand = quat_xyzw_to_R(q_cand)
                ang = rotation_angle_deg(R_cand, poses_arr[idx, :3, :3])
                order_scores[order_name] = {
                    "max_angle_deg": float(ang.max()),
                    "mean_angle_deg": float(ang.mean()),
                    "max_abs_elem": float(np.abs(R_cand - poses_arr[idx, :3, :3]).max()),
                }
            rot_transpose_test = rotation_angle_deg(
                quat_xyzw_to_R(tum_q)[:, :, :].transpose(0, 2, 1), poses_arr[idx, :3, :3]
            )
            detected_order = min(order_scores, key=lambda k: order_scores[k]["max_angle_deg"])
            q_ok = (
                detected_order == "xyzw"
                and not qnorm_bad
                and order_scores["xyzw"]["max_angle_deg"] <= TOL["quat_angle_deg"]
            )
            conv["tum_quaternion_order"] = {
                "declared": "xyzw",
                "detected": detected_order,
                "scores": order_scores,
                "rotation_transpose_max_angle_deg": float(rot_transpose_test.max()),
            }
            checks.append(
                make_check(
                    "conv.quaternion_order_tum",
                    "trajectory.tum quaternion column order / unit norm / rotation",
                    "convention",
                    "学生推理",
                    "PASS" if q_ok else "FAIL",
                    tolerance={"max_angle_deg": TOL["quat_angle_deg"], "norm_atol": TOL["quat_norm_atol"]},
                    metrics={
                        "detected_order": detected_order,
                        "declared_order": "xyzw",
                        "max_angle_deg": order_scores[detected_order]["max_angle_deg"],
                        "mean_angle_deg": order_scores[detected_order]["mean_angle_deg"],
                        "max_abs_elem": order_scores[detected_order]["max_abs_elem"],
                        "norm_min": float(qnorm.min()),
                        "norm_max": float(qnorm.max()),
                        "norm_bad": qnorm_bad,
                        "rotation_transpose_max_angle_deg": float(rot_transpose_test.max()),
                    },
                    message=(
                        f"detected order={detected_order}, max_angle={order_scores[detected_order]['max_angle_deg']:.3g} deg"
                    ),
                )
            )
            if q_ok:
                R_q = quat_xyzw_to_R(tum_q)
                q_angles = rotation_angle_deg(R_q, poses_arr[idx, :3, :3])
                # compare quaternions (sign aware)
                q_ref = np.stack([R_to_quat_xyzw(T) for T in poses_arr[idx]])
                dot = np.sum(tum_q * q_ref, axis=1)
                sign = np.where(dot < 0, -1.0, 1.0)[:, None]
                qdiff = np.abs(tum_q * sign - q_ref)
                checks.append(
                    make_check(
                        "num.student_npz_vs_tum_rotation",
                        "trajectory.npz vs trajectory.tum quaternion rotation (per-frame)",
                        "numeric",
                        "学生推理",
                        "PASS" if q_angles.max() <= TOL["quat_angle_deg"] and qdiff.max() <= TOL["quat_comp_atol"] else "FAIL",
                        tolerance={"max_angle_deg": TOL["quat_angle_deg"], "quat_comp_atol": TOL["quat_comp_atol"]},
                        metrics={
                            **_abs_stats(qdiff),
                            "quat_max_abs_diff": float(qdiff.max()),
                            "quat_mean_abs_diff": float(qdiff.mean()),
                            "max_angle_deg": float(q_angles.max()),
                            "mean_angle_deg": float(q_angles.mean()),
                        },
                    )
                )
                for local in np.where(q_angles > TOL["quat_angle_deg"])[0][:20]:
                    local_i = int(local)
                    fi = int(idx[local_i])
                    issues.add(
                        fi,
                        "trajectory.tum.quaternion",
                        expected=q_ref[local_i].tolist(),
                        actual=tum_q[local_i].tolist(),
                        abs_diff=float(qdiff[local_i].max()),
                        tolerance=TOL["quat_angle_deg"],
                        stage="学生推理",
                        check_id="num.student_npz_vs_tum_rotation",
                    )
            else:
                issues.add(
                    None,
                    "trajectory.tum.quaternion_order",
                    expected="xyzw",
                    actual=detected_order,
                    stage="学生推理",
                    check_id="conv.quaternion_order_tum",
                )
                checks.append(
                    make_check(
                        "num.student_npz_vs_tum_rotation",
                        "trajectory.npz vs trajectory.tum quaternion rotation (per-frame)",
                        "numeric",
                        "学生推理",
                        "FAIL",
                        tolerance={"max_angle_deg": TOL["quat_angle_deg"]},
                        metrics={"order_scores": order_scores, "detected_order": detected_order},
                        message=f"quaternion order mismatch: detected {detected_order}, expected xyzw",
                    )
                )
            conv["tum"] = {"rows": tum["rows_total"], "max_trans_diff": tmax}
        else:
            checks.append(
                make_check(
                    "num.student_npz_vs_tum_translation",
                    "trajectory.npz vs trajectory.tum translation (per-frame)",
                    "numeric",
                    "学生推理",
                    "FAIL",
                    message="sampled TUM rows unavailable",
                )
            )

    # ---- cross-format: CSV -----------------------------------------------------
    if present["csv"]:
        csv_problems: list[str] = []
        if not csv_res.get("header_ok"):
            csv_problems.append(f"header {csv_res.get('header')} != {CSV_HEADER}")
        if csv_res.get("malformed"):
            csv_problems.append(f"malformed rows: {csv_res['malformed'][:3]}")
        if csv_res.get("rows_total") != ns:
            csv_problems.append(f"row count {csv_res.get('rows_total')} != npz N {ns}")
        if csv_res.get("frame_index_bad"):
            csv_problems.append(f"{csv_res['frame_index_bad']} rows with non-sequential frame id")
        checks.append(
            make_check(
                "format.csv_schema",
                "trajectory.csv header / row count / sequential frame id",
                "format",
                "学生推理",
                "FAIL" if csv_problems else "PASS",
                tolerance={"schema": "exact header, frame=0..N-1"},
                metrics={
                    "header": csv_res.get("header"),
                    "rows": csv_res.get("rows_total"),
                    "frame_index_bad": csv_res.get("frame_index_bad"),
                    "malformed": csv_res.get("malformed", [])[:5],
                },
                message="; ".join(csv_problems) if csv_problems else "CSV format OK",
            )
        )
        rows = [csv_res["rows"][int(i)] for i in idx if int(i) in csv_res["rows"]]
        if len(rows) == len(idx):
            csv_vals = np.asarray(rows, dtype=np.float64)  # [n,10] frame,t,x,y,z,qx,qy,qz,qw,speed
            csv_t = csv_vals[:, 1]
            csv_xyz = csv_vals[:, 2:5]
            csv_q = csv_vals[:, 5:9]
            csv_speed = csv_vals[:, 9]
            if ts_npz is not None:
                td = np.abs(csv_t - ts_npz[idx])
                checks.append(
                    make_check(
                        "time.csv_vs_npz",
                        "trajectory.csv timestamps vs trajectory.npz",
                        "timestamp",
                        "学生推理",
                        "PASS" if td.max() <= TOL["ts_text_atol"] else "FAIL",
                        tolerance={"atol_s": TOL["ts_text_atol"]},
                        metrics={"max_abs_diff": float(td.max()), "mean_abs_diff": float(td.mean())},
                    )
                )
                # csv vs tum equality
                if present["tum"]:
                    tum_rows = [tum["rows"][int(i)] for i in idx if int(i) in tum["rows"]]
                    if len(tum_rows) == len(rows):
                        tum_arr = np.asarray(tum_rows, dtype=np.float64)
                        csv_core = np.column_stack([csv_vals[:, 1:9]])
                        tum_core = np.column_stack([tum_arr[:, 0:8]])
                        diff = np.abs(csv_core - tum_core)
                        checks.append(
                            make_check(
                                "num.tum_vs_csv",
                                "trajectory.tum vs trajectory.csv (sampled rows)",
                                "numeric",
                                "学生推理",
                                "PASS" if diff.max() <= 1e-6 else "FAIL",
                                tolerance={"max_abs_diff": 1e-6},
                                metrics={"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())},
                            )
                        )
            # translation compare
            tdiff = np.abs(csv_xyz - poses_arr[idx, :3, 3])
            checks.append(
                make_check(
                    "num.student_npz_vs_csv_translation",
                    "trajectory.npz vs trajectory.csv translation (per-frame)",
                    "numeric",
                    "学生推理",
                    "PASS" if tdiff.max() <= TOL["ts_text_atol"] else "FAIL",
                    tolerance={"atol_m": TOL["ts_text_atol"]},
                    metrics={**_abs_stats(tdiff), "max_l2": float(np.linalg.norm(tdiff, axis=-1).max())},
                )
            )
            for local in np.where(tdiff.max(axis=1) > TOL["ts_text_atol"])[0][:30]:
                local_i = int(local)
                fi = int(idx[local_i])
                comp = int(np.argmax(tdiff[local_i]))
                issues.add(
                    fi,
                    f"trajectory.csv.translation.{('xyz')[comp]}",
                    expected=float(poses_arr[fi, :3, 3][comp]),
                    actual=float(csv_xyz[local_i, comp]),
                    abs_diff=float(tdiff[local_i, comp]),
                    tolerance=TOL["ts_text_atol"],
                    stage="学生推理",
                    check_id="num.student_npz_vs_csv_translation",
                )
            # quaternion order probe
            order_scores = {}
            for order_name, perm in (("xyzw", [0, 1, 2, 3]), ("wxyz", [1, 2, 3, 0])):
                R_cand = quat_xyzw_to_R(csv_q[:, perm])
                ang = rotation_angle_deg(R_cand, poses_arr[idx, :3, :3])
                order_scores[order_name] = {
                    "max_angle_deg": float(ang.max()),
                    "mean_angle_deg": float(ang.mean()),
                }
            detected_order = min(order_scores, key=lambda k: order_scores[k]["max_angle_deg"])
            q_ok = detected_order == "xyzw" and order_scores["xyzw"]["max_angle_deg"] <= TOL["quat_angle_deg"]
            R_q = quat_xyzw_to_R(csv_q[:, [0, 1, 2, 3]])
            q_angles = rotation_angle_deg(R_q, poses_arr[idx, :3, :3])
            q_ref = np.stack([R_to_quat_xyzw(T) for T in poses_arr[idx]])
            dot = np.sum(csv_q * q_ref, axis=1)
            qdiff = np.abs(csv_q * np.where(dot < 0, -1.0, 1.0)[:, None] - q_ref)
            conv["csv_quaternion_order"] = {
                "declared": "xyzw (header qx,qy,qz,qw)",
                "detected": detected_order,
                "scores": order_scores,
            }
            checks.append(
                make_check(
                    "conv.quaternion_order_csv",
                    "trajectory.csv quaternion order / rotation",
                    "convention",
                    "学生推理",
                    "PASS" if q_ok else "FAIL",
                    tolerance={"max_angle_deg": TOL["quat_angle_deg"], "quat_comp_atol": TOL["quat_comp_atol"]},
                    metrics={
                        "detected_order": detected_order,
                        "declared_order": "xyzw",
                        "max_angle_deg": order_scores[detected_order]["max_angle_deg"],
                        "mean_angle_deg": order_scores[detected_order]["mean_angle_deg"],
                        "quat_max_abs_diff": float(qdiff.max()),
                        "quat_mean_abs_diff": float(qdiff.mean()),
                    },
                    message=f"detected order={detected_order}",
                )
            )
            if q_ok:
                checks.append(
                    make_check(
                        "num.student_npz_vs_csv_rotation",
                        "trajectory.npz vs trajectory.csv quaternion rotation (per-frame)",
                        "numeric",
                        "学生推理",
                        "PASS"
                        if q_angles.max() <= TOL["quat_angle_deg"] and qdiff.max() <= TOL["quat_comp_atol"]
                        else "FAIL",
                        tolerance={"max_angle_deg": TOL["quat_angle_deg"], "quat_comp_atol": TOL["quat_comp_atol"]},
                        metrics={
                            **_abs_stats(qdiff),
                            "quat_max_abs_diff": float(qdiff.max()),
                            "quat_mean_abs_diff": float(qdiff.mean()),
                            "max_angle_deg": float(q_angles.max()),
                            "mean_angle_deg": float(q_angles.mean()),
                        },
                    )
                )
            else:
                issues.add(
                    None,
                    "trajectory.csv.quaternion_order",
                    expected="xyzw",
                    actual=detected_order,
                    stage="学生推理",
                    check_id="conv.quaternion_order_csv",
                )
                checks.append(
                    make_check(
                        "num.student_npz_vs_csv_rotation",
                        "trajectory.npz vs trajectory.csv quaternion rotation (per-frame)",
                        "numeric",
                        "学生推理",
                        "FAIL",
                        tolerance={"max_angle_deg": TOL["quat_angle_deg"]},
                        metrics={"order_scores": order_scores, "detected_order": detected_order},
                        message=f"quaternion order mismatch: detected {detected_order}, expected xyzw",
                    )
                )
            # speed consistency: recompute from npz poses and timestamps
            if ts_npz is not None and ns >= 2:
                dt_all = np.diff(ts_npz)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dt_safe = np.where(dt_all > 0, dt_all, np.nan)
                vel = np.linalg.norm(
                    np.diff(poses_arr[:, :3, 3], axis=0).astype(np.float64), axis=-1
                ) / dt_safe
                expected_speed = np.zeros(ns, dtype=np.float64)
                expected_speed[1:] = np.where(np.isfinite(vel), vel, 0.0)
                speed_diff = np.abs(csv_speed - expected_speed[idx])
                checks.append(
                    make_check(
                        "num.student_speed",
                        "trajectory.csv speed_mps vs recomputed from npz",
                        "numeric",
                        "学生推理",
                        "PASS" if speed_diff.max() <= TOL["speed_atol"] else "FAIL",
                        tolerance={"atol_mps": TOL["speed_atol"]},
                        metrics={**_abs_stats(speed_diff), "max_abs_diff": float(speed_diff.max())},
                    )
                )
        else:
            checks.append(
                make_check(
                    "num.student_npz_vs_csv_translation",
                    "trajectory.npz vs trajectory.csv translation (per-frame)",
                    "numeric",
                    "学生推理",
                    "FAIL",
                    message="sampled CSV rows unavailable",
                )
            )

    # ---- timestamp internal checks --------------------------------------------
    if ts_npz is not None:
        ts_problems: list[str] = []
        diffs = np.diff(ts_npz)
        t0 = float(ts_npz[0]) if len(ts_npz) else 0.0
        if ns >= 2:
            dt_med = float(np.median(diffs))
            dt_spread = float(np.max(np.abs(diffs - dt_med)))
        else:
            dt_med = 0.0
            dt_spread = 0.0
        if abs(t0) > TOL["ts_text_atol"]:
            ts_problems.append(f"first timestamp {t0} != 0 (time base should be relative seconds)")
        if ns >= 2 and np.any(diffs <= 0):
            ts_problems.append("timestamps not strictly increasing (duplicate/dropped frame)")
        if dt_spread > TOL["ts_uniform_atol"]:
            ts_problems.append(f"non-uniform dt (spread {dt_spread:.3g} s)")
        inferred_fps = (1.0 / dt_med) if dt_med > 0 else None
        if expect_fps is not None and inferred_fps is not None:
            if abs(inferred_fps - expect_fps) > TOL["fps_atol"]:
                ts_problems.append(f"inferred fps {inferred_fps} != expected {expect_fps}")
        checks.append(
            make_check(
                "time.student_timestamps",
                "trajectory.npz timestamps: t0=0, strictly increasing, uniform dt",
                "timestamp",
                "学生推理",
                "FAIL" if ts_problems else "PASS",
                tolerance={
                    "t0_atol_s": TOL["ts_text_atol"],
                    "dt_spread_atol_s": TOL["ts_uniform_atol"],
                    "fps_atol": TOL["fps_atol"],
                },
                metrics={
                    "n": ns,
                    "t0": t0,
                    "t_last": float(ts_npz[-1]) if len(ts_npz) else 0.0,
                    "dt_median": dt_med,
                    "dt_min": float(diffs.min()) if len(diffs) else None,
                    "dt_max": float(diffs.max()) if len(diffs) else None,
                    "dt_spread": dt_spread,
                    "inferred_fps": inferred_fps,
                    "duplicates": int((diffs == 0).sum()) if len(diffs) else 0,
                    "non_increasing": int((diffs < 0).sum()) if len(diffs) else 0,
                },
                message="; ".join(ts_problems) if ts_problems else "uniform synthetic timeline from t=0",
            )
        )
        conv["student_fps_inferred"] = inferred_fps

    # ---- summary JSON ----------------------------------------------------------
    summary: dict[str, Any] | None = None
    if present["summary"]:
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8-sig"))
            summary = raw if isinstance(raw, dict) else None
        except Exception as exc:
            checks.append(
                make_check(
                    "format.summary_schema",
                    "trajectory_summary.json valid JSON",
                    "format",
                    "学生推理",
                    "FAIL",
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
        if summary is not None:
            sum_problems: list[str] = []
            for key in ("num_frames", "path_length_m", "duration_s"):
                if key not in summary:
                    sum_problems.append(f"missing {key}")
            if "num_frames" in summary and int(summary["num_frames"]) != ns:
                sum_problems.append(f"num_frames {summary['num_frames']} != npz N {ns}")
            path_recomputed = float(
                np.linalg.norm(np.diff(poses_arr[:, :3, 3], axis=0), axis=-1).sum() if ns > 1 else 0.0
            )
            if "path_length_m" in summary:
                d = abs(float(summary["path_length_m"]) - path_recomputed)
                if d > TOL["summary_abs_atol"]:
                    sum_problems.append(f"path_length_m differs by {d:.3g} m")
            if "duration_s" in summary and ts_npz is not None and len(ts_npz):
                dur = float(ts_npz[-1] - ts_npz[0])
                d = abs(float(summary["duration_s"]) - dur)
                if d > TOL["summary_abs_atol"]:
                    sum_problems.append(f"duration_s differs by {d:.3g} s")
            checks.append(
                make_check(
                    "format.summary_schema",
                    "trajectory_summary.json core fields vs trajectory.npz",
                    "format",
                    "学生推理",
                    "FAIL" if sum_problems else "PASS",
                    tolerance={"path_length_abs_m": TOL["summary_abs_atol"], "duration_abs_s": TOL["summary_abs_atol"]},
                    metrics={
                        "num_frames": summary.get("num_frames"),
                        "path_length_m_reported": summary.get("path_length_m"),
                        "path_length_m_recomputed": path_recomputed,
                        "duration_s_reported": summary.get("duration_s"),
                    },
                    message="; ".join(sum_problems) if sum_problems else "core summary fields consistent",
                )
            )

            # provenance vs shard
            prov_problems: list[str] = []
            if shard is not None:
                shard_valid = shard.get("scale_valid")
                if "gt_scale_valid" in summary and shard_valid is not None:
                    if bool(summary["gt_scale_valid"]) != bool(shard_valid):
                        prov_problems.append(
                            f"gt_scale_valid {summary['gt_scale_valid']} != shard {shard_valid}"
                        )
                if "gt_teacher" in summary and shard.get("teacher_meta"):
                    if summary["gt_teacher"] != shard["teacher_meta"]:
                        prov_problems.append("gt_teacher differs from shard teacher_meta_json")
            if summary.get("input_mode") == "shard" and shard is not None:
                src = str(summary.get("source", ""))
                if src and Path(src).name != Path(shard["path"]).name:
                    prov_problems.append(
                        f"summary.source basename {Path(src).name!r} != shard {Path(shard['path']).name!r}"
                    )
            checks.append(
                make_check(
                    "conv.student_provenance",
                    "summary gt_source / gt_teacher / gt_scale_valid vs shard",
                    "convention",
                    "学生推理",
                    "FAIL" if prov_problems else ("PASS" if shard is not None else "SKIP"),
                    metrics={
                        "input_mode": summary.get("input_mode"),
                        "gt_source": summary.get("gt_source"),
                        "gt_teacher": summary.get("gt_teacher"),
                        "gt_scale_valid": summary.get("gt_scale_valid"),
                    },
                    message="; ".join(prov_problems) if prov_problems else ("matches shard provenance" if shard is not None else "no shard"),
                )
            )
            # recompute se3_metric if shard GT available and not stitched
            stitched = (student_dir / "trajectory_gt.npz").is_file() or (student_dir / "stitch_report.json").is_file()
            if stitched:
                checks.append(
                    make_check(
                        "time.student_frame_alignment",
                        "student trajectory frame alignment vs shard",
                        "timestamp",
                        "学生推理",
                        "SKIP",
                        message="stitched output detected (trajectory_gt.npz/stitch_report.json); frame count may differ by design",
                    )
                )
            elif shard is not None and shard.get("poses") is not None:
                gt_poses, _ = normalize_pose_batch(shard["poses"])
                ncommon = min(len(poses_arr), len(gt_poses))
                align_problems: list[str] = []
                if len(poses_arr) > len(gt_poses):
                    align_problems.append(f"student N={len(poses_arr)} > shard N={len(gt_poses)}")
                elif len(poses_arr) < len(gt_poses):
                    align_problems.append(
                        f"student N={len(poses_arr)} < shard N={len(gt_poses)} (truncated? verify --max-frames)"
                    )
                checks.append(
                    make_check(
                        "time.student_frame_alignment",
                        "student trajectory frame count / order vs shard",
                        "timestamp",
                        "学生推理",
                        "FAIL" if len(poses_arr) > len(gt_poses) else ("WARN" if align_problems else "PASS"),
                        metrics={
                            "student_frames": len(poses_arr),
                            "shard_frames": len(gt_poses),
                            "overlap_frames": ncommon,
                        },
                        message="; ".join(align_problems) if align_problems else "frame counts align 1:1",
                    )
                )
                if ncommon >= 2:
                    recomputed = _evaluate_se3(poses_arr[:ncommon], gt_poses[:ncommon])
                    conv_metric = {
                        "recomputed": recomputed,
                        "reported": summary.get("se3_metric"),
                    }
                    if isinstance(summary.get("se3_metric"), dict):
                        metric_diffs: dict[str, float] = {}
                        for k in SE3_FIELDS:
                            if k in summary["se3_metric"] and k in recomputed:
                                metric_diffs[k] = abs(float(summary["se3_metric"][k]) - recomputed[k])
                        bad_metric = any(
                            d > TOL["summary_abs_atol"] + TOL["summary_rel_atol"] * max(1.0, abs(recomputed.get(k, 0.0)))
                            for k, d in metric_diffs.items()
                        )
                        checks.append(
                            make_check(
                                "num.student_summary_metrics",
                                "trajectory_summary.json se3_metric vs recomputed from npz+shard",
                                "numeric",
                                "学生推理",
                                "FAIL" if bad_metric else "PASS",
                                tolerance={
                                    "abs": TOL["summary_abs_atol"],
                                    "rel": TOL["summary_rel_atol"],
                                },
                                metrics={"max_diff": metric_diffs, "recomputed": recomputed},
                            )
                        )
                        verdict = summary.get("verdict")
                        if isinstance(verdict, dict):
                            calc_reasons: list[str] = []
                            if recomputed["scale_error_pct"] > 5.0:
                                calc_reasons.append("scale_error")
                            if recomputed["ate_se3_m"] > 0.05 * max(recomputed["gt_length_m"], 1e-9):
                                calc_reasons.append("ate_over_gt")
                            if recomputed["rpe_rot_deg"] > 0.5:
                                calc_reasons.append("rpe_rot")
                            calc_status = "PASS" if not calc_reasons else "FAIL"
                            checks.append(
                                make_check(
                                    "num.student_summary_verdict",
                                    "summary verdict thresholds vs recomputed metrics",
                                    "numeric",
                                    "学生推理",
                                    "PASS" if verdict.get("status") == calc_status else "FAIL",
                                    tolerance={
                                        "scale_error_pct": 5.0,
                                        "ate_over_gt_pct": 5.0,
                                        "rpe_rot_deg": 0.5,
                                    },
                                    metrics={
                                        "declared": verdict.get("status"),
                                        "recomputed": calc_status,
                                        "recomputed_metrics": recomputed,
                                    },
                                )
                            )
                    checks.append(
                        make_check(
                            "num.student_vs_shard_quality",
                            "student vs GT/teacher diagnostic (NOT equality; model prediction)",
                            "numeric",
                            "学生推理",
                            "INFO",
                            metrics=conv_metric,
                            message=(
                                "student is a prediction: only conventions/alignment/provenance are strict, "
                                "ATE/RPE/scale are quality diagnostics"
                            ),
                        )
                    )
            elif shard is None:
                checks.append(
                    make_check(
                        "time.student_frame_alignment",
                        "student trajectory frame alignment vs shard",
                        "timestamp",
                        "学生推理",
                        "SKIP",
                        message="shard missing",
                    )
                )

    # ---- optional base_link trajectory ----------------------------------------
    base_npz = traj.get("base_poses")
    if present["base_tum"]:
        base_tum = read_tum_file(base_tum_path, wanted)
        base_problems: list[str] = []
        if base_npz is None:
            base_problems.append("trajectory_base.tum exists but npz has no pose_base2world_metric")
        else:
            base_arr, _ = normalize_pose_batch(base_npz)
            if len(base_arr) != ns:
                base_problems.append(f"base pose count {len(base_arr)} != {ns}")
            else:
                rows = [base_tum["rows"][int(i)] for i in idx if int(i) in base_tum["rows"]]
                if len(rows) == len(idx):
                    bv = np.asarray(rows, dtype=np.float64)
                    bdiff = np.abs(bv[:, 1:4] - base_arr[idx, :3, 3])
                    b_ang = rotation_angle_deg(
                        quat_xyzw_to_R(bv[:, 4:8]), base_arr[idx, :3, :3]
                    )
                    if bdiff.max() > TOL["ts_text_atol"]:
                        base_problems.append(f"base tum translation max diff {bdiff.max():.3g}")
                    if b_ang.max() > TOL["quat_angle_deg"]:
                        base_problems.append(f"base tum rotation max angle {b_ang.max():.3g} deg")
                else:
                    base_problems.append("base tum sampled rows unavailable")
                # check T_world_base = T_world_cam @ inv(T_base_cam)
                if calib_path is not None and calib_path.is_file():
                    try:
                        import yaml

                        cam = yaml.safe_load(calib_path.read_text(encoding="utf-8")).get("camera", {})
                        block = cam.get("T_base_cam")
                        if block:
                            T_bc = np.eye(4)
                            T_bc[:3, :3] = np.asarray(block["rotation_matrix"], dtype=np.float64)
                            T_bc[:3, 3] = np.asarray(block["translation"], dtype=np.float64)
                            expected_base = np.einsum("nij,jk->nik", poses_arr, np.linalg.inv(T_bc))
                            mdiff = np.abs(expected_base - base_arr)
                            mang = rotation_angle_deg(
                                expected_base[:, :3, :3], base_arr[:, :3, :3]
                            )
                            if mdiff.max() > TOL["rot_elem_atol"] or mang.max() > TOL["rot_angle_deg"]:
                                base_problems.append(
                                    f"base pose != pose_c2w @ inv(T_base_cam) (max elem {mdiff.max():.3g}, angle {mang.max():.3g} deg)"
                                )
                            checks.append(
                                make_check(
                                    "conv.base_frame_transform",
                                    "pose_base2world_metric == pose_c2w_metric @ inv(T_base_cam)",
                                    "convention",
                                    "学生推理",
                                    "PASS" if not base_problems else "FAIL",
                                    tolerance={
                                        "elem_atol": TOL["rot_elem_atol"],
                                        "angle_deg": TOL["rot_angle_deg"],
                                    },
                                    metrics={
                                        "max_abs_elem_diff": float(mdiff.max()),
                                        "max_angle_deg": float(mang.max()),
                                    },
                                )
                            )
                    except Exception:
                        pass
        checks.append(
            make_check(
                "conv.base_trajectory_consistency",
                "trajectory_base.tum vs trajectory.npz base poses",
                "convention",
                "学生推理",
                "PASS" if not base_problems else "FAIL",
                metrics={"base_tum_rows": base_tum["rows_total"]},
                message="; ".join(base_problems) if base_problems else "base trajectory consistent",
            )
        )
    elif base_npz is not None:
        checks.append(
            make_check(
                "conv.base_trajectory_consistency",
                "trajectory_base.tum vs trajectory.npz base poses",
                "convention",
                "学生推理",
                "WARN",
                message="npz has pose_base2world_metric but trajectory_base.tum is missing",
            )
        )

    # stale artifact check (mtime)
    try:
        mtimes = {
            "npz": npz_path.stat().st_mtime,
            "csv": csv_path.stat().st_mtime if csv_path.is_file() else None,
            "tum": tum_path.stat().st_mtime if tum_path.is_file() else None,
            "summary": summary_path.stat().st_mtime if summary_path.is_file() else None,
        }
        if mtimes["summary"] is not None and mtimes["npz"] + 60 < mtimes["summary"]:
            pass  # normal: summary written after npz
        stale = [
            k for k in ("csv", "tum")
            if mtimes[k] is not None and mtimes[k] + 60 < mtimes["npz"]
        ]
        if stale:
            checks.append(
                make_check(
                    "seq.student_file_mtime",
                    "student output files written in the same run",
                    "sequence",
                    "学生推理",
                    "WARN",
                    metrics={k: v for k, v in mtimes.items()},
                    message=f"{stale} older than trajectory.npz by >60s (possible stale file)",
                )
            )
    except OSError:
        pass

    return checks, conv, ns


# ---------------------------------------------------------------------------
# manifest checks
# ---------------------------------------------------------------------------


def _load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _manifest_entries(raw: Any) -> list[str]:
    if isinstance(raw, dict):
        raw = raw.get("sequences", raw.get("paths", []))
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and "path" in item:
            out.append(str(item["path"]))
    return out


def _resolve_manifest_path(entry: str, manifest_dir: Path, shard_root: Path) -> Path:
    p = Path(entry)
    if p.is_absolute() and p.exists():
        return p.resolve()
    for base in (manifest_dir, shard_root):
        cand = base / p
        if cand.exists():
            return cand.resolve()
    cand = shard_root / p.name
    if cand.exists():
        return cand.resolve()
    cand = manifest_dir / p.name
    if cand.exists():
        return cand.resolve()
    return p


def _holdout_stems(project_root: Path) -> set[str]:
    out: set[str] = set()
    tdir = project_root / "datasets" / "test"
    if not tdir.is_dir():
        return out
    try:
        import yaml
    except Exception:
        return out
    for yml in tdir.glob("*/dataset.yaml"):
        try:
            doc = yaml.safe_load(yml.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        data = doc.get("data") or {}
        vals = data.get("shard") if isinstance(data, dict) else None
        if isinstance(vals, str):
            vals = [vals]
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, str):
                    out.add(Path(v).stem)
                    out.add(Path(v).name)
    return out


def _holdout_key(stem: str) -> str | None:
    m = re.match(r"^(tg_[^_]+)(?:_data_[^_]+)?(_p\d{4})$", stem)
    if m:
        return m.group(1) + m.group(2)
    return None


def is_holdout(stem: str, holdout: set[str]) -> bool:
    candidates = [stem]
    parsed = split_slice_name(stem)
    if parsed:
        candidates.append(parsed[0])
    for cand in candidates:
        if cand in holdout or f"{cand}.npz" in holdout:
            return True
        key = _holdout_key(cand)
        if key and (key in holdout or f"{key}.npz" in holdout):
            return True
        if cand.startswith("tg_"):
            # alias tg_<scene>_<p####>
            m = re.match(r"^tg_([^_]+)(?:_data_[^_]+)?(_p\d{4})$", cand)
            if m and (f"tg_{m.group(1)}{m.group(2)}" in holdout):
                return True
    return False


def check_manifests(shard_root: Path, project_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    info: dict[str, Any] = {}
    train_path = shard_root / "train_manifest.json"
    val_path = shard_root / "val_manifest.json"
    index_path = shard_root / "manifest_index.json"
    if not (train_path.is_file() or val_path.is_file() or index_path.is_file()):
        checks.append(
            make_check(
                "manifest.files",
                "train/val/manifest_index JSON present and parseable",
                "format",
                "清单生成",
                "SKIP",
                message="no manifest files in shard root (shards may be staged only)",
            )
        )
        return checks, info
    problems: list[str] = []
    train_raw = _load_json_file(train_path) if train_path.is_file() else None
    val_raw = _load_json_file(val_path) if val_path.is_file() else None
    index_raw = _load_json_file(index_path) if index_path.is_file() else None
    if train_path.is_file() and train_raw is None:
        problems.append("train_manifest.json invalid JSON")
    if val_path.is_file() and val_raw is None:
        problems.append("val_manifest.json invalid JSON")
    if index_path.is_file() and index_raw is None:
        problems.append("manifest_index.json invalid JSON")
    train_entries = _manifest_entries(train_raw)
    val_entries = _manifest_entries(val_raw)
    index_entries: list[str] = []
    index_num_frames: dict[str, int] = {}
    if isinstance(index_raw, dict):
        seqs = index_raw.get("sequences", [])
        if isinstance(seqs, list):
            for item in seqs:
                if isinstance(item, str):
                    index_entries.append(item)
                elif isinstance(item, dict) and "path" in item:
                    p = str(item["path"])
                    index_entries.append(p)
                    if "num_frames" in item:
                        index_num_frames[Path(p).name] = int(item["num_frames"])
    elif isinstance(index_raw, list):
        index_entries = _manifest_entries(index_raw)
    if index_raw is None and index_path.is_file():
        index_entries = []

    def resolved_names(entries: list[str]) -> list[Path]:
        return [_resolve_manifest_path(e, shard_root, shard_root) for e in entries]

    train_resolved = resolved_names(train_entries)
    val_resolved = resolved_names(val_entries)
    index_resolved = resolved_names(index_entries)
    train_names = {p.name for p in train_resolved}
    val_names = {p.name for p in val_resolved}
    index_names = {p.name for p in index_resolved}

    missing_files = [
        str(p) for p in train_resolved + val_resolved + index_resolved if not p.is_file()
    ]
    if missing_files:
        problems.append(f"manifest entries missing on disk: {missing_files[:5]} ({len(missing_files)} total)")
    overlap = sorted(train_names & val_names)
    if overlap:
        problems.append(f"train/val overlap: {overlap[:10]}")
    dup_train = sorted(n for n in train_names if [p.name for p in train_resolved].count(n) > 1)
    dup_val = sorted(n for n in val_names if [p.name for p in val_resolved].count(n) > 1)
    if dup_train or dup_val:
        problems.append(f"duplicate entries: train={dup_train[:5]} val={dup_val[:5]}")
    if index_names and (train_names | val_names) != index_names:
        problems.append(
            "train+val set != manifest_index sequences "
            f"(train+val={len(train_names | val_names)}, index={len(index_names)})"
        )
    # trajectory-group split check
    def group_of(name: str) -> str:
        stem = Path(name).stem
        return re.sub(r"_p\d{1,3}$", "", stem)

    groups: dict[str, set[str]] = {}
    for name in train_names:
        groups.setdefault(group_of(name), set()).add("train")
    for name in val_names:
        groups.setdefault(group_of(name), set()).add("val")
    crossed = sorted(g for g, sides in groups.items() if len(sides) > 1)
    if crossed:
        problems.append(f"trajectory parts split across train/val: {crossed[:5]}")

    # coverage of disk training shards
    holdout = _holdout_stems(project_root)
    disk_training: list[str] = []
    if shard_root.is_dir():
        for p in sorted(shard_root.glob("*.npz")):
            if p.name.startswith(".") or p.stem.endswith("_teacher"):
                continue
            hdr = npz_header_info(p)
            if all(k in hdr for k in TRAINING_SHARD_KEYS):
                disk_training.append(p.name)
    unlisted = []
    for name in disk_training:
        stem = Path(name).stem
        if name in index_names or name in train_names or name in val_names:
            continue
        if is_holdout(stem, holdout):
            continue
        unlisted.append(name)
    if (train_names or val_names or index_names) and unlisted:
        problems.append(f"disk training shards not in manifest (not holdout): {unlisted[:10]} ({len(unlisted)} total)")

    # num_frames consistency in manifest_index
    frame_problems = []
    for entry, resolved in zip(index_entries, index_resolved):
        if not resolved.is_file():
            continue
        name = resolved.name
        if name in index_num_frames:
            hdr = npz_header_info(resolved)
            sh = hdr.get("pose_c2w_metric", {}).get("shape") or hdr.get("images", {}).get("shape")
            if sh and int(sh[0]) != index_num_frames[name]:
                frame_problems.append(f"{name}: manifest {index_num_frames[name]} vs actual {sh[0]}")
    if frame_problems:
        problems.append(f"manifest num_frames mismatch: {frame_problems[:5]}")

    info = {
        "train": len(train_names),
        "val": len(val_names),
        "index": len(index_names),
        "disk_training_shards": len(disk_training),
        "unlisted": unlisted,
        "holdout_count": len(holdout),
    }
    checks.append(
        make_check(
            "manifest.integrity",
            "train/val manifests: files exist, disjoint, grouped, cover all training shards",
            "format",
            "清单生成",
            "FAIL" if problems else "PASS",
            metrics=info,
            message="; ".join(problems) if problems else "manifest consistent",
        )
    )
    return checks, info


def manifest_membership_check(
    seq_id: str,
    shard_root: Path,
    project_root: Path,
    shard_exists: bool,
) -> dict[str, Any]:
    train_path = shard_root / "train_manifest.json"
    val_path = shard_root / "val_manifest.json"
    index_path = shard_root / "manifest_index.json"
    if not (train_path.is_file() or val_path.is_file() or index_path.is_file()) or not shard_exists:
        return make_check(
            "manifest.seq_membership",
            "sequence appears in manifest split",
            "format",
            "清单生成",
            "SKIP",
            message="manifest or shard unavailable",
        )
    train_names = {
        _resolve_manifest_path(e, shard_root, shard_root).name
        for e in _manifest_entries(_load_json_file(train_path))
    } if train_path.is_file() else set()
    val_names = {
        _resolve_manifest_path(e, shard_root, shard_root).name
        for e in _manifest_entries(_load_json_file(val_path))
    } if val_path.is_file() else set()
    index_entries: list[str] = []
    index_raw = _load_json_file(index_path) if index_path.is_file() else None
    if isinstance(index_raw, dict) and isinstance(index_raw.get("sequences"), list):
        for item in index_raw["sequences"]:
            if isinstance(item, str):
                index_entries.append(item)
            elif isinstance(item, dict) and "path" in item:
                index_entries.append(str(item["path"]))
    index_names = {_resolve_manifest_path(e, shard_root, shard_root).name for e in index_entries}
    target = f"{seq_id}.npz"
    holdout = _holdout_stems(project_root)
    if target in train_names:
        return make_check("manifest.seq_membership", "sequence appears in manifest split", "format", "清单生成", "PASS", metrics={"split": "train"})
    if target in val_names:
        return make_check("manifest.seq_membership", "sequence appears in manifest split", "format", "清单生成", "PASS", metrics={"split": "val"})
    if is_holdout(seq_id, holdout):
        return make_check("manifest.seq_membership", "sequence appears in manifest split", "format", "清单生成", "SKIP", metrics={"split": "holdout"}, message="holdout test source; intentionally not in train/val")
    if index_names and target not in index_names:
        return make_check(
            "manifest.seq_membership",
            "sequence appears in manifest split",
            "format",
            "清单生成",
            "FAIL",
            message="shard exists on disk but is absent from train/val/manifest_index (rebuild manifest)",
        )
    return make_check(
        "manifest.seq_membership",
        "sequence appears in manifest split",
        "format",
        "清单生成",
        "WARN",
        message="manifest present but sequence membership not found",
    )


def _cover_resize_crop(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Same cover-resize + center-crop preprocessing as convert_v2_npz.py."""
    import cv2

    h_t, w_t = hw
    h, w = img.shape[:2]
    scale = max(w_t / float(w), h_t / float(h))
    nw, nh = max(w_t, int(round(w * scale))), max(h_t, int(round(h * scale)))
    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    x0 = (nw - w_t) // 2
    y0 = (nh - h_t) // 2
    return resized[y0 : y0 + h_t, x0 : x0 + w_t]


def check_frame_pixels_vs_shard(
    seq_id: str,
    frames_dir: Path,
    frames_info: dict[str, Any],
    shard_path: Path,
    shard: dict[str, Any],
    sample_spec: dict[str, Any],
    issues: IssueSink,
) -> dict[str, Any]:
    """Optional alignment check: original frame -> cover-crop == shard images[i]."""
    if not frames_info.get("exists") or shard.get("images_shape") is None:
        return make_check(
            "seq.frame_pixels_vs_shard",
            "extracted frame pixels match shard images (sampled, cover-resize+crop)",
            "sequence",
            "抽帧/转 shard",
            "SKIP",
            message="frames dir or shard images unavailable",
        )
    try:
        import cv2
    except Exception:
        return make_check(
            "seq.frame_pixels_vs_shard",
            "extracted frame pixels match shard images (sampled, cover-resize+crop)",
            "sequence",
            "抽帧/转 shard",
            "SKIP",
            message="opencv unavailable",
        )
    shape = shard["images_shape"]
    if len(shape) != 4:
        return make_check(
            "seq.frame_pixels_vs_shard",
            "extracted frame pixels match shard images (sampled, cover-resize+crop)",
            "sequence",
            "抽帧/转 shard",
            "FAIL",
            metrics={"images_shape": shape},
            message="unexpected images shape",
        )
    n = min(int(shape[0]), len(frames_info.get("files", [])))
    if n <= 0:
        return make_check(
            "seq.frame_pixels_vs_shard",
            "extracted frame pixels match shard images (sampled, cover-resize+crop)",
            "sequence",
            "抽帧/转 shard",
            "SKIP",
            message="no frames to compare",
        )
    all_idx = sample_indices(n, sample_spec)
    if len(all_idx) > 8:
        pick = np.linspace(0, len(all_idx) - 1, 8).round().astype(int)
        idx = all_idx[np.unique(pick)]
    else:
        idx = all_idx
    h, w = int(shape[1]), int(shape[2])
    try:
        with np.load(shard_path, allow_pickle=False) as data:
            images = np.asarray(data["images"])
    except Exception as exc:
        return make_check(
            "seq.frame_pixels_vs_shard",
            "extracted frame pixels match shard images (sampled, cover-resize+crop)",
            "sequence",
            "抽帧/转 shard",
            "FAIL",
            message=f"cannot load shard images: {type(exc).__name__}: {exc}",
        )
    max_diffs: list[float] = []
    mean_diffs: list[float] = []
    bad: list[dict[str, Any]] = []
    for gi in idx:
        gi = int(gi)
        fpath = frames_dir / frames_info["files"][gi]
        img_bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if img_bgr is None:
            bad.append({"frame_id": gi, "reason": f"cannot decode {fpath.name}"})
            continue
        proc = _cover_resize_crop(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (h, w))
        shard_img = np.asarray(images[gi])
        if proc.shape != shard_img.shape:
            bad.append({"frame_id": gi, "reason": f"shape {proc.shape} != {shard_img.shape}"})
            issues.add(
                gi,
                "images.shape",
                expected=list(proc.shape),
                actual=list(shard_img.shape),
                stage="转 shard",
                check_id="seq.frame_pixels_vs_shard",
                frame_name=frames_info["files"][gi],
            )
            continue
        diff = np.abs(proc.astype(np.int16) - shard_img.astype(np.int16))
        md = float(diff.max())
        ad = float(diff.mean())
        max_diffs.append(md)
        mean_diffs.append(ad)
        if md > TOL["image_max_abs"] or ad > TOL["image_mean_abs"]:
            bad.append({"frame_id": gi, "max_abs_diff": md, "mean_abs_diff": ad})
            issues.add(
                gi,
                "images",
                expected="cover_resize_crop(frame)",
                actual="shard images[i]",
                abs_diff=md,
                tolerance={"max_abs": TOL["image_max_abs"], "mean_abs": TOL["image_mean_abs"]},
                stage="转 shard",
                check_id="seq.frame_pixels_vs_shard",
                frame_name=frames_info["files"][gi],
                detail=f"mean_abs_diff={ad:.3f}",
            )
    return make_check(
        "seq.frame_pixels_vs_shard",
        "extracted frame pixels match shard images (sampled, cover-resize+crop)",
        "sequence",
        "抽帧/转 shard",
        "PASS" if not bad else "FAIL",
        tolerance={"max_abs": TOL["image_max_abs"], "mean_abs": TOL["image_mean_abs"]},
        metrics={
            "sampled": len(idx),
            "n_bad": len(bad),
            "max_abs_diff": max(max_diffs) if max_diffs else None,
            "mean_abs_diff": float(np.mean(mean_diffs)) if mean_diffs else None,
            "bad_frames": bad[:10],
        },
        message="pixels align" if not bad else f"{len(bad)} sampled frame(s) mismatch",
    )


# ---------------------------------------------------------------------------
# per-sequence validation
# ---------------------------------------------------------------------------


def validate_sequence(job: dict[str, Any]) -> dict[str, Any]:
    seq_id = job["seq_id"]
    project_root = Path(job["project_root"])
    frames_root = Path(job["frames_root"])
    teacher_outputs = Path(job["teacher_outputs"])
    shard_root = Path(job["shard_root"])
    student_root = Path(job["student_root"])
    sample_spec = job["sample_spec"]
    max_issues = int(job.get("max_issues_per_seq", 200))

    checks: list[dict[str, Any]] = []
    issues = IssueSink(seq_id, max_issues)
    conv: dict[str, Any] = {}
    counts: dict[str, Any] = {}
    sampling: dict[str, Any] = {"mode": sample_spec["mode"], "requested": sample_spec["value"]}

    frames_dir = frames_root / seq_id
    teacher_dir = teacher_outputs / seq_id
    shard_path = shard_root / f"{seq_id}.npz"
    student_dir = student_root / seq_id

    frames_info = scan_frames_dir(frames_dir)
    shard_exists = shard_path.is_file()
    teacher_exists = teacher_dir.is_dir()
    student_exists = student_dir.is_dir() and (
        (student_dir / "trajectory.npz").is_file() or (student_dir / "trajectory.csv").is_file()
    )

    artifacts = {
        "frames_dir": str(frames_dir) if frames_info["exists"] else None,
        "teacher_dir": str(teacher_dir) if teacher_exists else None,
        "shard": str(shard_path) if shard_exists else None,
        "student_dir": str(student_dir) if student_exists else None,
        "present": {
            "frames": bool(frames_info["exists"]),
            "teacher": bool(teacher_exists),
            "shard": bool(shard_exists),
            "student": bool(student_exists),
        },
    }
    counts["frames_dir"] = frames_info.get("count")
    sampling["total_frames"] = frames_info.get("count")

    # ---- artifact presence -----------------------------------------------------
    presence_problems: list[str] = []
    artifact_status = "PASS"
    if not shard_exists:
        presence_problems.append("shard missing")
        artifact_status = "FAIL"
    if not frames_info["exists"]:
        if teacher_exists:
            presence_problems.append("frames dir missing (frame-order/pixel checks limited to manifest)")
            if artifact_status != "FAIL":
                artifact_status = "WARN"
        else:
            presence_problems.append("frames dir not found; shard is self-contained (GT-direct / teacher absent)")
    if not student_exists:
        if job.get("require_student"):
            presence_problems.append("student trajectory output missing (--require-student)")
            artifact_status = "FAIL"
        else:
            checks.append(
                make_check(
                    "seq.student_artifacts",
                    "student trajectory output present",
                    "sequence",
                    "学生推理",
                    "WARN",
                    message="outputs/odom/<seq>/trajectory.* not found; student checks skipped",
                )
            )
    checks.append(
        make_check(
            "seq.artifacts",
            "required pipeline artifacts exist",
            "sequence",
            "抽帧/教师推理/转 shard",
            artifact_status,
            metrics=artifacts,
            message="; ".join(presence_problems) if presence_problems else "frames/teacher/shard/student present",
        )
    )
    if shard_exists:
        checks.append(manifest_membership_check(seq_id, shard_root, project_root, shard_exists))

    # ---- frames dir checks -----------------------------------------------------
    if frames_info["exists"]:
        frame_problems: list[str] = []
        if frames_info["count"] < 8:
            frame_problems.append(f"only {frames_info['count']} frames (< teacher warm-up 8)")
        checks.append(
            make_check(
                "seq.frame_count",
                "extracted frames count / naming",
                "sequence",
                "抽帧",
                "PASS" if not frame_problems else "FAIL",
                metrics={
                    "frames": frames_info["count"],
                    "first": frames_info["first"],
                    "last": frames_info["last"],
                    "numeric_start": frames_info["numeric_start"],
                    "contiguous_numbers": frames_info["contiguous_numbers"],
                    "missing_numbers": frames_info["missing_numbers"][:20],
                    "duplicate_numbers": frames_info["duplicate_numbers"],
                },
                message="; ".join(frame_problems) if frame_problems else "ordered frame list present",
            )
        )
        checks.append(
            make_check(
                "seq.frame_filename_order",
                "frame filename lexicographic order == numeric/time order",
                "sequence",
                "抽帧",
                "PASS" if frames_info["lexicographic_matches_numeric"] else "FAIL",
                metrics={
                    "lexicographic_matches_numeric": frames_info["lexicographic_matches_numeric"],
                    "numeric_order_example": frames_info["numeric_order_example"],
                },
                message=(
                    ""
                    if frames_info["lexicographic_matches_numeric"]
                    else "filename lexicographic order differs from numeric order; teacher sorts lexicographically"
                ),
            )
        )
        if frames_info["contiguous_numbers"] is False:
            issues.add(
                None,
                "frames.numbering",
                expected="contiguous 0/1-based sequence",
                actual={"missing": frames_info["missing_numbers"][:20]},
                stage="抽帧",
                check_id="seq.frame_count",
                severity="WARN",
            )

    # ---- teacher -----------------------------------------------------------------
    teacher = load_teacher_sequence(teacher_dir) if teacher_exists else None
    shard: dict[str, Any] | None = None
    if shard_exists:
        shard = load_shard(shard_path, need_depth=teacher_exists)
        schema_checks, shard_meta = shard_schema_checks(shard)
        checks.extend(schema_checks)
        if job.get("check_images"):
            checks.append(
                check_frame_pixels_vs_shard(
                    seq_id,
                    frames_dir,
                    frames_info,
                    shard_path,
                    shard,
                    sample_spec,
                    issues,
                )
            )
        if shard.get("poses") is not None:
            counts["shard_frames"] = int(len(shard["poses"]))
        else:
            problems = [c["message"] for c in schema_checks if c["status"] == "FAIL"]
            checks.append(
                make_check(
                    "seq.shard_load",
                    "shard training keys loadable",
                    "format",
                    "转 shard",
                    "FAIL",
                    message="; ".join(problems) or "pose_c2w_metric unreadable",
                )
            )

    if teacher_exists and teacher is not None:
        manifest = teacher.get("manifest")
        t_poses_raw = teacher.get("poses")
        t_pose_count = int(len(t_poses_raw)) if t_poses_raw is not None else None
        counts["teacher_pose_frames"] = t_pose_count
        manifest_checks: list[dict[str, Any]] = []
        m_problems: list[str] = []
        if teacher.get("manifest_error"):
            m_problems.append(teacher["manifest_error"])
        if manifest is None and not teacher.get("manifest_error"):
            m_problems.append("manifest missing or invalid")
        if manifest is not None:
            counts["teacher_manifest_input_count"] = manifest.get("input_count")
            if manifest.get("status") and manifest.get("status") != "complete":
                m_problems.append(f"manifest status={manifest.get('status')!r} != 'complete'")
            completed = manifest.get("completed_outputs")
            if isinstance(completed, list):
                if sorted(completed) != sorted(teacher.get("chunks", [])):
                    m_problems.append(
                        "manifest completed_outputs != on-disk chunks "
                        f"(manifest {len(completed)}, disk {len(teacher.get('chunks', []))})"
                    )
            else:
                m_problems.append("manifest completed_outputs missing")
            if manifest.get("pose_convention") not in (None, "C2W", "W2C", "c2w", "w2c"):
                m_problems.append(f"unexpected pose_convention {manifest.get('pose_convention')!r}")
        if teacher.get("errors"):
            m_problems.extend(teacher["errors"][:5])
        manifest_checks.append(
            make_check(
                "seq.teacher_manifest",
                "teacher manifest.json + chunks complete",
                "sequence",
                "教师推理",
                "FAIL" if m_problems else "PASS",
                metrics={
                    "manifest": {
                        k: manifest.get(k)
                        for k in (
                            "status",
                            "input_count",
                            "keyframe_policy",
                            "keyframe_interval",
                            "input_wh",
                            "pose_convention",
                            "scene_scale",
                            "checkpoint_sha256",
                        )
                        if manifest and k in manifest
                    }
                    if manifest
                    else None,
                    "chunks": len(teacher.get("chunks", [])),
                    "input_count": manifest.get("input_count") if manifest else None,
                },
                message="; ".join(m_problems) if m_problems else "teacher manifest and chunks consistent",
            )
        )

        # frame count equality: frames dir == manifest.input_count == teacher pose frames
        count_problems: list[str] = []
        n_frames = frames_info.get("count") if frames_info["exists"] else None
        input_count = manifest.get("input_count") if manifest else None
        if n_frames is not None and input_count is not None and int(n_frames) != int(input_count):
            count_problems.append(f"frames dir {n_frames} != manifest.input_count {input_count}")
        if input_count is not None and t_pose_count is not None and int(input_count) != int(t_pose_count):
            count_problems.append(f"manifest.input_count {input_count} != teacher pose frames {t_pose_count}")
        if n_frames is not None and t_pose_count is not None and int(n_frames) != int(t_pose_count):
            count_problems.append(f"frames dir {n_frames} != teacher pose frames {t_pose_count}")
        manifest_checks.append(
            make_check(
                "seq.counts_frames_vs_teacher",
                "frames dir == teacher manifest.input_count == teacher pose frames",
                "sequence",
                "抽帧/教师推理",
                "FAIL" if count_problems else "PASS",
                metrics={
                    "frames_dir": n_frames,
                    "manifest_input_count": input_count,
                    "teacher_pose_frames": t_pose_count,
                },
                message="; ".join(count_problems) if count_problems else "counts align",
            )
        )

        # teacher image_paths order vs frames dir basenames
        order_problems: list[str] = []
        order_metrics: dict[str, Any] = {}
        if manifest and isinstance(manifest.get("image_paths"), list) and frames_info["exists"]:
            m_names = [Path(str(p)).name for p in manifest["image_paths"]]
            d_names = frames_info["files"]
            order_metrics = {"manifest_paths": len(m_names), "frames_dir": len(d_names)}
            if len(m_names) != len(d_names):
                order_problems.append(f"image_paths count {len(m_names)} != frames dir {len(d_names)}")
            mismatches = [i for i, (a, b) in enumerate(zip(m_names, d_names)) if a != b]
            if mismatches:
                order_problems.append(
                    f"first image path mismatch at index {mismatches[0]}: "
                    f"manifest={m_names[mismatches[0]]!r} frames={d_names[mismatches[0]]!r} "
                    f"({len(mismatches)} mismatches)"
                )
                order_metrics["first_mismatches"] = [
                    {"index": i, "manifest": m_names[i], "frames": d_names[i]}
                    for i in mismatches[:10]
                ]
                for i in mismatches[:20]:
                    issues.add(
                        int(i),
                        "manifest.image_paths",
                        expected=d_names[i],
                        actual=m_names[i],
                        stage="教师推理",
                        check_id="seq.frame_order_vs_manifest",
                        frame_name=d_names[i],
                    )
        elif manifest and not frames_info["exists"]:
            order_problems = []
            order_metrics["note"] = "frames dir missing; order checked against manifest only"
        manifest_checks.append(
            make_check(
                "seq.frame_order_vs_manifest",
                "teacher manifest image_paths match frames dir order",
                "sequence",
                "抽帧/教师推理",
                "FAIL" if order_problems else ("SKIP" if not manifest else "PASS"),
                metrics=order_metrics,
                message="; ".join(order_problems) if order_problems else "frame order matches",
            )
        )

        # teacher frame index continuity
        idx_problems: list[str] = []
        idx_metrics: dict[str, Any] = {}
        if t_pose_count is not None:
            for key in ("raw_indices", "frame_indices"):
                arr = teacher.get(key)
                if arr is None:
                    idx_metrics[f"{key}_present"] = False
                    continue
                idx_metrics[f"{key}_present"] = True
                expect = np.arange(len(arr), dtype=arr.dtype)
                if len(arr) != t_pose_count:
                    idx_problems.append(f"{key} count {len(arr)} != pose frames {t_pose_count}")
                elif not np.array_equal(arr.astype(np.int64), expect.astype(np.int64)):
                    bad = int(np.where(arr.astype(np.int64) != expect.astype(np.int64))[0][0])
                    idx_problems.append(f"{key} not contiguous 0..N-1 (first bad index {bad}: {arr[bad]})")
        manifest_checks.append(
            make_check(
                "seq.teacher_frame_indices",
                "teacher raw_indices/frame_indices contiguous 0..N-1",
                "sequence",
                "教师推理",
                "FAIL" if idx_problems else "PASS",
                metrics=idx_metrics,
                message="; ".join(idx_problems) if idx_problems else "indices contiguous",
            )
        )
        checks.extend(manifest_checks)

        # teacher vs shard numeric
        if shard is not None and shard.get("poses") is not None:
            if t_pose_count is not None and counts.get("shard_frames") is not None:
                cnt_problems = []
                if t_pose_count != counts["shard_frames"]:
                    cnt_problems.append(
                        f"teacher pose frames {t_pose_count} != shard frames {counts['shard_frames']}"
                    )
                checks.append(
                    make_check(
                        "seq.counts_teacher_vs_shard",
                        "teacher pose count == shard frame count",
                        "sequence",
                        "转 shard",
                        "FAIL" if cnt_problems else "PASS",
                        metrics={"teacher_frames": t_pose_count, "shard_frames": counts["shard_frames"]},
                        message="; ".join(cnt_problems) if cnt_problems else "counts align",
                    )
                )
            sub_checks, sub_conv = compare_teacher_shard(
                seq_id, teacher, shard, sample_spec, issues, frames_info=frames_info
            )
            checks.extend(sub_checks)
            conv.update(sub_conv)
        elif shard is not None:
            checks.append(
                make_check(
                    "num.teacher_shard_inputs",
                    "teacher -> shard pose comparison",
                    "numeric",
                    "转 shard",
                    "SKIP",
                    message="shard pose unavailable",
                )
            )
    elif shard is not None:
        # no teacher dir: distinguish GT-direct shard from missing teacher output
        teacher_meta = shard.get("teacher_meta") or {}
        if teacher_meta:
            parsed_slice = split_slice_name(seq_id)
            full_teacher_dir = teacher_outputs / parsed_slice[0] if parsed_slice else None
            if full_teacher_dir is not None and (full_teacher_dir / "manifest.json").is_file():
                checks.append(
                    make_check(
                        "seq.teacher_artifacts",
                        "teacher output directory exists for teacher-backed shard",
                        "sequence",
                        "教师推理",
                        "SKIP",
                        metrics={"full_teacher_dir": str(full_teacher_dir), "part_id": seq_id},
                        message=(
                            f"slice part of full teacher output {full_teacher_dir}; group validator compares "
                            "each part against the corresponding teacher slice"
                        ),
                    )
                )
            else:
                checks.append(
                    make_check(
                        "seq.teacher_artifacts",
                        "teacher output directory exists for teacher-backed shard",
                        "sequence",
                        "教师推理",
                        "FAIL",
                        metrics={"shard_teacher_meta": teacher_meta},
                        message=f"shard records teacher provenance but teacher dir not found: {teacher_dir}",
                    )
                )
                issues.add(
                    None,
                    "teacher_dir",
                    expected=str(teacher_dir),
                    actual=None,
                    stage="教师推理",
                    check_id="seq.teacher_artifacts",
                )
        else:
            checks.append(
                make_check(
                    "seq.teacher_artifacts",
                    "teacher output directory exists",
                    "sequence",
                    "教师推理",
                    "SKIP",
                    message="no teacher dir and shard has no teacher_meta_json (non-teacher GT shard)",
                )
            )

    # ---- teacher-only count sanity if no shard ---------------------------------
    if teacher_exists and teacher is not None and shard is None:
        if teacher.get("poses") is not None:
            counts["teacher_pose_frames"] = int(len(teacher["poses"]))

    # sampling summary (based on common reference count)
    ref_n = None
    for key in ("shard_frames", "teacher_pose_frames", "frames_dir"):
        if counts.get(key):
            ref_n = int(counts[key])
            break
    if ref_n is not None:
        idx_ref = sample_indices(ref_n, sample_spec)
        sampling["n_sampled"] = int(len(idx_ref))
        sampling["indices_preview"] = [int(x) for x in idx_ref[:3]] + (
            [int(x) for x in idx_ref[-2:]] if len(idx_ref) > 3 else []
        )
        sampling["frame_names_preview"] = (
            [frames_info["files"][i] for i in idx_ref[:3] if i < len(frames_info.get("files", []))]
            if frames_info.get("files")
            else None
        )

    # ---- student outputs -------------------------------------------------------
    if student_exists:
        try:
            st_checks, st_conv, st_n = compare_student_outputs(
                seq_id,
                student_dir,
                shard,
                frames_info,
                Path(job["calib"]) if job.get("calib") else None,
                issues,
                sample_spec,
                job.get("expect_fps"),
            )
            checks.extend(st_checks)
            conv.update(st_conv)
            counts["student_frames"] = st_n
        except Exception as exc:
            checks.append(
                make_check(
                    "student.validation_error",
                    "student trajectory validation completed",
                    "format",
                    "学生推理",
                    "ERROR",
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
    elif job.get("require_student"):
        issues.add(
            None,
            "student_outputs",
            expected=str(student_dir),
            actual=None,
            stage="学生推理",
            check_id="seq.student_artifacts",
        )

    # ---- report assembly -------------------------------------------------------
    status = aggregate_status(checks)
    report = {
        "seq_id": seq_id,
        "status": status,
        "artifacts": artifacts,
        "counts": counts,
        "sampling": sampling,
        "conventions": conv,
        "checks": checks,
        "issues_total": int(issues.total),
        "issues_truncated": bool(issues.total > len(issues.items)),
        "issues": issues.items,
    }
    return {"report": report, "issues": issues.items}


# ---------------------------------------------------------------------------
# slice groups (``<base>_p1 .. <base>_pN``)
# ---------------------------------------------------------------------------

SLICE_PART_RE = re.compile(r"^(?P<base>.+)_p(?P<index>\d{1,3})$")


def split_slice_name(name: str) -> tuple[str, int] | None:
    stem = Path(name).stem if name.lower().endswith(".npz") else name
    m = SLICE_PART_RE.match(stem)
    if not m:
        return None
    return m.group("base"), int(m.group("index"))


def shard_part_files(shard_root: Path, base: str) -> list[Path]:
    if not shard_root.is_dir():
        return []
    exact = re.compile(rf"^{re.escape(base)}_p(\d{{1,3}})\.npz$")
    hits: list[tuple[int, Path]] = []
    for p in shard_root.glob(f"{base}_p*.npz"):
        m = exact.match(p.name)
        if m:
            hits.append((int(m.group(1)), p))
    return [p for _, p in sorted(hits, key=lambda item: item[0])]


def _list_frame_files(frames_dir: Path) -> list[Path]:
    if not frames_dir.is_dir():
        return []
    return sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def _file_md5(path: Path, block: int = 1 << 16) -> str:
    import hashlib

    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sig(path: Path) -> np.ndarray | None:
    try:
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    except Exception:
        return None


def _frame_files_close(a: Path, b: Path) -> tuple[bool, dict[str, Any]]:
    """Compare two frame files by bytes first, then decoded pixels (re-encoded copies)."""
    try:
        if _file_md5(a) == _file_md5(b):
            return True, {"method": "md5", "max_abs_diff": 0.0, "mean_abs_diff": 0.0}
    except OSError as exc:
        return False, {"method": "md5", "error": str(exc)}
    try:
        import cv2

        ia = cv2.imread(str(a), cv2.IMREAD_COLOR)
        ib = cv2.imread(str(b), cv2.IMREAD_COLOR)
        if ia is None or ib is None:
            return False, {"method": "decode", "error": "cannot decode frame"}
        if ia.shape != ib.shape:
            return False, {"method": "pixels", "shape_a": list(ia.shape), "shape_b": list(ib.shape)}
        diff = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        ok = max_abs <= TOL["image_max_abs"] and mean_abs <= TOL["image_mean_abs"]
        return ok, {"method": "pixels", "max_abs_diff": max_abs, "mean_abs_diff": mean_abs}
    except Exception as exc:
        return False, {"method": "pixels", "error": f"{type(exc).__name__}: {exc}"}


def detect_overlap_frames(
    prev_files: Sequence[Path], next_files: Sequence[Path], max_check: int = 64
) -> dict[str, Any]:
    """Detect how many trailing frames of ``prev`` equal leading frames of ``next``."""
    limit = min(max_check, len(prev_files), len(next_files))
    if limit < 1:
        return {"overlap": None, "method": "none", "checked": 0}
    prev_hashes = [_file_md5(p) for p in prev_files[-limit:]]
    next_hashes = [_file_md5(p) for p in next_files[:limit]]
    for k in range(limit, 0, -1):
        if prev_hashes[-k:] == next_hashes[:k]:
            return {"overlap": k, "method": "md5", "checked": limit}
    # Fallback for ffmpeg re-encoded segment frames: compare decoded thumbnails.
    prev_sig = [_frame_sig(p) for p in prev_files[-limit:]]
    next_sig = [_frame_sig(p) for p in next_files[:limit]]
    if all(s is not None for s in prev_sig) and all(s is not None for s in next_sig):

        def _close(a: np.ndarray | None, b: np.ndarray | None) -> bool:
            return a is not None and b is not None and float(np.mean(np.abs(a - b))) <= 2.0

        for k in range(limit, 0, -1):
            if not _close(prev_sig[-1], next_sig[k - 1]):
                continue
            if not _close(prev_sig[-k], next_sig[0]):
                continue
            if all(_close(prev_sig[-k + j], next_sig[j]) for j in range(k)):
                return {"overlap": k, "method": "pixel", "checked": limit}
    return {"overlap": None, "method": "none", "checked": limit}


def _full_frames_dir(frames_root: Path, base: str) -> Path | None:
    for cand in (frames_root / base, frames_root / f"_{base}_full", frames_root / f"{base}_full"):
        if _list_frame_files(cand):
            return cand
    return None


def _pose_frame_close(a: np.ndarray, b: np.ndarray, rot_tol: float = 1e-4, trans_tol: float = 1e-4) -> bool:
    return (
        float(np.abs(a[:3, :3] - b[:3, :3]).max()) <= rot_tol
        and float(np.abs(a[:3, 3] - b[:3, 3]).max()) <= trans_tol
    )


def _find_slice_offset(
    part_poses: np.ndarray,
    ref_poses: np.ndarray,
    expected: int | None,
    sample_spec: dict[str, Any],
) -> tuple[int | None, str]:
    n, n_ref = len(part_poses), len(ref_poses)
    if n == 0 or n > n_ref:
        return None, "invalid_size"
    if expected is not None and 0 <= expected and expected + n <= n_ref:
        if _pose_frame_close(ref_poses[expected], part_poses[0]) and _pose_frame_close(
            ref_poses[expected + n - 1], part_poses[-1]
        ):
            return int(expected), "expected_offset"
    try:
        ref_r0 = np.repeat(part_poses[0, :3, :3][None], n_ref, axis=0)
        ang = rotation_angle_deg(ref_r0, ref_poses[:, :3, :3])
        tdist = np.linalg.norm(ref_poses[:, :3, 3] - part_poses[0, :3, 3], axis=1)
        t_tol = max(1e-3, 1e-6 * float(np.linalg.norm(part_poses[0, :3, 3])))
        cand = np.where((ang <= 0.1) & (tdist <= t_tol))[0]
        cand_offsets = [int(o) for o in cand if int(o) + n <= n_ref]
        if not cand_offsets:
            return None, "not_found"
        idx = sample_indices(n, sample_spec)
        best_off: int | None = None
        best_err = float("inf")
        for off in cand_offsets[:30]:
            st = compare_pose_batches(ref_poses[off : off + n], part_poses, idx, fit_scale=False)
            err = float(st.get("matrix", {}).get("max_abs_diff", float("inf")))
            if err < best_err:
                best_err, best_off = err, off
        return best_off, "search" if best_off is not None else "not_found"
    except Exception as exc:
        return None, f"search_error: {type(exc).__name__}"


def _slice_pose_compare(
    part_id: str,
    part_poses: np.ndarray,
    ref_poses: np.ndarray,
    offset: int,
    sample_spec: dict[str, Any],
    issues: IssueSink,
    check_id: str,
    *,
    fit_scale: bool,
    reference_label: str,
) -> tuple[dict[str, Any], bool]:
    n = len(part_poses)
    idx = sample_indices(n, sample_spec)
    ref_slice = ref_poses[offset : offset + n]
    stats = compare_pose_batches(ref_slice, part_poses, idx, fit_scale=fit_scale)
    rot = stats.get("rotation", {})
    trans = stats.get("translation", {})
    rot_ok = bool(stats.get("n", 0)) and rot.get("max_abs_elem", 1.0) <= TOL["rot_elem_atol"] and rot.get("max_angle_deg", 180.0) <= TOL["rot_angle_deg"]
    trans_ok = bool(stats.get("n", 0)) and bool(np.all(trans.get("per_frame_ratio", np.ones(1)) <= 1.0))
    if stats.get("n", 0):
        for local in np.where(rot.get("per_frame_ratio", np.zeros(0)) > 1.0)[0][:30]:
            local = int(local)
            fi = int(idx[local])
            elem = np.abs(ref_slice[fi, :3, :3] - part_poses[fi, :3, :3])
            wr = int(np.argmax(elem))
            rr, cc = divmod(wr, 3)
            issues.add(
                fi,
                f"pose_c2w_metric.R[{rr},{cc}]",
                expected=float(ref_slice[fi, rr, cc]),
                actual=float(part_poses[fi, rr, cc]),
                abs_diff=float(elem[rr, cc]),
                tolerance=TOL["rot_elem_atol"],
                stage="转 shard",
                check_id=check_id,
                seq_id=part_id,
                part_id=part_id,
                global_frame_id=offset + fi,
            )
        scaled_part = trans.get("scaled_cand_t")
        for local in np.where(trans.get("per_frame_ratio", np.zeros(0)) > 1.0)[0][:30]:
            local = int(local)
            fi = int(idx[local])
            ref_t = ref_slice[fi, :3, 3]
            part_t = part_poses[fi, :3, 3]
            ref_scaled = scaled_part[local] if scaled_part is not None else part_t
            resid = ref_t - ref_scaled
            comp = int(np.argmax(np.abs(resid)))
            tol_comp = TOL["trans_atol"] + TOL["trans_rtol"] * max(
                abs(float(ref_t[comp])), abs(float(ref_scaled[comp]))
            )
            issues.add(
                fi,
                f"pose_c2w_metric.translation.{('xyz')[comp]}",
                expected=float(ref_t[comp]),
                actual=float(part_t[comp]),
                abs_diff=float(abs(resid[comp])),
                tolerance=float(tol_comp),
                stage="转 shard",
                check_id=check_id,
                seq_id=part_id,
                part_id=part_id,
                global_frame_id=offset + fi,
                detail=f"scale_fit={stats.get('scale_est')}",
            )
    metrics = {
        "part_id": part_id,
        "reference": reference_label,
        "offset": int(offset),
        "n_frames": n,
        "n_sampled": int(stats.get("n", 0)),
        "scale_est": stats.get("scale_est"),
        "fit_scale": fit_scale,
        "rotation": {
            "max_abs_diff": rot.get("max_abs_elem"),
            "mean_abs_diff": rot.get("mean_abs_elem"),
            "rmse": rot.get("rmse_elem"),
            "max_angle_deg": rot.get("max_angle_deg"),
            "mean_angle_deg": rot.get("mean_angle_deg"),
            "n_bad_frames": int((rot.get("per_frame_ratio", np.zeros(0)) > 1.0).sum()),
            "ok": bool(rot_ok),
        },
        "translation": {
            "max_abs_diff": trans.get("max_abs_diff"),
            "mean_abs_diff": trans.get("mean_abs_diff"),
            "rmse": trans.get("rmse"),
            "max_l2": trans.get("max_l2"),
            "mean_l2": trans.get("mean_l2"),
            "n_bad_frames": int((trans.get("per_frame_ratio", np.zeros(0)) > 1.0).sum()),
            "ok": bool(trans_ok),
        },
        "matrix": stats.get("matrix"),
    }
    return metrics, bool(rot_ok and trans_ok)


def _coverage_from_intervals(intervals: Sequence[tuple[int, int] | None], total_ref: int) -> dict[str, Any]:
    valid = [iv for iv in intervals if iv is not None]
    if len(valid) != len(intervals):
        return {"complete": False, "covered_frames": 0, "gaps": None, "overlaps": None, "unknown_parts": len(intervals) - len(valid)}
    clipped = []
    out_of_range = 0
    for s, e in valid:
        s2, e2 = max(0, s), min(total_ref, e)
        if s < 0 or e > total_ref:
            out_of_range += 1
        if e2 > s2:
            clipped.append((s2, e2))
    merged: list[list[int]] = []
    for s, e in sorted(clipped):
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    covered = sum(e - s for s, e in merged)
    gaps = max(0, total_ref - covered)
    overlaps = max(0, sum(e - s for s, e in clipped) - covered)
    return {
        "complete": covered == total_ref and gaps == 0 and overlaps == 0 and out_of_range == 0,
        "covered_frames": int(covered),
        "reference_frames": int(total_ref),
        "gaps": int(gaps),
        "overlaps": int(overlaps),
        "out_of_range": int(out_of_range),
    }


def _step_stats(poses: np.ndarray) -> dict[str, float]:
    if len(poses) < 2:
        return {"trans_median": 0.0, "trans_p95": 0.0, "rot_median_deg": 0.0, "rot_p95_deg": 0.0}
    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1)
    rots = rotation_angle_deg(poses[:-1, :3, :3], poses[1:, :3, :3])
    return {
        "trans_median": float(np.median(steps)),
        "trans_p95": float(np.percentile(steps, 95)),
        "rot_median_deg": float(np.median(rots)),
        "rot_p95_deg": float(np.percentile(rots, 95)),
    }


def _slice_manifest_check(shard_root: Path, project_root: Path, names: Sequence[str]) -> tuple[dict[str, Any], IssueSink]:
    issues = IssueSink(names[0] if names else "slice", 0)
    train_path = shard_root / "train_manifest.json"
    val_path = shard_root / "val_manifest.json"
    index_path = shard_root / "manifest_index.json"
    if not (train_path.is_file() or val_path.is_file() or index_path.is_file()):
        return (
            make_check(
                "slice.manifest_grouping",
                "all slice parts share one manifest split (no train/val leak)",
                "format",
                "清单生成",
                "SKIP",
                message="no manifest files in shard root",
            ),
            issues,
        )
    def _names(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        raw = _load_json_file(path)
        return {_resolve_manifest_path(e, shard_root, shard_root).name for e in _manifest_entries(raw)}

    def _index_names() -> set[str]:
        if not index_path.is_file():
            return set()
        raw = _load_json_file(index_path)
        entries: list[str] = []
        if isinstance(raw, dict) and isinstance(raw.get("sequences"), list):
            for item in raw["sequences"]:
                if isinstance(item, str):
                    entries.append(item)
                elif isinstance(item, dict) and "path" in item:
                    entries.append(str(item["path"]))
        return {_resolve_manifest_path(e, shard_root, shard_root).name for e in entries}

    train_names = _names(train_path)
    val_names = _names(val_path)
    index_names = _index_names()
    holdout = _holdout_stems(project_root)
    split_map: dict[str, list[str]] = {"train": [], "val": [], "index_only": [], "holdout": [], "missing": []}
    for name in names:
        target = f"{name}.npz"
        if target in train_names:
            split_map["train"].append(name)
        elif target in val_names:
            split_map["val"].append(name)
        elif target in index_names:
            split_map["index_only"].append(name)
        elif is_holdout(name, holdout):
            split_map["holdout"].append(name)
        else:
            split_map["missing"].append(name)
    active = [k for k in ("train", "val", "index_only") if split_map[k]]
    problems: list[str] = []
    if len(active) > 1:
        problems.append(f"parts appear in multiple manifest splits: {split_map}")
    if split_map["missing"]:
        problems.append(f"parts missing from manifest: {split_map['missing']}")
    if split_map["index_only"]:
        problems.append(f"parts in manifest_index but not train/val: {split_map['index_only']}")
    if not active and split_map["holdout"]:
        status = "SKIP"
        msg = "all slice parts are holdout test sources (intentionally outside train/val)"
    else:
        status = "FAIL" if problems else "PASS"
        msg = "; ".join(problems) if problems else f"all parts in one split: {active[0] if active else 'n/a'}"
    return (
        make_check(
            "slice.manifest_grouping",
            "all slice parts share one manifest split (no train/val leak)",
            "format",
            "清单生成",
            status,
            metrics={"splits": split_map},
            message=msg,
        ),
        issues,
    )


def validate_slice_group(
    base: str,
    part_names: Sequence[str],
    layout: dict[str, Any],
    sample_spec: dict[str, Any],
    *,
    calib_path: Path | None,
    expect_fps: float | None,
    max_issues: int,
    reference_npz: Path | None = None,
) -> dict[str, Any]:
    """Validate one ``<base>_p1..<base>_pN`` slice group end-to-end."""
    shard_root: Path = layout["shard_root"]
    frames_root: Path = layout["frames_root"]
    teacher_outputs: Path = layout["teacher_outputs"]
    student_root: Path = layout["student_root"]
    project_root: Path = layout["project_root"]
    unsplit_root: Path = layout["unsplit_root"]

    issues = IssueSink(base, max_issues)
    checks: list[dict[str, Any]] = []
    conv: dict[str, Any] = {}

    # union of all part ids from shards + per-part dirs, filtered to this base
    name_set: set[str] = set()
    for name in part_names:
        parsed = split_slice_name(name)
        if parsed and parsed[0] == base:
            name_set.add(name)
    for p in shard_part_files(shard_root, base):
        name_set.add(p.stem)
    for root in (frames_root, teacher_outputs, student_root):
        if root.is_dir():
            for d in root.iterdir():
                if d.is_dir():
                    parsed = split_slice_name(d.name)
                    if parsed and parsed[0] == base:
                        name_set.add(d.name)

    ordered = sorted(name_set, key=lambda n: (split_slice_name(n) or (n, 10**9))[1])
    part_info: list[dict[str, Any]] = []
    for name in ordered:
        parsed = split_slice_name(name)
        index = parsed[1] if parsed else None
        shard_path = shard_root / f"{name}.npz"
        shard = load_shard(shard_path, need_depth=False) if shard_path.is_file() else None
        poses = None
        if shard is not None and shard.get("poses") is not None:
            try:
                poses, _ = normalize_pose_batch(shard["poses"])
            except Exception:
                poses = None
        frames_dir = frames_root / name
        frames_files = _list_frame_files(frames_dir)
        teacher_dir = teacher_outputs / name
        part_info.append(
            {
                "seq_id": name,
                "index": index,
                "shard_path": str(shard_path),
                "shard_exists": shard_path.is_file(),
                "shard": shard,
                "poses": poses,
                "n_frames": int(len(poses)) if poses is not None else None,
                "frames_dir": str(frames_dir) if frames_dir.is_dir() else None,
                "frames_files": frames_files,
                "frames_count": len(frames_files) if frames_dir.is_dir() else None,
                "teacher_dir": str(teacher_dir) if teacher_dir.is_dir() else None,
                "student_dir": str(student_root / name) if (student_root / name).is_dir() else None,
            }
        )

    # ---- numbering / base duplicate / shard presence -------------------------
    indices = [p["index"] for p in part_info if p["index"] is not None]
    expected_indices = list(range(1, (max(indices) if indices else 0) + 1))
    number_problems: list[str] = []
    if sorted(indices) != expected_indices:
        missing = sorted(set(expected_indices) - set(indices))
        number_problems.append(f"part indices {sorted(indices)} are not contiguous 1..{max(indices) if indices else 0}; missing={missing}")
    missing_shards = [p["seq_id"] for p in part_info if not p["shard_exists"]]
    if missing_shards:
        number_problems.append(f"missing shard files: {missing_shards}")
    checks.append(
        make_check(
            "slice.parts_numbering",
            "slice parts are contiguous p1..pK with existing shard files",
            "sequence",
            "转 shard",
            "FAIL" if number_problems else "PASS",
            metrics={"parts": [p["seq_id"] for p in part_info], "indices": indices},
            message="; ".join(number_problems) if number_problems else f"{len(part_info)} contiguous part(s)",
        )
    )
    base_file = shard_root / f"{base}.npz"
    checks.append(
        make_check(
            "slice.no_base_duplicate",
            f"unsplit {base}.npz does not coexist with {base}_pN parts in processed dir",
            "format",
            "清单生成",
            "FAIL" if base_file.is_file() else "PASS",
            metrics={"base_shard": str(base_file) if base_file.is_file() else None},
            message=(
                "base shard and its parts coexist -> duplicate frame supervision risk (move base to processed_unsplit)"
                if base_file.is_file()
                else "no base/parts duplication"
            ),
        )
    )
    if base_file.is_file():
        issues.add(
            None,
            "shard.base_and_parts_coexist",
            expected="only parts or base",
            actual=f"{base}.npz + {len(part_info)} part(s)",
            stage="清单生成",
            check_id="slice.no_base_duplicate",
        )
    mcheck, _ = _slice_manifest_check(shard_root, project_root, ordered)
    checks.append(mcheck)

    # ---- mode detection -------------------------------------------------------
    independent = any(p["frames_dir"] or p["teacher_dir"] for p in part_info)
    mode = "independent_teacher_segments" if independent else "split_trajectory"
    conv["mode"] = mode
    conv["part_count"] = len(part_info)
    total_frames = int(sum(p["n_frames"] or 0 for p in part_info))

    def _group_student_checks(shard_for_student: dict[str, Any] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        base_student_dir = student_root / base
        if (base_student_dir / "trajectory.npz").is_file() or (base_student_dir / "trajectory.csv").is_file():
            st_checks, st_conv, st_n = compare_student_outputs(
                base,
                base_student_dir,
                shard_for_student,
                None,
                calib_path,
                issues,
                sample_spec,
                expect_fps,
            )
            out.extend(st_checks)
            conv.update({f"student_{k}": v for k, v in st_conv.items()})
            conv["student_frames"] = st_n
        return out

    # ========================= independent teacher segments ====================
    if independent:
        # per-part frame dir vs shard count
        count_problems = []
        for p in part_info:
            if p["frames_count"] is not None and p["n_frames"] is not None and p["frames_count"] != p["n_frames"]:
                count_problems.append(f"{p['seq_id']}: frames {p['frames_count']} != shard {p['n_frames']}")
        checks.append(
            make_check(
                "slice.part_frame_counts",
                "each independent segment frames dir count == shard frame count",
                "sequence",
                "抽帧/转 shard",
                "FAIL" if count_problems else "PASS",
                metrics={p["seq_id"]: {"frames_dir": p["frames_count"], "shard": p["n_frames"]} for p in part_info},
                message="; ".join(count_problems) if count_problems else "per-part counts align",
            )
        )
        # overlap detection between adjacent parts (frames are duplicated between teacher sessions)
        overlaps: list[dict[str, Any]] = []
        overlap_values: list[int | None] = []
        for prev, nxt in zip(part_info, part_info[1:]):
            if prev["frames_files"] and nxt["frames_files"]:
                res = detect_overlap_frames(prev["frames_files"], nxt["frames_files"])
                res.update({"prev": prev["seq_id"], "next": nxt["seq_id"]})
            else:
                res = {"overlap": None, "method": "no_frames_dir", "prev": prev["seq_id"], "next": nxt["seq_id"]}
            overlaps.append(res)
            overlap_values.append(res.get("overlap"))
        ov_problems: list[str] = []
        int_values = [v for v in overlap_values if isinstance(v, int)]
        if overlap_values:
            if any(v is None for v in overlap_values) and int_values:
                ov_problems.append(f"overlap detected on some boundaries only: {overlap_values}")
            elif int_values and len(set(int_values)) > 1 and len(int_values) == len(overlap_values):
                ov_problems.append(f"inconsistent overlap counts: {overlap_values}")
            elif int_values and len(set(int_values)) > 1:
                ov_problems.append(f"inconsistent overlap counts: {overlap_values}")
        ov_status = "FAIL" if ov_problems else ("PASS" if int_values and len(int_values) == len(overlap_values) else "SKIP")
        checks.append(
            make_check(
                "slice.overlap",
                "adjacent teacher segments overlap frames are identical (md5/pixel probe)",
                "sequence",
                "抽帧/教师推理",
                ov_status,
                metrics={"boundaries": overlaps},
                message=(
                    "; ".join(ov_problems)
                    if ov_problems
                    else (
                        f"detected overlap={int_values[0]} frame(s) on {len(int_values)} boundary(ies)"
                        if int_values
                        else "no deterministic overlap detected (could be overlap=0 or re-encoded frames)"
                    )
                ),
            )
        )
        # full frames coverage / mapping if original full frame folder is still available
        full_dir = _full_frames_dir(frames_root, base)
        if full_dir is not None and all(p["frames_files"] for p in part_info):
            full_files = _list_frame_files(full_dir)
            full_count = len(full_files)
            cov_problems: list[str] = []
            mapping_checked = 0
            mapping_bad = 0
            sample_checks = 0
            effective_overlaps: list[int] = []
            if all(isinstance(v, int) for v in overlap_values):
                effective_overlaps = [int(v) for v in overlap_values]  # type: ignore[arg-type]
            elif sum(len(p["frames_files"]) for p in part_info) == full_count:
                effective_overlaps = [0] * max(0, len(part_info) - 1)
            else:
                cov_problems.append(
                    "overlap count unknown and total part frames "
                    f"{sum(len(p['frames_files']) for p in part_info)} != full frames {full_count}"
                )
            if not cov_problems:
                unique = sum(len(p["frames_files"]) for p in part_info) - sum(effective_overlaps)
                if unique != full_count:
                    cov_problems.append(f"sum(parts)-overlaps = {unique} != full frames dir {full_count}")
                starts: list[int] = []
                cursor = 0
                for i, p in enumerate(part_info):
                    starts.append(cursor)
                    cursor += len(p["frames_files"]) - (effective_overlaps[i] if i < len(effective_overlaps) else 0)
                for i, p in enumerate(part_info):
                    n = len(p["frames_files"])
                    start = starts[i]
                    sample_pos = sorted(
                        set(
                            [0, n - 1, n // 2]
                            + ([effective_overlaps[i - 1]] if i > 0 and i - 1 < len(effective_overlaps) else [])
                            + ([n - 1 - effective_overlaps[i]] if i < len(effective_overlaps) and n - 1 - effective_overlaps[i] >= 0 else [])
                        )
                    )
                    for local in sample_pos:
                        g = start + local
                        if not (0 <= g < full_count):
                            mapping_bad += 1
                            continue
                        ok, info = _frame_files_close(p["frames_files"][local], full_files[g])
                        sample_checks += 1
                        if not ok:
                            mapping_bad += 1
                            if mapping_bad <= 20:
                                issues.add(
                                    local,
                                    "slice.frame_mapping",
                                    expected=full_files[g].name,
                                    actual=p["frames_files"][local].name,
                                    stage="抽帧",
                                    check_id="slice.coverage_full_frames",
                                    seq_id=p["seq_id"],
                                    part_id=p["seq_id"],
                                    global_frame_id=g,
                                    detail=str(info),
                                )
                mapping_checked = sample_checks
            checks.append(
                make_check(
                    "slice.coverage_full_frames",
                    "independent segments cover the original full frames dir without gaps/duplicates",
                    "sequence",
                    "抽帧",
                    "FAIL" if (cov_problems or mapping_bad) else "PASS",
                    tolerance={"image_max_abs": TOL["image_max_abs"], "image_mean_abs": TOL["image_mean_abs"]},
                    metrics={
                        "full_frames_dir": str(full_dir),
                        "full_frames": full_count,
                        "part_frames": [len(p["frames_files"]) for p in part_info],
                        "overlaps": effective_overlaps,
                        "sampled_frame_checks": mapping_checked,
                        "bad_mappings": mapping_bad,
                    },
                    message=(
                        "; ".join(cov_problems) + (f"; {mapping_bad} mapped frame(s) differ" if mapping_bad else "")
                        if (cov_problems or mapping_bad)
                        else f"coverage and sampled mapping ok ({mapping_checked} frames)"
                    ),
                )
            )
        else:
            checks.append(
                make_check(
                    "slice.coverage_full_frames",
                    "independent segments cover the original full frames dir without gaps/duplicates",
                    "sequence",
                    "抽帧",
                    "SKIP",
                    message="full frames dir not found (or per-part frames missing); overlap probe only",
                )
            )
        checks.append(
            make_check(
                "slice.cross_part_pose",
                "cross-part pose equality for independent teacher segments",
                "convention",
                "教师推理",
                "INFO",
                metrics={"mode": mode, "note": "each segment has its own teacher world frame/scale; compare frames + stitcher instead"},
                message="not applicable: independent teacher segments do not share a world frame; overlap frames are checked at image level",
            )
        )
        # stitched student trajectory at outputs/odom/<base>/
        st_checks = _group_student_checks(None)
        checks.extend(st_checks)
        base_student_dir = student_root / base
        stitch_report_path = base_student_dir / "stitch_report.json"
        if stitch_report_path.is_file():
            try:
                sr = json.loads(stitch_report_path.read_text(encoding="utf-8-sig"))
                sr_problems: list[str] = []
                sr_overlap = sr.get("overlap")
                if overlaps and int_values and isinstance(sr_overlap, int):
                    if sr_overlap != int_values[0]:
                        sr_problems.append(f"stitch_report.overlap={sr_overlap} != detected {int_values[0]}")
                elif overlaps and sr_overlap is not None and all(v is None for v in overlap_values):
                    pass
                expected_unique = None
                if all(isinstance(v, int) for v in overlap_values):
                    expected_unique = sum(p["n_frames"] or 0 for p in part_info) - sum(int(v) for v in overlap_values)  # type: ignore[arg-type]
                sr_num = sr.get("num_frames")
                st_frames = conv.get("student_frames")
                if expected_unique is not None and isinstance(sr_num, int) and sr_num != expected_unique:
                    sr_problems.append(f"stitch_report.num_frames={sr_num} != expected unique {expected_unique}")
                if isinstance(sr_num, int) and st_frames is not None and sr_num != st_frames:
                    sr_problems.append(f"stitch_report.num_frames={sr_num} != stitched trajectory N={st_frames}")
                checks.append(
                    make_check(
                        "slice.stitch_report",
                        "stitch_report.json overlap/num_frames match segments and stitched trajectory",
                        "timestamp",
                        "学生推理",
                        "FAIL" if sr_problems else "PASS",
                        metrics={
                            "report_overlap": sr_overlap,
                            "detected_overlap": int_values[0] if int_values else None,
                            "report_num_frames": sr_num,
                            "expected_unique_frames": expected_unique,
                            "stitched_frames": st_frames,
                        },
                        message="; ".join(sr_problems) if sr_problems else "stitch report consistent",
                    )
                )
            except Exception as exc:
                checks.append(
                    make_check(
                        "slice.stitch_report",
                        "stitch_report.json overlap/num_frames match segments and stitched trajectory",
                        "timestamp",
                        "学生推理",
                        "FAIL",
                        message=f"unreadable stitch_report.json: {type(exc).__name__}: {exc}",
                    )
                )
        elif base_student_dir.is_dir():
            checks.append(
                make_check(
                    "slice.stitch_report",
                    "stitch_report.json overlap/num_frames match segments and stitched trajectory",
                    "timestamp",
                    "学生推理",
                    "SKIP",
                    message="stitch_report.json not found next to stitched trajectory",
                )
            )

    # ========================= split copies of one trajectory ==================
    else:
        # ---- locate reference: unsplit shard (exact) or full teacher output ---
        reference: dict[str, Any] | None = None
        candidates: list[Path] = [
            shard_root / f"{base}.npz",
            unsplit_root / f"{base}.npz",
            shard_root.parent / "processed_unsplit" / f"{base}.npz",
        ]
        if reference_npz is not None and Path(reference_npz).stem == base:
            candidates.append(Path(reference_npz))
        for cand in candidates:
            if cand.is_file():
                reference = {"type": "unsplit_shard", "path": str(cand)}
                break
        if reference is None and (teacher_outputs / base / "manifest.json").is_file():
            reference = {"type": "teacher_full", "path": str(teacher_outputs / base)}
        conv["reference"] = reference

        ref_shard_data: dict[str, Any] | None = None
        ref_poses: np.ndarray | None = None
        ref_intr: np.ndarray | None = None
        ref_scale_valid: bool | None = None
        ref_teacher: dict[str, Any] | None = None
        ref_teacher_poses: np.ndarray | None = None
        ref_label = ""

        if reference and reference["type"] == "unsplit_shard":
            ref_path = Path(reference["path"])
            ref_shard_data = load_shard(ref_path, need_depth=False)
            if ref_shard_data.get("poses") is not None:
                ref_poses, _ = normalize_pose_batch(ref_shard_data["poses"])
                ref_intr = ref_shard_data.get("intrinsics")
                ref_scale_valid = ref_shard_data.get("scale_valid")
            ref_label = f"unsplit_shard:{ref_path}"
        elif reference and reference["type"] == "teacher_full":
            ref_teacher = load_teacher_sequence(Path(reference["path"]))
            if ref_teacher.get("poses") is not None:
                ref_teacher_poses, _ = normalize_pose_batch(ref_teacher["poses"])
            ref_label = f"teacher_full:{reference['path']}"

        if reference is None:
            checks.append(
                make_check(
                    "slice.exact_reference",
                    "slice group has an unsplit shard or full teacher output reference",
                    "numeric",
                    "转 shard",
                    "SKIP",
                    metrics={
                        "searched": [str(unsplit_root / f"{base}.npz"), str(teacher_outputs / base)],
                    },
                    message=(
                        "no unsplit shard / full teacher output / reference found; exact slice equality not "
                        "verifiable, running internal boundary + contract checks only (pass --unsplit-root "
                        "or --reference-npz to enable exact comparison)"
                    ),
                )
            )
        elif reference["type"] == "unsplit_shard" and ref_poses is None:
            checks.append(
                make_check(
                    "slice.exact_reference",
                    "unsplit shard reference readable",
                    "numeric",
                    "转 shard",
                    "FAIL",
                    metrics={"reference": reference},
                    message=f"reference shard cannot be read: {reference['path']}",
                )
            )
        elif reference["type"] == "teacher_full" and ref_teacher_poses is None:
            checks.append(
                make_check(
                    "slice.exact_reference",
                    "full teacher output reference readable",
                    "numeric",
                    "教师推理",
                    "FAIL",
                    metrics={"reference": reference},
                    message=f"full teacher output cannot be read: {reference['path']}",
                )
            )
        else:
            ref_frames = (
                len(ref_poses)
                if ref_poses is not None
                else (len(ref_teacher_poses) if ref_teacher_poses is not None else 0)
            )
            checks.append(
                make_check(
                    "slice.exact_reference",
                    "slice exact reference resolved",
                    "numeric",
                    "转 shard",
                    "PASS",
                    metrics={"reference": reference, "frames": int(ref_frames)},
                    message=f"using reference: {ref_label}",
                )
            )

        # ---- per-part vs unsplit shard reference ------------------------------
        offsets: list[int | None] = []
        intervals: list[tuple[int, int] | None] = []
        expected_off = 0
        part_scales: list[tuple[str, float]] = []
        part_scale_valid: list[tuple[str, bool | None]] = []
        ref_total = int(len(ref_poses)) if ref_poses is not None else None

        if reference and reference["type"] == "unsplit_shard" and ref_poses is not None:
            for p in part_info:
                name = p["seq_id"]
                poses = p["poses"]
                if poses is None or len(poses) == 0:
                    checks.append(
                        make_check(
                            f"slice.part_{name}.poses_vs_reference",
                            "slice part poses exactly equal reference slice",
                            "numeric",
                            "转 shard",
                            "FAIL",
                            message="part poses unavailable",
                        )
                    )
                    offsets.append(None)
                    intervals.append(None)
                    continue
                det_off, off_src = _find_slice_offset(poses, ref_poses, expected_off, sample_spec)
                used_off = det_off if det_off is not None else (expected_off if expected_off + len(poses) <= ref_total else None)  # type: ignore[operator]
                check_id = f"slice.part_{name}.poses_vs_reference"
                if used_off is None:
                    checks.append(
                        make_check(
                            check_id,
                            "slice part poses exactly equal reference slice",
                            "numeric",
                            "转 shard",
                            "FAIL",
                            metrics={"expected_offset": expected_off, "detected_offset": det_off, "offset_source": off_src},
                            message="part cannot be located inside reference poses (size mismatch or re-anchored)",
                        )
                    )
                    issues.add(
                        None,
                        "slice.offset",
                        expected=expected_off,
                        actual=det_off,
                        stage="转 shard",
                        check_id=check_id,
                        seq_id=name,
                        part_id=name,
                    )
                    offsets.append(None)
                    intervals.append(None)
                    expected_off += len(poses)
                    continue
                metrics, ok = _slice_pose_compare(
                    name,
                    poses,
                    ref_poses,
                    used_off,
                    sample_spec,
                    issues,
                    check_id,
                    fit_scale=False,
                    reference_label=ref_label,
                )
                metrics.update(
                    {
                        "expected_offset": expected_off,
                        "detected_offset": det_off,
                        "offset_source": off_src,
                        "offset_match": bool(det_off == expected_off),
                    }
                )
                checks.append(
                    make_check(
                        check_id,
                        "slice part poses [4,4] exactly equal reference slice (no scale fit)",
                        "numeric",
                        "转 shard",
                        "PASS" if ok else "FAIL",
                        tolerance={
                            "rot_elem_atol": TOL["rot_elem_atol"],
                            "rot_angle_deg": TOL["rot_angle_deg"],
                            "trans_atol": TOL["trans_atol"],
                            "trans_rtol": TOL["trans_rtol"],
                        },
                        metrics=metrics,
                        message=(
                            f"offset={used_off} ({'expected' if det_off == expected_off else off_src}), "
                            f"rot_max={metrics['rotation']['max_abs_diff']}, "
                            f"trans_max={metrics['translation']['max_abs_diff']}"
                        ),
                    )
                )
                offsets.append(used_off)
                intervals.append((used_off, used_off + len(poses)))
                expected_off += len(poses)
                p["_used_offset"] = used_off

                # intrinsics slice equality
                part_intr = p["shard"].get("intrinsics") if p["shard"] else None
                if part_intr is not None and ref_intr is not None and used_off + len(poses) <= len(ref_intr):
                    idx_i = sample_indices(len(poses), sample_spec)
                    diff = np.abs(part_intr[idx_i] - ref_intr[used_off + idx_i])
                    tol = TOL["intr_atol"] + TOL["intr_rtol"] * np.maximum(
                        np.abs(part_intr[idx_i]), np.abs(ref_intr[used_off + idx_i])
                    )
                    ratio = (diff / tol).max(axis=1)
                    bad = np.where(ratio > 1.0)[0]
                    for local in bad[:30]:
                        local = int(local)
                        fi = int(idx_i[local])
                        comp = int(np.argmax(diff[local] / tol[local]))
                        issues.add(
                            fi,
                            f"intrinsics.{('fx', 'fy', 'cx', 'cy')[comp]}",
                            expected=float(ref_intr[used_off + fi, comp]),
                            actual=float(part_intr[fi, comp]),
                            abs_diff=float(diff[local, comp]),
                            tolerance=float(tol[local, comp]),
                            stage="转 shard",
                            check_id=f"slice.part_{name}.intrinsics_vs_reference",
                            seq_id=name,
                            part_id=name,
                            global_frame_id=used_off + fi,
                        )
                    checks.append(
                        make_check(
                            f"slice.part_{name}.intrinsics_vs_reference",
                            "slice part intrinsics equal reference slice",
                            "numeric",
                            "转 shard",
                            "PASS" if len(bad) == 0 else "FAIL",
                            tolerance={"atol_px": TOL["intr_atol"], "rtol": TOL["intr_rtol"]},
                            metrics={
                                **_abs_stats(diff),
                                "n_bad_frames": len(bad),
                                "offset": used_off,
                            },
                        )
                    )
                part_scale_valid.append((name, p["shard"].get("scale_valid") if p["shard"] else None))

            # order check
            if all(o is not None for o in offsets):
                expected_offsets = []
                cur = 0
                for p in part_info:
                    expected_offsets.append(cur)
                    cur += p["n_frames"] or 0
                order_problems = [
                    f"{p['seq_id']}: expected offset {e}, detected {o}"
                    for p, e, o in zip(part_info, expected_offsets, offsets)
                    if o != e
                ]
                checks.append(
                    make_check(
                        "slice.order",
                        "slice part order follows reference timeline (cumulative offsets)",
                        "sequence",
                        "转 shard",
                        "FAIL" if order_problems else "PASS",
                        metrics={"expected_offsets": expected_offsets, "detected_offsets": offsets},
                        message="; ".join(order_problems) if order_problems else "parts are in timeline order",
                    )
                )
            # coverage check
            if ref_total is not None:
                cov = _coverage_from_intervals(intervals, ref_total)
                total_parts = sum(p["n_frames"] or 0 for p in part_info)
                cov_problems: list[str] = []
                if not cov.get("complete"):
                    cov_problems.append(
                        f"covered={cov.get('covered_frames')}/{ref_total}, gaps={cov.get('gaps')}, "
                        f"overlaps={cov.get('overlaps')}, unknown_parts={cov.get('unknown_parts', 0)}"
                    )
                if total_parts != ref_total:
                    cov_problems.append(f"sum(part frames)={total_parts} != reference frames {ref_total}")
                checks.append(
                    make_check(
                        "slice.coverage",
                        "slice parts fully cover reference trajectory without gaps/duplicates",
                        "sequence",
                        "转 shard",
                        "FAIL" if cov_problems else "PASS",
                        metrics={
                            **cov,
                            "sum_part_frames": total_parts,
                            "reference_frames": ref_total,
                        },
                        message="; ".join(cov_problems) if cov_problems else f"exact cover of {ref_total} frames",
                    )
                )
                if not cov.get("complete"):
                    issues.add(
                        None,
                        "slice.coverage",
                        expected=f"cover 0..{ref_total}",
                        actual={"covered": cov.get("covered_frames"), "gaps": cov.get("gaps"), "overlaps": cov.get("overlaps")},
                        stage="转 shard",
                        check_id="slice.coverage",
                    )
            # scale_valid consistency
            sv_values = [v for _, v in part_scale_valid if v is not None]
            if ref_scale_valid is not None:
                mismatched_sv = [n for n, v in part_scale_valid if v is not None and bool(v) != bool(ref_scale_valid)]
                checks.append(
                    make_check(
                        "slice.scale_valid_consistency",
                        "slice parts scale_valid matches reference shard",
                        "convention",
                        "转 shard",
                        "FAIL" if mismatched_sv else "PASS",
                        metrics={"reference_scale_valid": ref_scale_valid, "parts": dict(part_scale_valid)},
                        message=f"mismatched parts: {mismatched_sv}" if mismatched_sv else "scale_valid consistent",
                    )
                )

        # ---- per-part vs full teacher output reference ------------------------
        elif reference and reference["type"] == "teacher_full" and ref_teacher is not None and ref_teacher_poses is not None:
            manifest = ref_teacher.get("manifest") or {}
            declared_conv = str(manifest.get("pose_convention", "") or "").strip().upper()
            expected_mapping = "inverse" if declared_conv == "W2C" else "identity"
            cands = transform_pose_candidates(ref_teacher_poses)
            # probe mapping on first part if available
            probe_part = next((p for p in part_info if p["poses"] is not None and len(p["poses"]) > 0), None)
            detected_mapping = expected_mapping
            if probe_part is not None:
                n_probe = len(probe_part["poses"])
                idx_probe = sample_indices(n_probe, sample_spec)
                best_name = expected_mapping
                best_score = float("inf")
                for name_c, arr_c in cands.items():
                    if not np.isfinite(arr_c).all() or n_probe > len(arr_c):
                        continue
                    st = compare_pose_batches(probe_part["poses"], arr_c[:n_probe], idx_probe, fit_scale=True)
                    if st.get("n", 0) == 0:
                        continue
                    score = st["rotation"]["max_angle_deg"] + 1000.0 * st["translation"]["mean_l2"] / max(
                        1.0, float(np.linalg.norm(probe_part["poses"][:, :3, 3]))
                    )
                    if score < best_score:
                        best_score, best_name = score, name_c
                detected_mapping = best_name
            conv["teacher_full_mapping"] = {
                "declared_pose_convention": declared_conv or None,
                "expected_mapping": expected_mapping,
                "detected_mapping": detected_mapping,
            }
            checks.append(
                make_check(
                    "slice.teacher_full_mapping",
                    "teacher full output -> slice shard pose mapping probe",
                    "convention",
                    "转 shard",
                    "PASS" if detected_mapping == expected_mapping else "FAIL",
                    metrics={"declared": declared_conv or None, "expected": expected_mapping, "detected": detected_mapping},
                    message=f"expected={expected_mapping}, detected={detected_mapping}",
                )
            )
            mapped = cands.get(expected_mapping, ref_teacher_poses)
            ref_total = len(mapped)
            expected_off = 0
            for p in part_info:
                name = p["seq_id"]
                poses = p["poses"]
                if poses is None or len(poses) == 0:
                    checks.append(
                        make_check(
                            f"slice.part_{name}.poses_vs_teacher",
                            "slice part poses match full teacher slice (up to isotropic scale)",
                            "numeric",
                            "转 shard",
                            "FAIL",
                            message="part poses unavailable",
                        )
                    )
                    offsets.append(None)
                    intervals.append(None)
                    continue
                if expected_off + len(poses) > ref_total:
                    checks.append(
                        make_check(
                            f"slice.part_{name}.poses_vs_teacher",
                            "slice part poses match full teacher slice (up to isotropic scale)",
                            "numeric",
                            "转 shard",
                            "FAIL",
                            metrics={"offset": expected_off, "part_frames": len(poses), "reference_frames": ref_total},
                            message="part extends beyond full teacher output frame count",
                        )
                    )
                    offsets.append(None)
                    intervals.append(None)
                    expected_off += len(poses)
                    continue
                check_id = f"slice.part_{name}.poses_vs_teacher"
                metrics, ok = _slice_pose_compare(
                    name,
                    poses,
                    mapped,
                    expected_off,
                    sample_spec,
                    issues,
                    check_id,
                    fit_scale=True,
                    reference_label=ref_label,
                )
                metrics["expected_offset"] = expected_off
                # _slice_pose_compare fits scale as ref/cand (= teacher/shard); report
                # the conversion factor shard/teacher so it matches convert_v2_npz.py.
                _se = metrics.get("scale_est")
                if _se:
                    metrics["scale_est_teacher_over_shard"] = float(_se)
                    metrics["scale_est"] = float(1.0 / _se)
                    metrics["scale_definition"] = "shard_translation / teacher_translation"
                checks.append(
                    make_check(
                        check_id,
                        "slice part poses match full teacher slice (rotation exact, translation isotropic scale)",
                        "numeric",
                        "转 shard",
                        "PASS" if ok else "FAIL",
                        tolerance={
                            "rot_elem_atol": TOL["rot_elem_atol"],
                            "rot_angle_deg": TOL["rot_angle_deg"],
                            "trans_atol": TOL["trans_atol"],
                            "trans_rtol": TOL["trans_rtol"],
                            "scale_anisotropy_rel": TOL["scale_anisotropy_atol"],
                        },
                        metrics=metrics,
                        message=(
                            f"offset={expected_off}, scale={metrics.get('scale_est')}, "
                            f"rot_max={metrics['rotation']['max_abs_diff']}, trans_max={metrics['translation']['max_abs_diff']}"
                        ),
                    )
                )
                offsets.append(expected_off)
                intervals.append((expected_off, expected_off + len(poses)))
                if metrics.get("scale_est") is not None:
                    part_scales.append((name, float(metrics["scale_est"])))
                part_intr = p["shard"].get("intrinsics") if p["shard"] else None
                tref_intr = ref_teacher.get("intrinsics")
                if part_intr is not None and tref_intr is not None and expected_off + len(poses) <= len(tref_intr):
                    idx_i = sample_indices(len(poses), sample_spec)
                    diff = np.abs(part_intr[idx_i] - tref_intr[expected_off + idx_i])
                    tol = TOL["intr_atol"] + TOL["intr_rtol"] * np.maximum(
                        np.abs(part_intr[idx_i]), np.abs(tref_intr[expected_off + idx_i])
                    )
                    ratio = (diff / tol).max(axis=1)
                    bad = np.where(ratio > 1.0)[0]
                    checks.append(
                        make_check(
                            f"slice.part_{name}.intrinsics_vs_teacher",
                            "slice part intrinsics match full teacher intrinsics slice",
                            "numeric",
                            "转 shard",
                            "PASS" if len(bad) == 0 else "FAIL",
                            tolerance={"atol_px": TOL["intr_atol"], "rtol": TOL["intr_rtol"]},
                            metrics={**_abs_stats(diff), "n_bad_frames": len(bad), "offset": expected_off},
                        )
                    )
                expected_off += len(poses)
            total_parts = sum(p["n_frames"] or 0 for p in part_info)
            cov_problems = []
            if total_parts != ref_total:
                cov_problems.append(f"sum(part frames)={total_parts} != teacher full frames {ref_total}")
            cov = _coverage_from_intervals(intervals, ref_total)
            if not cov.get("complete"):
                cov_problems.append(f"coverage gaps/overlaps: {cov}")
            checks.append(
                make_check(
                    "slice.coverage",
                    "slice parts cover full teacher output exactly once",
                    "sequence",
                    "转 shard",
                    "FAIL" if cov_problems else "PASS",
                    metrics={**cov, "sum_part_frames": total_parts, "teacher_frames": ref_total},
                    message="; ".join(cov_problems) if cov_problems else f"exact cover of {ref_total} teacher frames",
                )
            )
            if len(part_scales) >= 2:
                vals = [s for _, s in part_scales]
                spread = (max(vals) - min(vals)) / max(abs(float(np.mean(vals))), 1e-12)
                checks.append(
                    make_check(
                        "slice.scale_consistency",
                        "all parts use the same isotropic metric scale relative to full teacher",
                        "convention",
                        "转 shard",
                        "PASS" if spread <= TOL["scale_rel_atol"] else "FAIL",
                        tolerance={"scale_rel_atol": TOL["scale_rel_atol"]},
                        metrics={"parts": dict(part_scales), "relative_spread": float(spread)},
                        message=f"relative scale spread={spread:.3g}",
                    )
                )

        # ---- internal continuity (always for split trajectory) ----------------
        boundary_problems: list[str] = []
        boundary_metrics: list[dict[str, Any]] = []
        for prev, nxt in zip(part_info, part_info[1:]):
            if prev["poses"] is None or nxt["poses"] is None or len(prev["poses"]) < 2 or len(nxt["poses"]) < 2:
                continue
            ps, ns = _step_stats(prev["poses"]), _step_stats(nxt["poses"])
            dT = np.linalg.inv(prev["poses"][-1]) @ nxt["poses"][0]
            btrans = float(np.linalg.norm(dT[:3, 3]))
            brot = float(rotation_angle_deg(np.eye(3)[None], dT[:3, :3][None])[0])
            p95_t = max(ps["trans_p95"], ns["trans_p95"])
            p95_r = max(ps["rot_p95_deg"], ns["rot_p95_deg"])
            t_limit = max(5.0 * p95_t, 0.05)
            r_limit = max(5.0 * p95_r, 5.0)
            next_first_identity = bool(float(np.abs(nxt["poses"][0] - np.eye(4)).max()) <= 1e-5)
            prev_last_dev = float(np.abs(prev["poses"][-1] - np.eye(4)).max())
            prev_world_norm = float(np.linalg.norm(prev["poses"][-1, :3, 3]))
            reset = bool(next_first_identity and prev_last_dev > 1e-3 and prev_world_norm > 0.05)
            ok = (not reset) and btrans <= t_limit and brot <= r_limit
            entry = {
                "prev": prev["seq_id"],
                "next": nxt["seq_id"],
                "boundary_translation_m": btrans,
                "boundary_rotation_deg": brot,
                "within_part_trans_p95": p95_t,
                "within_part_rot_p95_deg": p95_r,
                "trans_limit_m": t_limit,
                "rot_limit_deg": r_limit,
                "world_frame_reset_detected": reset,
                "ok": bool(ok),
            }
            boundary_metrics.append(entry)
            if not ok:
                why = []
                if reset:
                    why.append("next part first pose is identity while previous part ended elsewhere -> part re-anchored")
                if btrans > t_limit:
                    why.append(f"boundary step {btrans:.3f}m > limit {t_limit:.3f}m")
                if brot > r_limit:
                    why.append(f"boundary rot {brot:.3f}deg > limit {r_limit:.3f}deg")
                boundary_problems.append(f"{prev['seq_id']}->{nxt['seq_id']}: " + ", ".join(why))
                issues.add(
                    0,
                    "slice.boundary_pose",
                    expected=f"trans<={t_limit:.3f}m, rot<={r_limit:.3f}deg, no re-anchor",
                    actual=f"trans={btrans:.4f}m, rot={brot:.4f}deg, reset={reset}",
                    abs_diff=btrans,
                    tolerance=t_limit,
                    stage="转 shard",
                    check_id="slice.boundary_continuity",
                    seq_id=nxt["seq_id"],
                    part_id=nxt["seq_id"],
                )
        checks.append(
            make_check(
                "slice.boundary_continuity",
                "adjacent slice boundary poses continue in the same world frame (no reset/gap/order flip)",
                "numeric",
                "转 shard",
                "FAIL" if boundary_problems else "PASS",
                metrics={"boundaries": boundary_metrics},
                message="; ".join(boundary_problems) if boundary_problems else "boundary poses continuous",
            )
        )
        # full frames dir count (if present)
        full_dir = _full_frames_dir(frames_root, base)
        if full_dir is not None:
            full_count = len(_list_frame_files(full_dir))
            checks.append(
                make_check(
                    "slice.frames_reference_count",
                    "sum(slice frames) equals full frames dir count",
                    "sequence",
                    "抽帧",
                    "PASS" if full_count == total_frames else "FAIL",
                    metrics={"full_frames_dir": str(full_dir), "full_frames": full_count, "sum_part_frames": total_frames},
                    message=f"full={full_count}, parts sum={total_frames}",
                )
            )
        else:
            checks.append(
                make_check(
                    "slice.frames_reference_count",
                    "sum(slice frames) equals full frames dir count",
                    "sequence",
                    "抽帧",
                    "SKIP",
                    message="full frames dir not found; reference shard/teacher checks apply",
                )
            )
        # intrinsics / scale_valid consistency across parts
        intr_ref = None
        intr_mismatch: list[str] = []
        for p in part_info:
            si = p["shard"].get("intrinsics") if p["shard"] else None
            if si is None or len(si) == 0:
                continue
            if intr_ref is None:
                intr_ref = np.asarray(si[0], dtype=np.float64)
                continue
            diff = np.abs(np.asarray(si[0], dtype=np.float64) - intr_ref)
            tol = TOL["intr_atol"] + TOL["intr_rtol"] * np.maximum(np.abs(si[0]), np.abs(intr_ref))
            if np.any(diff > tol):
                intr_mismatch.append(p["seq_id"])
        checks.append(
            make_check(
                "slice.intrinsics_consistency",
                "all slice parts share identical camera intrinsics (same source camera/canvas)",
                "convention",
                "转 shard",
                "FAIL" if intr_mismatch else "PASS",
                metrics={"reference_intrinsics": intr_ref.tolist() if intr_ref is not None else None, "mismatched_parts": intr_mismatch},
                message=f"intrinsics differ in parts: {intr_mismatch}" if intr_mismatch else "intrinsics identical across parts",
            )
        )
        sv_values = [p["shard"].get("scale_valid") for p in part_info if p["shard"]]
        sv_problems = []
        if sv_values and len(set(bool(v) for v in sv_values if v is not None)) > 1:
            sv_problems.append(f"mixed scale_valid values: {sv_values}")
        checks.append(
            make_check(
                "slice.scale_valid_consistency",
                "all slice parts share the same scale_valid flag",
                "convention",
                "转 shard",
                "FAIL" if sv_problems else "PASS",
                metrics={"scale_valid": {p["seq_id"]: (p["shard"].get("scale_valid") if p["shard"] else None) for p in part_info}},
                message="; ".join(sv_problems) if sv_problems else "scale_valid consistent",
            )
        )
        # student base output (stitched or full) if present
        st_checks = _group_student_checks(ref_shard_data)
        checks.extend(st_checks)
        if ref_shard_data is None and not st_checks:
            base_student_dir = student_root / base
            if base_student_dir.is_dir():
                checks.append(
                    make_check(
                        "slice.student_group_output",
                        "group-level stitched student trajectory checks",
                        "format",
                        "学生推理",
                        "SKIP",
                        message="student dir exists but no trajectory.npz/csv found",
                    )
                )

    # ---- assemble group report -------------------------------------------------
    status = aggregate_status(checks)
    return {
        "group_id": base,
        "status": status,
        "mode": mode,
        "reference": conv.get("reference"),
        "parts": [
            {
                "seq_id": p["seq_id"],
                "index": p["index"],
                "shard": p["shard_path"],
                "shard_exists": p["shard_exists"],
                "n_frames": p["n_frames"],
                "frames_dir": p["frames_dir"],
                "teacher_dir": p["teacher_dir"],
                "used_offset": p.get("_used_offset"),
            }
            for p in part_info
        ],
        "total_frames": total_frames,
        "conventions": conv,
        "checks": checks,
        "issues_total": int(issues.total),
        "issues_truncated": bool(issues.total > len(issues.items)),
        "issues": issues.items,
    }


def discover_slice_groups(seq_ids: Sequence[str], layout: dict[str, Any]) -> dict[str, list[str]]:
    """Group requested/discovered sequence ids that belong to ``<base>_pN`` slices."""
    shard_root: Path = layout["shard_root"]
    groups: dict[str, set[str]] = {}
    for sid in seq_ids:
        parsed = split_slice_name(sid)
        if parsed:
            base, _ = parsed
            groups.setdefault(base, set()).update(p.stem for p in shard_part_files(shard_root, base))
            groups[base].add(sid)
        else:
            parts = [p.stem for p in shard_part_files(shard_root, sid)]
            if parts:
                groups.setdefault(sid, set()).update(parts)
    out: dict[str, list[str]] = {}
    for base, members in groups.items():
        if len(members) < 2 and not (
            (shard_root / f"{base}.npz").is_file()
            or (Path(layout["frames_root"]) / base).is_dir()
            or (Path(layout["teacher_outputs"]) / base).is_dir()
        ):
            continue
        out[base] = sorted(members, key=lambda n: (split_slice_name(n) or (n, 10**9))[1])
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify teacher / shard / student trajectory annotation consistency.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--data-root", required=True, type=Path, help="Project root (contains data/ and outputs/) or data/ dir.")
    p.add_argument("--teacher-root", type=Path, default=None, help="Teacher repo root (contains outputs/) or its outputs dir.")
    p.add_argument("--shard-root", type=Path, default=None, help="Shard directory (default: <data-root>/data/processed).")
    p.add_argument("--student-root", type=Path, default=None, help="Odometry output root (default: <project>/outputs/odom).")
    p.add_argument(
        "--unsplit-root",
        type=Path,
        default=None,
        help="Directory holding unsplit reference shards <base>.npz (default: <shard-root>/../processed_unsplit).",
    )
    p.add_argument(
        "--reference-npz",
        type=Path,
        default=None,
        help="Optional unsplit reference shard for one slice group (basename stem must equal the group base).",
    )
    p.add_argument(
        "--seq",
        nargs="+",
        default=None,
        help=(
            "Sequence/shard name WITHOUT directory or '.npz' (e.g. seq_0001, tg_abandonedcable_p1000). "
            "For slice groups pass the base name (p1..pK are expanded and group-validated). "
            "Multiple/comma-separated allowed; omit or 'all' to auto-discover."
        ),
    )
    p.add_argument(
        "--sample",
        default="0",
        help="Per-sequence sampling: 0/all=full, N=at most N evenly spaced frames, 0<f<1=fraction.",
    )
    p.add_argument("--out", type=Path, default=Path("reports/annotation_consistency/report.json"), help="Aggregate report JSON.")
    p.add_argument("--issues-out", type=Path, default=None, help="Mismatch locator JSONL (default: <out dir>/issues.jsonl).")
    p.add_argument("--per-seq-dir", type=Path, default=None, help="Per-seq report JSON dir (default: <out dir>/seqs).")
    p.add_argument("--calib", type=Path, default=None, help="camera_calib.yaml (default: <project>/configs/camera_calib.yaml if exists).")
    p.add_argument("--jobs", type=int, default=1, help="Parallel sequences (process pool). Default 1.")
    p.add_argument("--resume", action="store_true", help="Reuse existing per-sequence JSON reports.")
    p.add_argument("--check-images", action="store_true", help="Decode sampled frames + shard images and compare pixels (slower).")
    p.add_argument("--require-student", action="store_true", help="Missing student output counts as FAIL instead of WARN.")
    p.add_argument("--max-issues-per-seq", type=int, default=200, help="Cap recorded issues per sequence.")
    p.add_argument("--expect-fps", type=float, default=None, help="Optional expected timestamp rate for student outputs.")
    return p


def _seq_safe(seq_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", seq_id)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        sample_spec = parse_sample_spec(args.sample)
    except ValueError as exc:
        parser.error(str(exc))
    layout = resolve_layout(args)

    shard_root = layout["shard_root"]

    def _add_seq(target: list[str], value: str) -> None:
        if value and value not in target:
            target.append(value)

    requested_seqs = args.seq
    if requested_seqs:
        seqs: list[str] = []
        for token in requested_seqs:
            for token_part in str(token).split(","):
                part = token_part.strip()
                if not part or part.lower() == "all":
                    seqs = discover_sequences(layout)
                    break
                parts = [p.stem for p in shard_part_files(shard_root, part)]
                if parts:
                    # ``--seq <base>`` (or an existing base alongside parts): validate all parts;
                    # the slice-group validator runs automatically on <base>_p1..pK.
                    for ps in parts:
                        _add_seq(seqs, ps)
                    if (shard_root / f"{part}.npz").is_file():
                        _add_seq(seqs, part)
                else:
                    _add_seq(seqs, part)
    else:
        seqs = discover_sequences(layout)

    if not seqs:
        print(f"[error] no sequences found under {layout['data_dir']} / {layout['teacher_outputs']}", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (Path.cwd() / out_path).resolve()
    issues_path = Path(args.issues_out) if args.issues_out else out_path.parent / "issues.jsonl"
    if not issues_path.is_absolute():
        issues_path = (Path.cwd() / issues_path).resolve()
    per_seq_dir = Path(args.per_seq_dir) if args.per_seq_dir else out_path.parent / "seqs"
    if not per_seq_dir.is_absolute():
        per_seq_dir = (Path.cwd() / per_seq_dir).resolve()
    per_seq_dir.mkdir(parents=True, exist_ok=True)

    global_checks, manifest_info = check_manifests(layout["shard_root"], layout["project_root"])

    jobs_payload = []
    for seq_id in seqs:
        jobs_payload.append(
            {
                "seq_id": seq_id,
                "project_root": str(layout["project_root"]),
                "frames_root": str(layout["frames_root"]),
                "teacher_outputs": str(layout["teacher_outputs"]),
                "shard_root": str(layout["shard_root"]),
                "student_root": str(layout["student_root"]),
                "sample_spec": sample_spec,
                "check_images": bool(args.check_images),
                "calib": str(layout["calib"]) if layout["calib"] else None,
                "expect_fps": args.expect_fps,
                "require_student": bool(args.require_student),
                "max_issues_per_seq": int(args.max_issues_per_seq),
            }
        )

    results: dict[str, dict[str, Any]] = {}
    pending_jobs: list[dict[str, Any]] = []
    for job in jobs_payload:
        seq_id = job["seq_id"]
        existing = per_seq_dir / f"{_seq_safe(seq_id)}.json"
        if args.resume and existing.is_file():
            try:
                loaded = json.loads(existing.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("seq_id") == seq_id:
                    results[seq_id] = {"report": loaded, "issues": loaded.get("issues", [])}
                    continue
            except Exception:
                pass
        pending_jobs.append(job)

    def _run_one(job: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = validate_sequence(job)
        except Exception as exc:  # keep batch alive
            seq_id = job["seq_id"]
            rep = {
                "seq_id": seq_id,
                "status": "ERROR",
                "artifacts": {},
                "counts": {},
                "sampling": {},
                "conventions": {},
                "checks": [
                    make_check(
                        "validation.error",
                        "validator completed sequence",
                        "sequence",
                        "未知",
                        "ERROR",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                ],
                "issues_total": 0,
                "issues_truncated": False,
                "issues": [],
            }
            res = {"report": rep, "issues": []}
        res["report"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return res

    if args.jobs and args.jobs > 1 and len(pending_jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(int(args.jobs), len(pending_jobs))) as pool:
            futures = {pool.submit(_run_one, job): job["seq_id"] for job in pending_jobs}
            for fut in as_completed(futures):
                seq_id = futures[fut]
                results[seq_id] = fut.result()
                rep = results[seq_id]["report"]
                print(f"[{rep['status']:4s}] {seq_id}  ({rep.get('elapsed_s', 0):.2f}s)", flush=True)
    else:
        for job in pending_jobs:
            seq_id = job["seq_id"]
            results[seq_id] = _run_one(job)
            rep = results[seq_id]["report"]
            print(f"[{rep['status']:4s}] {seq_id}  ({rep.get('elapsed_s', 0):.2f}s)", flush=True)

    ordered_reports = [results[s]["report"] for s in seqs if s in results]
    for rep in ordered_reports:
        parsed_slice = split_slice_name(rep["seq_id"])
        if parsed_slice:
            members = [p.stem for p in shard_part_files(shard_root, parsed_slice[0])]
            rep["slice_group"] = {
                "group_id": parsed_slice[0],
                "part_index": parsed_slice[1],
                "part_count": len(members) if members else None,
            }
        write_json(per_seq_dir / f"{_seq_safe(rep['seq_id'])}.json", rep)

    # ---- slice groups: <base>_p1..<base>_pK -------------------------------
    slice_group_reports: list[dict[str, Any]] = []
    group_map = discover_slice_groups(seqs, layout)
    for base, members in group_map.items():
        g_rep = validate_slice_group(
            base,
            members,
            layout,
            sample_spec,
            calib_path=layout["calib"],
            expect_fps=args.expect_fps,
            max_issues=int(args.max_issues_per_seq),
            reference_npz=layout["reference_npz"],
        )
        slice_group_reports.append(g_rep)
        write_json(per_seq_dir / f"{_seq_safe(base)}__slice_group.json", g_rep)
        print(
            f"[{g_rep['status']:4s}] slice-group {base}  mode={g_rep['mode']}  parts={len(g_rep['parts'])}",
            flush=True,
        )

    # aggregate summary + write issues JSONL
    issues_all: list[dict[str, Any]] = []
    summary = {
        "sequences_total": len(ordered_reports),
        "pass": sum(1 for r in ordered_reports if r["status"] == "PASS"),
        "warn": sum(1 for r in ordered_reports if r["status"] == "WARN"),
        "fail": sum(1 for r in ordered_reports if r["status"] == "FAIL"),
        "error": sum(1 for r in ordered_reports if r["status"] == "ERROR"),
        "skip": sum(1 for r in ordered_reports if r["status"] == "SKIP"),
        "slice_groups_total": len(slice_group_reports),
        "slice_groups_fail": sum(1 for g in slice_group_reports if g["status"] in {"FAIL", "ERROR"}),
        "issues_total": 0,
        "issues_recorded": 0,
    }
    for rep in ordered_reports:
        summary["issues_total"] += int(rep.get("issues_total", 0))
        for issue in rep.get("issues", []):
            issues_all.append(issue)
    for g_rep in slice_group_reports:
        summary["issues_total"] += int(g_rep.get("issues_total", 0))
        for issue in g_rep.get("issues", []):
            issues_all.append(issue)
    summary["issues_recorded"] = len(issues_all)

    issues_path.parent.mkdir(parents=True, exist_ok=True)
    with issues_path.open("w", encoding="utf-8") as handle:
        for issue in issues_all:
            handle.write(json.dumps(_clean(issue), ensure_ascii=False, allow_nan=False) + "\n")

    overall_status = aggregate_status(
        global_checks
        + [{"status": r["status"]} for r in ordered_reports]
        + [{"status": g["status"]} for g in slice_group_reports]
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": "verify_annotation_consistency.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "sample" if sample_spec["mode"] != "full" else "full",
        "sample": sample_spec,
        "roots": {
            "project_root": str(layout["project_root"]),
            "data_dir": str(layout["data_dir"]),
            "frames_root": str(layout["frames_root"]),
            "teacher_outputs": str(layout["teacher_outputs"]),
            "shard_root": str(layout["shard_root"]),
            "unsplit_root": str(layout["unsplit_root"]),
            "student_root": str(layout["student_root"]),
            "calib": str(layout["calib"]) if layout["calib"] else None,
        },
        "tolerances": TOL,
        "summary": summary,
        "manifest": manifest_info,
        "global_checks": global_checks,
        "slice_groups": slice_group_reports,
        "sequences": ordered_reports,
        "issues_file": str(issues_path),
        "overall_status": overall_status,
    }
    write_json(out_path, report)
    print(
        f"\n[summary] {summary['sequences_total']} seq(s): "
        f"PASS={summary['pass']} WARN={summary['warn']} FAIL={summary['fail']} "
        f"ERROR={summary['error']} SKIP={summary['skip']}  "
        f"issues={summary['issues_total']} (recorded {summary['issues_recorded']})"
    )
    print(f"[out] {out_path}")
    print(f"[issues] {issues_path}")
    print(f"[overall] {overall_status}")
    return 0 if overall_status not in {"FAIL", "ERROR"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
