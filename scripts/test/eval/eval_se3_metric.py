#!/usr/bin/env python3
"""Strict SE(3) Metric Trajectory Evaluation (correct_scale=False, zero Sim(3) cheating).

Computes:
  - SE(3) ATE RMSE (meters) aligned strictly at origin (no scale correction)
  - Path length scale error (%)
  - Relative Pose Error (RPE translation % and rotation deg/m)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _align_se3_origin(poses: np.ndarray) -> np.ndarray:
    """Transform trajectory so frame 0 is identity."""
    T0_inv = np.linalg.inv(poses[0])
    return np.einsum("ij,njk->nik", T0_inv, poses)


def evaluate_se3_metric(pred_poses: np.ndarray, gt_poses: np.ndarray) -> dict[str, float]:
    if len(pred_poses) < 2 or len(gt_poses) < 2:
        raise ValueError(f"need >= 2 poses for SE(3) evaluation, got pred={len(pred_poses)}, gt={len(gt_poses)}")
    pred = _align_se3_origin(pred_poses)
    gt = _align_se3_origin(gt_poses)

    # 1. Strict SE(3) ATE (meters)
    trans_diff = pred[:, :3, 3] - gt[:, :3, 3]
    ate_rmse = float(np.sqrt(np.mean(np.sum(trans_diff**2, axis=-1))))

    # 2. Cumulative path length scale error (%)
    pred_len = float(np.sum(np.linalg.norm(np.diff(pred[:, :3, 3], axis=0), axis=-1)))
    gt_len = float(np.sum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=-1)))
    scale_err_pct = 100.0 * abs(pred_len - gt_len) / max(gt_len, 1e-6)

    # 3. Frame-to-frame RPE (atan2 form is accurate near 0 deg, unlike arccos)
    pred_rel = np.matmul(np.linalg.inv(pred[:-1]), pred[1:])
    gt_rel = np.matmul(np.linalg.inv(gt[:-1]), gt[1:])
    err_rel = np.matmul(np.linalg.inv(gt_rel), pred_rel)

    rpe_trans = float(np.sqrt(np.mean(np.sum(err_rel[:, :3, 3] ** 2, axis=-1))))
    Rd = err_rel[:, :3, :3]
    skew = 0.5 * np.stack(
        [Rd[:, 2, 1] - Rd[:, 1, 2], Rd[:, 0, 2] - Rd[:, 2, 0], Rd[:, 1, 0] - Rd[:, 0, 1]],
        axis=-1,
    )
    angles_deg = np.rad2deg(np.arctan2(np.linalg.norm(skew, axis=-1), 0.5 * (np.trace(Rd, axis1=1, axis2=2) - 1.0)))
    rpe_rot_deg = float(np.sqrt(np.mean(angles_deg**2)))

    return {
        "ate_se3_m": ate_rmse,
        "gt_length_m": gt_len,
        "pred_length_m": pred_len,
        "scale_error_pct": scale_err_pct,
        "rpe_trans_m": rpe_trans,
        "rpe_rot_deg": rpe_rot_deg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict SE(3) metric evaluation (no scale alignment).")
    parser.add_argument("--pred-npz", type=Path, required=True, help="NPZ containing pose_c2w_metric [S,4,4].")
    parser.add_argument("--gt-npz", type=Path, required=True, help="GT NPZ containing pose_c2w_metric [S,4,4].")
    args = parser.parse_args()

    pred = np.load(args.pred_npz)["pose_c2w_metric"]
    gt = np.load(args.gt_npz)["pose_c2w_metric"]
    n = min(len(pred), len(gt))
    res = evaluate_se3_metric(pred[:n], gt[:n])
    print("=== Strict SE(3) Metric VO Evaluation (correct_scale=False) ===")
    for k, v in res.items():
        print(f"  {k:18s}: {v:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
