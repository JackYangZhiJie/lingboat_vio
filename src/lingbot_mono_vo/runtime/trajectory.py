"""Trajectory containers, quaternion conversion and writers (CSV / NPZ / TUM).

The three formats cover the three consumers of an odometry stream:

* ``trajectory.npz``  -> ``pose_c2w_metric [N,4,4]`` + ``timestamps [N]``, feeds
  ``scripts/test/eval/eval_se3_metric.py`` and any numpy analysis.
* ``trajectory.csv``  -> human / Excel readable, one row per frame.
* ``trajectory.tum``  -> ``evo`` / SLAM benchmark tooling (``t tx ty tz qx qy qz qw``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np


def pose_to_quat_xyzw(T: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion ``(x, y, z, w)`` with a stable branch."""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = np.linalg.norm(q)
    return q / norm if norm > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])


def path_length(poses: np.ndarray) -> float:
    """Cumulative translation length (metres)."""
    poses = np.asarray(poses, dtype=np.float64)
    if len(poses) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum())


def speeds(poses: np.ndarray, timestamps: Sequence[float]) -> np.ndarray:
    """Per-step linear speed ``[N-1]`` in m/s (needs timestamps)."""
    poses = np.asarray(poses, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    if len(poses) < 2 or len(t) != len(poses):
        return np.zeros(0, dtype=np.float64)
    dt = np.diff(t)
    dt[dt <= 0] = np.nan
    return np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1) / dt


def to_tum(poses: np.ndarray, timestamps: Optional[Sequence[float]] = None) -> str:
    poses = np.asarray(poses, dtype=np.float64)
    ts = np.arange(len(poses), dtype=np.float64) if timestamps is None else np.asarray(timestamps)
    lines = []
    for T, stamp in zip(poses, ts):
        qx, qy, qz, qw = pose_to_quat_xyzw(T)
        tx, ty, tz = T[:3, 3]
        lines.append(f"{stamp:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.8f} {qy:.8f} {qz:.8f} {qw:.8f}")
    return "\n".join(lines) + ("\n" if lines else "")


def save_trajectory(
    poses: np.ndarray,
    out_dir: Path,
    timestamps: Optional[Sequence[float]] = None,
    stem: str = "trajectory",
    meta: Optional[Dict[str, object]] = None,
    extras: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, str]:
    """Write ``*.npz`` / ``*.csv`` / ``*.tum`` (+ optional ``*.json``) and return paths.

    ``extras`` are merged into the ``.npz`` payload (e.g. ``pose_base2world_metric``
    for the robot base frame).
    """
    poses = np.asarray(poses, dtype=np.float32)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = (
        np.arange(len(poses), dtype=np.float64)
        if timestamps is None
        else np.asarray(timestamps, dtype=np.float64)
    )

    npz_path = out_dir / f"{stem}.npz"
    payload = dict(
        pose_c2w_metric=poses,
        timestamps=ts,
        path_length_m=np.float64(path_length(poses)),
    )
    if extras:
        payload.update({k: np.asarray(v) for k, v in extras.items()})
    np.savez_compressed(npz_path, **payload)

    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "t", "x", "y", "z", "qx", "qy", "qz", "qw", "speed_mps"])
        vel = speeds(poses, ts)
        for i, (T, stamp) in enumerate(zip(poses, ts)):
            qx, qy, qz, qw = pose_to_quat_xyzw(T)
            tx, ty, tz = T[:3, 3]
            speed = float(vel[i - 1]) if 0 < i <= len(vel) and np.isfinite(vel[i - 1]) else 0.0
            writer.writerow(
                [i, f"{stamp:.6f}", f"{tx:.6f}", f"{ty:.6f}", f"{tz:.6f}",
                 f"{qx:.8f}", f"{qy:.8f}", f"{qz:.8f}", f"{qw:.8f}", f"{speed:.6f}"]
            )

    tum_path = out_dir / f"{stem}.tum"
    tum_path.write_text(to_tum(poses, ts), encoding="utf-8")

    paths = {"npz": str(npz_path), "csv": str(csv_path), "tum": str(tum_path)}
    if meta is not None:
        payload = dict(meta)
        payload.update(
            {
                "num_frames": int(len(poses)),
                "path_length_m": round(path_length(poses), 6),
                "duration_s": float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
            }
        )
        json_path = out_dir / f"{stem}_summary.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        paths["json"] = str(json_path)
    return paths
