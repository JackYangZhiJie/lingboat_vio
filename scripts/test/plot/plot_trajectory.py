#!/usr/bin/env python3
"""Plot one or more trajectories (``.npz`` / ``.tum`` / ``.csv``) to a top-view PNG.

This is the single plotting core shared by:

* ``datasets/train/<dataset>/plot_odometry.py``   (dataset-native GT only)
* ``datasets/test/<source>/plot_gt_odometry.py``  (GT only)
* ``datasets/test/<source>/plot_model_odometry.py`` (model output)
* ``scripts/test/plot/plot_route_map.py``                   (GT + teacher + model)

Conventions
-----------
* Trajectories are 4x4 camera-to-world poses, metres, OpenCV camera axes
  (x right, y down, z forward) — the exact format of ``trajectory.npz``.
* The ground plane is **X-Z**, so the default top view is ``--plane xz``.
* Curves are aligned to frame 0 (``inv(T0) @ T``) by default, matching
  ``eval_se3_metric``. This makes GT / teacher / model trajectories comparable
  regardless of their world origin.
* Ad-hoc comparison figures belong in ``datasets/plots/compare/`` (the default
  output directory). They are not produced by ``datasets/plot_all.py`` and are
  not acceptance evidence.

Examples
--------
    python scripts/test/plot/plot_trajectory.py \
        --curve "dataset GT=datasets/test/tartanground_p1000/gt/trajectory.npz" \
        --curve "model=outputs/odom/tg_abandonedcable_p1000/trajectory.npz" \
        --out datasets/plots/compare/tartanground_p1000_gt_vs_model.png

    # validate files + print path lengths without matplotlib
    python scripts/test/plot/plot_trajectory.py --curve gt=a.npz --curve model=b.npz --no-plot
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "scripts" / "test" / "eval"))
sys.path.insert(0, str(ROOT / "src"))

from eval_se3_metric import evaluate_se3_metric  # noqa: E402

POSE_KEYS = ("pose_c2w_metric", "pose_c2w", "poses_c2w", "c2w", "poses")

# Okabe-Ito colorblind-safe palette
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


# --------------------------------------------------------------------- loading
def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load any supported trajectory file into ``(poses [N,4,4], timestamps [N])``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"轨迹文件不存在: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        poses, times = _load_npz(path)
    elif suffix == ".tum":
        poses, times = _load_tum(path)
    elif suffix == ".csv":
        poses, times = _load_csv(path)
    else:
        raise ValueError(f"不支持的轨迹格式: {suffix}（支持 .npz/.tum/.csv；.txt 请先导出）")
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"{path}: 位姿形状 {poses.shape}，要求 [N,4,4]")
    if len(poses) < 2:
        raise ValueError(f"{path}: 至少需要 2 帧才能画轨迹")
    if len(times) != len(poses):
        times = np.arange(len(poses), dtype=np.float64)
    return poses.astype(np.float64), times.astype(np.float64)


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(str(path), allow_pickle=False) as data:
        key = next((k for k in POSE_KEYS if k in data.files), None)
        if key is None:
            raise ValueError(f"{path}: 没有位姿数组（期望 {POSE_KEYS[0]}）")
        poses = np.asarray(data[key], dtype=np.float64)
        if "timestamps" in data.files:
            times = np.asarray(data["timestamps"], dtype=np.float64)
        else:
            times = np.arange(len(poses), dtype=np.float64)
    return poses, times


def _tum_line_to_pose(parts: Sequence[str]) -> np.ndarray:
    values = [float(v) for v in parts[:8]]
    tx, ty, tz, qx, qy, qz, qw = values[1:8]
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 2.0 / n if n > 0 else 0.0
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = [
        [1 - s * (qy * qy + qz * qz), s * (qx * qy - qz * qw), s * (qx * qz + qy * qw)],
        [s * (qx * qy + qz * qw), 1 - s * (qx * qx + qz * qz), s * (qy * qz - qx * qw)],
        [s * (qx * qz - qy * qw), s * (qy * qz + qx * qw), 1 - s * (qx * qx + qy * qy)],
    ]
    pose[:3, 3] = [tx, ty, tz]
    return pose


def _load_tum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stamps: list[float] = []
    poses: list[np.ndarray] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        stamps.append(float(parts[0]))
        poses.append(_tum_line_to_pose(parts))
    if not poses:
        raise ValueError(f"{path}: 没有可解析的 TUM 行")
    return np.stack(poses, axis=0), np.asarray(stamps, dtype=np.float64)


def _load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    poses: list[np.ndarray] = []
    times: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"x", "y", "z", "qx", "qy", "qz", "qw"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: CSV 缺少 x/y/z/qx/qy/qz/qw 列")
        for row in reader:
            values = [float(row["x"]), float(row["y"]), float(row["z"]),
                      float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])]
            qx, qy, qz, qw = values[3:]
            n = qx * qx + qy * qy + qz * qz + qw * qw
            if n < 1e-12:
                raise ValueError(f"{path}: 四元数为零")
            pose = np.eye(4, dtype=np.float64)
            s = 2.0 / n
            pose[:3, :3] = [
                [1 - s * (qy * qy + qz * qz), s * (qx * qy - qz * qw), s * (qx * qz + qy * qw)],
                [s * (qx * qy + qz * qw), 1 - s * (qx * qx + qz * qz), s * (qy * qz - qx * qw)],
                [s * (qx * qz - qy * qw), s * (qy * qz + qx * qw), 1 - s * (qx * qx + qy * qy)],
            ]
            pose[:3, 3] = values[:3]
            poses.append(pose)
            times.append(float(row.get("t", row.get("timestamp", len(poses) - 1))))
    if not poses:
        raise ValueError(f"{path}: CSV 没有数据行")
    return np.stack(poses, axis=0), np.asarray(times, dtype=np.float64)


# ------------------------------------------------------------------ transforms
def align_origin(poses: np.ndarray) -> np.ndarray:
    """Express every pose in the first frame: ``inv(T0) @ T`` (SE(3), no scale)."""
    poses = np.asarray(poses, dtype=np.float64)
    return np.einsum("ij,njk->nik", np.linalg.inv(poses[0]), poses)


def project_points(poses: np.ndarray, plane: str = "xz") -> np.ndarray:
    """Project camera centres onto the requested plane -> ``[N,2]``."""
    centers = np.asarray(poses, dtype=np.float64)[:, :3, 3]
    if plane == "xz":
        return centers[:, [0, 2]]
    if plane == "xy":
        return centers[:, [0, 1]]
    if plane == "yz":
        return centers[:, [1, 2]]
    raise ValueError(f"unsupported plane: {plane}")


def path_length(poses: np.ndarray) -> float:
    poses = np.asarray(poses, dtype=np.float64)
    if len(poses) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum())


def curve_caption(name: str, poses: np.ndarray) -> str:
    return f"{name} ({len(poses)} frames, {path_length(poses):.1f} m)"


def _interp_rotation(rot_a: np.ndarray, rot_b: np.ndarray, alpha: float) -> np.ndarray:
    """Blend two rotations and project the result back onto SO(3)."""
    blended = (1.0 - alpha) * rot_a + alpha * rot_b
    u, _s, vt = np.linalg.svd(blended)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def resample_poses(
    poses: np.ndarray,
    times: np.ndarray | None = None,
    n: int = 1024,
) -> np.ndarray:
    """Resample a trajectory to ``n`` poses evenly spaced in normalized time.

    Different sources have different frame rates: GrandTour GT is exported every
    10th sample of a 20 Hz stream (6961 poses), while the teacher emits one pose
    per video frame (3387). Comparing the first ``min(N)`` frames by index is
    therefore meaningless. Resampling both curves onto the same normalized time
    grid makes ATE/RPE comparable.
    """
    poses = np.asarray(poses, dtype=np.float64)
    n = max(2, int(n))
    if len(poses) == 1:
        return np.repeat(poses, n, axis=0)

    if times is not None and len(times) == len(poses):
        times = np.asarray(times, dtype=np.float64)
        span = float(times[-1] - times[0])
        if np.isfinite(span) and span > 1e-9:
            src_u = (times - times[0]) / span
            src_u = np.maximum.accumulate(src_u)
        else:
            src_u = np.linspace(0.0, 1.0, len(poses))
    else:
        src_u = np.linspace(0.0, 1.0, len(poses))

    dst_u = np.linspace(0.0, 1.0, n)
    idx = np.searchsorted(src_u, dst_u, side="right") - 1
    idx = np.clip(idx, 0, len(poses) - 2)
    denom = np.maximum(src_u[idx + 1] - src_u[idx], 1e-12)
    alpha = np.clip((dst_u - src_u[idx]) / denom, 0.0, 1.0)

    out = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    out[:, :3, 3] = (
        (1.0 - alpha)[:, None] * poses[idx, :3, 3]
        + alpha[:, None] * poses[idx + 1, :3, 3]
    )
    for i in range(n):
        out[i, :3, :3] = _interp_rotation(
            poses[idx[i], :3, :3], poses[idx[i] + 1, :3, :3], float(alpha[i])
        )
    return out


# -------------------------------------------------------------------- plotting
def plot_curves(
    curves: Sequence[tuple[str, np.ndarray]],
    out_png: Path,
    plane: str = "xz",
    title: str = "Trajectory (top view)",
    dpi: int = 150,
    figsize: tuple[float, float] = (7.0, 7.0),
    colors: Sequence[str] | None = None,
    linestyles: Sequence[str] | None = None,
    captions: Sequence[str] | None = None,
) -> None:
    """Draw ``[(label, poses), ...]`` to ``out_png``. Raises RuntimeError without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "未安装 matplotlib，无法出图。安装：pip install matplotlib "
            "（或 pip install -e \".[plot]\"）"
        ) from exc

    fig, ax = plt.subplots(figsize=figsize)
    axis_labels = {
        "xz": ("x [m]", "z [m]"),
        "xy": ("x [m]", "y [m]"),
        "yz": ("y [m]", "z [m]"),
    }[plane]

    for index, (label, poses) in enumerate(curves):
        pts = project_points(poses, plane)
        color = colors[index] if colors else PALETTE[index % len(PALETTE)]
        style = linestyles[index] if linestyles else "-"
        caption = (
            captions[index]
            if captions is not None and index < len(captions)
            else curve_caption(label, poses)
        )
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            style,
            color=color,
            lw=1.6,
            ms=2,
            label=caption,
        )
        ax.plot(pts[0, 0], pts[0, 1], "o", color=color, ms=6)
        ax.plot(pts[-1, 0], pts[-1, 1], "s", color=color, ms=6)

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out_png}")


# ------------------------------------------------------------------------- CLI
def _parse_curve(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--curve 需要 NAME=PATH，收到: {spec}")
    name, raw = spec.split("=", 1)
    if not name.strip() or not raw.strip():
        raise argparse.ArgumentTypeError(f"--curve 需要 NAME=PATH，收到: {spec}")
    return name.strip(), Path(raw.strip())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot trajectories (.npz/.tum/.csv) to PNG.")
    parser.add_argument(
        "--curve",
        action="append",
        type=_parse_curve,
        required=True,
        metavar="NAME=PATH",
        help="One curve per flag; use the first curve as reference for metrics.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("datasets/plots/compare/trajectory.png"),
        help="PNG output; ad-hoc comparisons default to datasets/plots/compare/.",
    )
    parser.add_argument("--plane", choices=["xz", "xy", "yz"], default="xz")
    parser.add_argument("--align", choices=["origin", "none"], default="origin")
    parser.add_argument("--title", default="Trajectory (top view)")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--reference", default=None, help="Curve NAME used for ATE/RPE metrics.")
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true", help="Validate + metrics only.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    names = [name for name, _ in args.curve]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        print(f"[error] --curve 名称重复: {', '.join(duplicates)}（名称用于图例和 --reference）")
        return 2

    loaded: list[tuple[str, np.ndarray]] = []
    try:
        for name, path in args.curve:
            poses, _times = load_trajectory(path)
            if args.align == "origin":
                poses = align_origin(poses)
            loaded.append((name, poses))
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}")
        return 2

    print("=== curves ===")
    for name, poses in loaded:
        print(f"  {name:24s} frames={len(poses):6d}  length={path_length(poses):10.3f} m")

    metrics: dict[str, object] = {"plane": args.plane, "align": args.align}
    if args.reference:
        names = [name for name, _ in loaded]
        if args.reference not in names:
            print(f"[error] --reference {args.reference!r} 不在 {names}")
            return 2
        ref = dict(loaded)[args.reference]
        reference_metrics: dict[str, dict[str, float]] = {}
        for name, poses in loaded:
            if name == args.reference:
                continue
            n = min(len(ref), len(poses))
            reference_metrics[name] = {
                "frames": int(n),
                **{key: round(value, 6) for key, value in evaluate_se3_metric(poses[:n], ref[:n]).items()},
            }
        metrics["reference"] = args.reference
        metrics["curves"] = reference_metrics
        print(f"\n=== metrics vs {args.reference} (strict SE(3), frame-0 aligned) ===")
        for name, values in reference_metrics.items():
            print(
                f"  {name:20s} ATE={values['ate_se3_m']:.4f} m  "
                f"scale_err={values['scale_error_pct']:.2f}%  "
                f"RPE_rot={values['rpe_rot_deg']:.3f} deg"
            )

    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[out] {args.metrics_json}")

    if args.no_plot:
        print("[plot] skipped (--no-plot)")
        return 0

    linestyles = None
    if args.reference is not None:
        # Visual convention: the reference curve (GT / teacher pseudo-GT) is dashed.
        linestyles = ["--" if name == args.reference else "-" for name, _ in loaded]
    try:
        plot_curves(
            loaded,
            args.out,
            plane=args.plane,
            title=args.title,
            dpi=args.dpi,
            linestyles=linestyles,
        )
    except RuntimeError as exc:
        print(f"[plot] {exc}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
