#!/usr/bin/env python3
"""Combined route map: dataset GT + teacher pseudo-GT + model inference.

One PNG with the three trajectories every acceptance report needs:

    dataset GT        — the dataset's own odometry (TartanGround pose files,
                        TUM motion capture, GrandTour Novatel IE, ...)
    teacher pseudo-GT — LingBot-Map 2.0 output (training shard ``pose_c2w_metric``)
    model inference   — ``outputs/odom/<seq>/trajectory.npz`` from run_odometry

``--align auto`` (default) first expresses each curve in a camera-0 frame so
the ground plane is x-z even for datasets whose world frame is not a camera
frame (TartanGround uses AirSim NED, z down -> plotting raw world x/z shows
the route edge-on as a straight line):

* GT and curves that share the GT world frame (an anchored teacher) use the
  SAME ``inv(T0_gt) @ T`` so their relative placement is preserved;
* own-world curves (model inference, unanchored teacher) use their own
  ``inv(T0_curve) @ T``, matching ``plot_model_odometry.py`` /
  ``run_odometry --plot``. Applying ``inv(T0_gt)`` to a model trajectory
  rotates it by GT camera 0's orientation (~90 deg for NED), which used to
  make the route map disagree with the single plots.

It then switches to Sim(3) display alignment ONLY when a curve has a gross
scale mismatch (path-length ratio outside [0.3, 3]). A metric trajectory with
near-GT length but large shape/position error is never rescaled for display.
``--align none`` keeps the raw world frames (debug only). Metrics are always
strict SE(3), computed on the origin-aligned poses, so ATE/RPE numbers and the
picture agree.

A teacher covering only part of the GT mission (embedded ``gt_window``) is
compared against that GT slice, but the figure still draws the full GT in GT
frame 0 so coordinates/direction stay identical to ``gt_odometry.png``.

The metrics JSON records strict SE(3) ATE / path-length scale error / RPE for
teacher and model against their GT reference.

Examples
--------
    python scripts/test/plot/plot_route_map.py \
        --gt datasets/test/tartanground_p1000/gt/trajectory.npz \
        --teacher data/processed/tg_abandonedcable_p1000.npz \
        --pred outputs/odom/tg_abandonedcable_p1000/trajectory.npz \
        --out datasets/plots/test/tartanground_p1000/route_map.png \
        --metrics-json datasets/plots/test/tartanground_p1000/route_map_metrics.json

    # CI / no-matplotlib machines: metrics only
    python scripts/test/plot/plot_route_map.py --gt gt.npz --pred model.npz --no-plot
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
for _p in (SCRIPTS, ROOT / "scripts" / "test" / "eval", ROOT / "scripts" / "dataset" / "teacher"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_se3_metric import evaluate_se3_metric
from plot_trajectory import (
    curve_caption,
    load_trajectory,
    path_length,
    plot_curves,
    project_points,
    resample_poses,
)
from stitch_trajectories import umeyama_sim3

ROLES = ("gt", "teacher", "pred")
LABELS = {
    "gt": "dataset GT",
    "teacher": "teacher pseudo-GT",
    "pred": "model inference",
}
STYLES = {
    "gt": ("#000000", "-"),
    "teacher": ("#E69F00", "--"),
    "pred": ("#0072B2", "-"),
}


def _duration(times: np.ndarray | None) -> float:
    """Timestamp span (0 when timestamps are missing/degenerate)."""
    if times is None or len(times) < 2:
        return 0.0
    span = float(times[-1] - times[0])
    return span if np.isfinite(span) and span > 0.0 else 0.0


def _time_kind(times: np.ndarray | None) -> str:
    """Say whether the timestamp axis is real seconds or just frame indices."""
    if times is None or len(times) < 2:
        return "none"
    diffs = np.diff(np.asarray(times, dtype=np.float64))
    if np.allclose(times[0], 0.0) and np.allclose(diffs, 1.0, atol=1e-9):
        return "frame index"
    return "s"


def _teacher_metadata(path: Path | None) -> dict[str, object]:
    """Read the stitch provenance of a teacher trajectory.

    Returns a dict with:

    * ``gt_anchored`` — every stitched segment was anchored to the GT world
      frame (``stitch_trajectories --anchor-to-gt`` and no fallback). Only then
      are the teacher's poses directly comparable with ``inv(T0_gt) @ T``.
    * ``gt_window`` — ``(start, end, source)`` of the GT samples the teacher
      covers, or ``None``. It is only trusted when anchoring really succeeded:
      on a failed anchor the stitcher falls back to pure overlap stitching (a
      different world frame), and stale window keys must not crop the GT.
    * ``report`` — the parsed ``stitch_report_json`` (or ``None``).
    """
    out: dict[str, object] = {
        "gt_anchored": False,
        "gt_window": None,
        "report": None,
    }
    if path is None:
        return out
    path = Path(path)
    if not path.is_file():
        return out

    report: dict | None = None
    report_source: str | None = None
    embedded_window: tuple[int, int] | None = None
    try:
        with np.load(str(path), allow_pickle=False) as data:
            if "gt_window_start" in data.files and "gt_window_end" in data.files:
                embedded_window = (
                    int(np.asarray(data["gt_window_start"]).ravel()[0]),
                    int(np.asarray(data["gt_window_end"]).ravel()[0]),
                )
            if "stitch_report_json" in data.files:
                report = json.loads(str(data["stitch_report_json"]))
                report_source = "embedded report"
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        pass
    if report is None:
        report_path = path.with_name("stitch_report.json")
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report_source = str(report_path)
            except (OSError, ValueError, json.JSONDecodeError):
                report = None

    if isinstance(report, dict):
        out["report"] = report
        anchors = report.get("gt_anchors") or []
        fallback = bool(report.get("gt_anchor_fallback"))
        accepted = [
            anchor
            for anchor in anchors
            if anchor.get("used", True) and anchor.get("accepted", True)
        ]
        all_ok = bool(anchors) and not fallback and len(accepted) == len(anchors)
        out["gt_anchored"] = bool(all_ok)
        if all_ok:
            windows = [
                (int(anchor["window_start"]), int(anchor["window_end"]))
                for anchor in accepted
                if "window_start" in anchor and "window_end" in anchor
            ]
            if windows:
                out["gt_window"] = (
                    min(window[0] for window in windows),
                    max(window[1] for window in windows),
                    "embedded report" if report_source == "embedded report" else str(report_source),
                )
        # A parsed report is authoritative; never fall back to raw window keys
        # when it says the anchor failed.
        return out

    # Legacy files without a report: write_outputs only embedded these keys
    # for anchor_to_gt runs, so trust them.
    if embedded_window is not None:
        out["gt_anchored"] = True
        out["gt_window"] = (embedded_window[0], embedded_window[1], "embedded")
    return out


def _teacher_gt_window(path: Path | None) -> tuple[int, int, str] | None:
    """Backwards-compatible helper returning only the trusted GT window."""
    window = _teacher_metadata(path).get("gt_window")
    return window if isinstance(window, tuple) else None


def _same_time_grid(times_a: np.ndarray | None, times_b: np.ndarray | None) -> bool:
    duration_a = _duration(times_a)
    duration_b = _duration(times_b)
    if duration_a <= 1e-9 or duration_b <= 1e-9:
        return False
    return abs(duration_a - duration_b) <= 0.01 * max(duration_a, duration_b)


def _resample_pair(
    ref: np.ndarray,
    ref_times: np.ndarray | None,
    poses: np.ndarray,
    times: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Put two trajectories on the same normalized-time grid when rates differ."""
    if len(ref) == len(poses):
        if _duration(ref_times) <= 1e-9 and _duration(times) <= 1e-9:
            return poses, ref, len(ref)
        if _same_time_grid(ref_times, times):
            return poses, ref, len(ref)
    n = min(4096, max(len(ref), len(poses)))
    return resample_poses(poses, times, n), resample_poses(ref, ref_times, n), n


def _position_ate(
    ref: np.ndarray,
    ref_times: np.ndarray | None,
    poses: np.ndarray,
    times: np.ndarray | None,
) -> float:
    """Translation-only ATE after removing each curve's first camera centre.

    Route maps draw camera centres only. Teacher rotation blocks use a different
    convention, so a full SE(3) origin alignment would rotate the teacher's
    positions and produce a large, meaningless error even when the teacher is
    already anchored to the GT world frame.
    """
    cur, gt, _n = _resample_pair(ref, ref_times, poses, times)
    cur_pos = cur[:, :3, 3] - cur[0, :3, 3]
    gt_pos = gt[:, :3, 3] - gt[0, :3, 3]
    return float(np.sqrt(np.mean(np.sum((cur_pos - gt_pos) ** 2, axis=-1))))


def _needs_sim3(
    ref: np.ndarray,
    ref_len: float,
    ref_times: np.ndarray | None,
    poses: np.ndarray,
    times: np.ndarray | None,
) -> tuple[bool, float, float]:
    """Decide whether one curve needs display-only Sim(3) alignment.

    Returns ``(needs_sim3, length_ratio, origin_position_ate_m)``. Only a
    gross *scale* mismatch (path-length ratio outside [0.3, 3]) triggers the
    Sim(3) display fit: arbitrary-scale teachers/models collapse near the
    origin without it. A metric trajectory whose length is close to GT but
    whose shape/position is wrong must NOT be rescaled — doing so would hide
    real drift/jitter and make the route map disagree with the single plots.
    Rotation blocks are not inspected (only camera centres are drawn).
    """
    ratio = path_length(poses) / max(ref_len, 1e-9)
    ate = _position_ate(ref, ref_times, poses, times)
    needs = ratio < 0.3 or ratio > 3.0
    return needs, ratio, ate


def _position_metrics(cur: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """Translation-only ATE / RPE on camera centres (rotation convention ignored)."""
    cur_pos = cur[:, :3, 3] - cur[0, :3, 3]
    ref_pos = ref[:, :3, 3] - ref[0, :3, 3]
    diff = cur_pos - ref_pos
    ate = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))
    cur_steps = np.diff(cur_pos, axis=0)
    ref_steps = np.diff(ref_pos, axis=0)
    rpe = float(np.sqrt(np.mean(np.sum((cur_steps - ref_steps) ** 2, axis=-1))))
    return ate, rpe


def _sim3_position_metrics(cur: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """Diagnostic only: position ATE after one global Sim(3) fit.

    If this is much smaller than the strict position ATE, the remaining error is
    mostly a global scale/rotation difference. If it stays large, the teacher
    route itself has a local shape error (for example a shortcut through a bend).
    """
    src = np.asarray(cur[:, :3, 3], dtype=np.float64)
    dst = np.asarray(ref[:, :3, 3], dtype=np.float64)
    if len(src) < 3 or len(dst) < 3:
        return float("nan"), float("nan")
    try:
        scale, rot, trans = umeyama_sim3(src, dst)
    except (ValueError, np.linalg.LinAlgError):
        return float("nan"), float("nan")
    aligned = scale * (src @ rot.T) + trans
    ate = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=-1))))
    return ate, float(scale)


def _arclength_position_ate(cur: np.ndarray, ref: np.ndarray, n: int = 1024) -> float:
    """Diagnostic only: shape ATE after arclength resampling (timing ignored).

    A large time-based ATE together with a small arclength ATE means the teacher
    has the right shape but a different speed/scale profile. A large arclength
    ATE means the route shape itself differs.
    """
    if len(cur) < 3 or len(ref) < 3:
        return float("nan")
    cur_pts = _arclength_points(cur, n)
    ref_pts = _arclength_points(ref, n)
    cur_len = float(np.linalg.norm(np.diff(cur_pts, axis=0), axis=-1).sum())
    ref_len = float(np.linalg.norm(np.diff(ref_pts, axis=0), axis=-1).sum())
    if cur_len <= 1e-9 or ref_len <= 1e-9:
        return float("nan")
    cur_pts = cur_pts / cur_len
    ref_pts = ref_pts / ref_len
    cur_pts = cur_pts - cur_pts[0]
    ref_pts = ref_pts - ref_pts[0]
    return float(np.sqrt(np.mean(np.sum((cur_pts - ref_pts) ** 2, axis=-1))))


def build_metrics(
    curves: dict[str, np.ndarray],
    times: dict[str, np.ndarray] | None = None,
    reference: str = "gt",
    references: dict[str, tuple[np.ndarray, np.ndarray | None]] | None = None,
) -> dict[str, dict[str, float]]:
    """Strict SE(3) metrics of every curve against its reference curve.

    ``references`` optionally maps a role to its own ``(poses, times)``
    reference slice. A teacher whose video covers only part of the GT mission
    must be compared against the matching GT window, while a model run on the
    full sequence is still compared against the full GT.

    Frame rates differ between sources (GrandTour GT: 6961 poses at 20 Hz;
    teacher: 3387 poses at video rate). When lengths/timestamps differ, both
    curves are resampled onto a common normalized-time grid before computing
    ATE/RPE. Comparing the first ``min(N)`` frames by index is wrong.

    The route map draws camera centres. Teacher rotation blocks use a different
    convention, so ``ate_position_m`` / ``rpe_trans_position_m`` are the
    trustworthy numbers for it; ``ate_se3_m`` is kept for strict SE(3) tooling.
    """
    out: dict[str, dict[str, float]] = {}
    for role, poses in curves.items():
        if role == reference:
            continue
        if references is not None and role in references:
            ref, ref_times = references[role]
        else:
            ref = curves[reference]
            ref_times = (times or {}).get(reference)
        ref_len = max(path_length(ref), 1e-9)
        cur_r, ref_r, n = _resample_pair(ref, ref_times, poses, (times or {}).get(role))
        values = evaluate_se3_metric(cur_r, ref_r)
        pos_ate, pos_rpe = _position_metrics(cur_r, ref_r)
        sim3_ate, sim3_scale = _sim3_position_metrics(cur_r, ref_r)
        arc_ate = _arclength_position_ate(cur_r, ref_r)
        values["ate_position_m"] = pos_ate
        values["rpe_trans_position_m"] = pos_rpe
        values["ate_position_sim3_m"] = sim3_ate
        values["sim3_scale"] = sim3_scale
        values["ate_position_arclength_m"] = arc_ate
        values["gt_length_m"] = ref_len
        values["pred_length_m"] = path_length(poses)
        out[role] = {
            "frames": int(n),
            "gt_frames": len(ref),
            "pred_frames": len(poses),
            **{
                k: (round(v, 6) if np.isfinite(v) else None)
                for k, v in values.items()
            },
        }
        print(
            f"  [diag] {LABELS[role]:20s} pos_ATE strict/sim3/arclength = "
            f"{pos_ate:.2f} / {sim3_ate:.2f} / {arc_ate:.2f} m"
            + (f"  (global scale x{sim3_scale:.3f})" if np.isfinite(sim3_scale) else "")
        )
        length = path_length(poses)
        if abs(length / ref_len - 1.0) > 0.2:
            print(
                f"[warn] {LABELS[role]} 长度 {length:.1f} m vs GT {ref_len:.1f} m "
                f"→ 已按归一化时间重采样到 {n} 点；若视频只覆盖了 GT 的一段，"
                f"ATE 仍是粗对齐值，看 route_map 图即可"
            )
    return out


def scale_to_reference(
    curves: dict[str, np.ndarray], reference: str = "gt"
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Scale non-reference trajectories to the reference path length (display only).

    Teacher pseudo-GT often has an arbitrary scale (``scale_valid=False``), so on a
    metric axis it collapses near the origin. Multiplying translations by a single
    factor makes the *shape* comparable; metrics must still be computed on the
    original poses.
    """
    ref_len = path_length(curves[reference])
    scaled: dict[str, np.ndarray] = {}
    factors: dict[str, float] = {}
    for role, poses in curves.items():
        if role == reference:
            scaled[role] = poses
            continue
        length = path_length(poses)
        factor = ref_len / length if length > 1e-9 else 1.0
        out = poses.copy()
        out[:, :3, 3] *= factor
        scaled[role] = out
        factors[role] = round(float(factor), 6)
    return scaled, factors


def _arclength_points(poses: np.ndarray, n: int = 256) -> np.ndarray:
    """Resample camera centres evenly by cumulative path length -> [n,3]."""
    pts = np.asarray(poses[:, :3, 3], dtype=np.float64)
    if len(pts) < 2:
        return pts.copy()
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(steps)))
    if s[-1] <= 1e-9:
        return pts.copy()
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, pts[:, k]) for k in range(3)], axis=1)


def align_sim3_to_reference(
    curves: dict[str, np.ndarray], reference: str = "gt"
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Rigid+scale align non-reference curves to the reference FOR DISPLAY ONLY.

    Teacher 2.0 outputs live in their own world frame, so frame-0 alignment is not
    enough (the whole route can be rotated/flipped). Resample both curves by arc
    length and fit a Sim(3) on camera centres. Metrics must stay on the origin-only
    poses; this function only prepares the figure.
    """
    ref_pts = _arclength_points(curves[reference])
    aligned: dict[str, np.ndarray] = {reference: curves[reference]}
    factors: dict[str, float] = {}
    for role, poses in curves.items():
        if role == reference:
            continue
        src_pts = _arclength_points(poses)
        if len(src_pts) < 3 or len(ref_pts) < 3:
            aligned[role] = poses
            continue
        try:
            scale, rot, trans = umeyama_sim3(src_pts, ref_pts)
        except (ValueError, np.linalg.LinAlgError):
            aligned[role] = poses
            continue
        out = poses.copy()
        out[:, :3, :3] = np.einsum("ij,njk->nik", rot, poses[:, :3, :3])
        out[:, :3, 3] = scale * (poses[:, :3, 3] @ rot.T) + trans
        aligned[role] = out
        factors[role] = round(float(scale), 6)
    return aligned, factors


def align_to_reference_frame(
    curves: dict[str, np.ndarray],
    reference: str = "gt",
    gt_world_roles: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Express every curve in a camera-0 frame, matching the single-curve plots.

    Dataset world frames are not guaranteed to be camera frames: TartanGround
    ships AirSim NED poses (x north, y east, **z down**), so projecting the raw
    world x/z pair views the ground plane edge-on and the route collapses into
    a straight line.

    Curves sharing the reference's world frame (``gt_world_roles``: the GT
    itself and an anchored teacher) must all receive the SAME change of
    coordinates ``inv(T0_gt) @ T`` so their relative placement is preserved.
    Curves in their own world frame (model inference output, unanchored
    teacher) must instead use their own ``inv(T0_curve) @ T``: applying
    ``inv(T0_gt)`` to a model trajectory (which starts at identity in its own
    world) rotates/shifts it by GT's camera-0 pose and makes it disagree with
    ``plot_model_odometry.py`` / ``trajectory.png``.
    """
    ref = curves.get(reference)
    if ref is None or len(ref) == 0:
        return {role: np.asarray(poses, dtype=np.float64) for role, poses in curves.items()}
    if gt_world_roles is None:
        # Backwards-compatible default: GT + teacher share the GT world frame;
        # model inference is in its own frame 0.
        gt_world_roles = {reference, "teacher"}
    t0_inv = np.linalg.inv(np.asarray(ref[0], dtype=np.float64))
    out: dict[str, np.ndarray] = {}
    for role, poses in curves.items():
        arr = np.asarray(poses, dtype=np.float64)
        if role in gt_world_roles:
            out[role] = np.einsum("ij,njk->nik", t0_inv, arr)
        else:
            out[role] = np.einsum("ij,njk->nik", np.linalg.inv(arr[0]), arr)
    return out


def _looks_edge_on(poses: np.ndarray, plane: str) -> bool:
    """True when a route projects to (almost) a straight line on ``plane``.

    A >20 m route that spans barely any width in one axis means we are looking
    at the ground plane edge-on (world frame without frame-0 alignment).
    """
    if len(poses) < 3 or path_length(poses) < 20.0:
        return False
    pts = project_points(poses, plane)
    extents = np.ptp(pts, axis=0)
    thin, thick = float(np.min(extents)), float(np.max(extents))
    return thick > 5.0 and thin < 1.0 and thin < 0.02 * thick


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Route map: dataset GT vs teacher pseudo-GT vs model inference."
    )
    parser.add_argument("--gt", type=Path, required=True, help="Dataset-native GT trajectory.")
    parser.add_argument("--teacher", type=Path, default=None, help="Teacher pseudo-GT trajectory/shard.")
    parser.add_argument("--pred", type=Path, default=None, help="Model inference trajectory/shard.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("datasets/plots/compare/route_map.png"),
        help="PNG output; the test-source wrapper writes datasets/plots/test/<name>/route_map.png.",
    )
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument(
        "--gt-window",
        nargs=2,
        type=int,
        default=None,
        metavar=("START", "END"),
        help="GT sample window covered by the clip (used as the comparison reference; "
        "the figure still draws the full GT in GT frame 0).",
    )
    parser.add_argument(
        "--no-gt-window",
        action="store_true",
        help="Ignore the teacher's embedded gt_window; compare it against the full GT.",
    )
    parser.add_argument("--plane", choices=["xz", "xy", "yz"], default="xz")
    parser.add_argument(
        "--align",
        choices=["auto", "origin", "none", "scale", "sim3"],
        default="auto",
        help="auto=每条第 0 帧对齐（GT/锚定教师->GT 帧 0，模型->自身帧 0），仅长度比明显异常"
        "（<0.3 或 >3）的任意尺度曲线再做 Sim(3) 显示对齐；"
        "origin=同 auto 的帧对齐但不做任何尺度拟合；none=保留原始世界系（仅调试；"
        "TartanGround NED 会压成直线）；scale/sim3 仅用于显示",
    )
    parser.add_argument(
        "--teacher-out",
        type=Path,
        default=None,
        help="额外写一张教师伪 GT 单图（与总线路图同一显示系）",
    )
    parser.add_argument("--title", default="Route map: dataset GT vs teacher pseudo-GT vs model")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--strict", action="store_true", help="Fail if teacher or pred is missing.")
    parser.add_argument("--no-plot", action="store_true", help="Metrics only (no matplotlib).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    provided = {"gt": args.gt, "teacher": args.teacher, "pred": args.pred}
    missing = [role for role, path in provided.items() if path is None]
    if missing and args.strict:
        print(f"[error] --strict 要求三条线齐全，缺少: {', '.join(missing)}")
        return 2
    for role in missing:
        print(f"[warn] 缺少 {role}（{LABELS[role]}），图上只有其余曲线")

    curves: dict[str, np.ndarray] = {}
    times: dict[str, np.ndarray] = {}
    paths: dict[str, Path] = {}
    for role in ROLES:
        path = provided[role]
        if path is None:
            continue
        try:
            poses, loaded_times = load_trajectory(path)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[error] {LABELS[role]}: {exc}")
            return 2
        curves[role] = poses
        times[role] = loaded_times
        paths[role] = Path(path)

    teacher_info = _teacher_metadata(provided.get("teacher"))
    teacher_gt_anchored = bool(teacher_info.get("gt_anchored"))

    print("=== inputs ===")
    for role in ROLES:
        if role in curves:
            print(
                f"  {LABELS[role]:20s} path={paths[role]}\n"
                f"  {'':20s} frames={len(curves[role]):6d}  "
                f"duration={_duration(times[role]):7.1f} {_time_kind(times[role])}  "
                f"length={path_length(curves[role]):10.3f} m"
            )
    if "teacher" in curves:
        if teacher_gt_anchored:
            print("[teacher] frame: GT world (anchored) -> expressed in GT frame 0")
        else:
            print("[teacher] frame: own frame 0 (not GT-anchored => not using GT T0)")

    # Optional GT sample window covered by the clip. It is a comparison
    # reference only: the figure always draws the full GT in GT frame 0 so it
    # matches gt_odometry.png (no silent rotation/translation to frame `start`).
    window: tuple[int, int, str] | None = None
    explicit_window = bool(args.gt_window)
    if args.gt_window:
        window = (int(args.gt_window[0]), int(args.gt_window[1]), "--gt-window")
    elif "teacher" in curves and teacher_gt_anchored and not args.no_gt_window:
        raw_window = teacher_info.get("gt_window")
        if isinstance(raw_window, tuple):
            window = raw_window

    # Put every curve into a camera-0 frame. GT and curves sharing its world
    # frame (anchored teacher) use inv(T0_gt); own-world curves (model,
    # unanchored teacher) use their own inv(T0). This matches the single plots
    # (plot_gt_odometry / plot_model_odometry / run_odometry --plot).
    if args.align != "none" and "gt" in curves:
        gt_world_roles = {"gt"}
        if "teacher" in curves and teacher_gt_anchored:
            gt_world_roles.add("teacher")
        curves = align_to_reference_frame(curves, gt_world_roles=gt_world_roles)
        own_roles = [role for role in curves if role not in gt_world_roles]
        anchor_text = "gt"
        if "teacher" in curves and teacher_gt_anchored:
            anchor_text = "gt, teacher"
        message = f"[align] frame: {anchor_text} -> GT frame 0 (inv(T0_gt) @ T)"
        if own_roles:
            message += "; " + ", ".join(own_roles) + " -> own frame 0 (inv(T0) @ T)"
        print(message)
    elif args.align == "none":
        for role in ("gt", "teacher"):
            if role in curves and _looks_edge_on(curves[role], args.plane):
                print(
                    f"[warn] {LABELS[role]} 在 {args.plane} 投影几乎是直线（世界系不是相机系，"
                    f"例如 TartanGround NED 的 z 轴朝下）；--align none 只用于调试原始坐标，"
                    f"要俯视形状请用 --align auto/origin"
                )

    gt_window_info: dict[str, object] | None = None
    gt_window_slice: tuple[int, int] | None = None
    teacher_frames = len(curves["teacher"]) if "teacher" in curves else 0
    if window is not None and "gt" in curves:
        start, end, source = window
        original = len(curves["gt"])
        start = max(0, min(int(start), original - 1))
        end = max(start, min(int(end), original - 1))
        if start > 0 or end < original - 1:
            window_len = end - start + 1
            gt_window_slice = (start, end)
            print(
                f"[window] {source}: GT[{start}..{end}] "
                f"({window_len}/{original} samples, "
                f"{path_length(curves['gt'][start : end + 1]):.1f} m) "
                f"used as comparison reference; full GT stays in the figure"
            )
            if teacher_frames and window_len > 0:
                frames_ratio = teacher_frames / float(window_len)
                if frames_ratio > 1.5 or frames_ratio < 0.67:
                    print(
                        f"[warn] teacher {teacher_frames} 帧覆盖 GT {window_len} 个样本"
                        f"（{frames_ratio:.2f}x）：请确认教师输入帧来自同一序列/同一抽帧率"
                        f"（例如 P0002 vs P0003、--stride、fps 不一致）"
                    )
            gt_window_info = {
                "start": start,
                "end": end,
                "source": source,
                "original_frames": original,
                "teacher_frames": teacher_frames or None,
            }
        else:
            print(f"[window] {source} covers the full GT [{start}..{end}]")
    elif "teacher" in curves and "gt" in curves:
        ratio = path_length(curves["teacher"]) / max(path_length(curves["gt"]), 1e-9)
        if ratio < 0.9 or ratio > 1.1:
            print(
                f"[warn] teacher 长度 {path_length(curves['teacher']):.1f} m "
                f"与 GT 长度比 {ratio:.2f}；若视频只覆盖 GT 的一段，请重新 stitch "
                f"（写入 gt_window）或加 --gt-window START END"
            )

    # Per-role comparison references. A teacher covering only part of the GT
    # is compared against that GT slice; a full-sequence model against the full
    # GT. This keeps `pred` metrics identical with/without --teacher.
    metric_references: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    gt_full = curves["gt"]
    gt_times_full = times.get("gt")
    if "teacher" in curves:
        if gt_window_slice is not None:
            s, e = gt_window_slice
            metric_references["teacher"] = (
                gt_full[s : e + 1],
                gt_times_full[s : e + 1] if gt_times_full is not None else None,
            )
        else:
            metric_references["teacher"] = (gt_full, gt_times_full)
    pred_window = False
    if "pred" in curves:
        if gt_window_slice is not None and explicit_window:
            pred_window = True
        elif gt_window_slice is not None and "teacher" in curves:
            # Auto window came from the teacher. A model run on the full source
            # (e.g. GT shard with the same frame count as full GT) still matches
            # the full GT; a partial-clip model matches the teacher window.
            full_n = len(gt_full)
            pred_n = len(curves["pred"])
            pred_window = not (full_n > 0 and pred_n >= 0.9 * full_n)
        if pred_window:
            assert gt_window_slice is not None
            s, e = gt_window_slice
            metric_references["pred"] = (
                gt_full[s : e + 1],
                gt_times_full[s : e + 1] if gt_times_full is not None else None,
            )
            print(f"[window] pred compared against the same GT window [{s}..{e}]")
        else:
            metric_references["pred"] = (gt_full, gt_times_full)

    metrics = build_metrics(curves, times, references=metric_references)
    display_curves = dict(curves)
    display_scale: dict[str, float] = {}
    align_mode = args.align

    def reference_for(role: str) -> tuple[np.ndarray, np.ndarray | None]:
        return metric_references.get(role, (gt_full, gt_times_full))

    if align_mode == "auto" and "gt" in curves:
        for role in ("teacher", "pred"):
            if role not in curves:
                continue
            ref_poses, ref_times = reference_for(role)
            ref_len = max(path_length(ref_poses), 1e-9)
            needs, ratio, ate = _needs_sim3(
                ref_poses, ref_len, ref_times, curves[role], times.get(role)
            )
            print(
                f"[align] auto {LABELS[role]:20s} length/GT={ratio:5.2f}  "
                f"origin_pos_ATE={ate:8.2f} m  "
                f"-> {'sim3' if needs else 'none'}"
            )
            if needs:
                aligned, factors = align_sim3_to_reference(
                    {"gt": ref_poses, role: curves[role]}
                )
                display_curves[role] = aligned[role]
                if role in factors:
                    display_scale[role] = factors[role]
    elif align_mode in ("scale", "sim3") and "gt" in curves:
        for role in ("teacher", "pred"):
            if role not in curves:
                continue
            ref_poses, _ = reference_for(role)
            single = {"gt": ref_poses, role: curves[role]}
            if align_mode == "scale":
                aligned, factors = scale_to_reference(single)
            else:
                aligned, factors = align_sim3_to_reference(single)
            display_curves[role] = aligned[role]
            if role in factors:
                display_scale[role] = factors[role]

    if display_scale:
        factors = ", ".join(f"{LABELS[r]} x{s:.3f}" for r, s in display_scale.items())
        print(f"[align] {align_mode} display only (metrics stay strict): {factors}")
        for role in display_scale:
            if role not in display_curves:
                continue
            ref_poses, _ = reference_for(role)
            ref_len = path_length(ref_poses)
            if ref_len <= 1e-9:
                continue
            length = path_length(display_curves[role])
            ratio = length / ref_len
            if abs(ratio - 1.0) > 0.05:
                print(
                    f"[warn] {LABELS[role]} 显示对齐后长度 {length:.1f} m vs GT {ref_len:.1f} m "
                    f"(比值 {ratio:.2f})；这是轨迹本身的尺度/漂移/漏段，不是画图问题"
                )

    payload = {
        "reference": "gt",
        "align": align_mode,
        "plane": args.plane,
        "curves": metrics,
        "inputs": {
            role: {
                "path": str(paths[role]),
                "frames": len(curves[role]),
                "duration_s": round(_duration(times.get(role)), 3),
                "length_m": round(float(path_length(curves[role])), 3),
            }
            for role in ROLES
            if role in curves
        },
    }
    if display_scale:
        payload["display_scale"] = display_scale
    if gt_window_info is not None:
        gt_window_info["pred_uses_window"] = bool(pred_window)
        payload["gt_window"] = gt_window_info
    if args.teacher_out is not None and "teacher" in curves:
        payload["teacher_plot"] = str(args.teacher_out)
    if metrics:
        print("\n=== strict SE(3) metrics vs dataset GT ===")
        for role, values in metrics.items():
            print(
                f"  {LABELS[role]:20s} frames={values['frames']:6d} "
                f"(src {values['gt_frames']}/{values['pred_frames']})  "
                f"ATE={values['ate_se3_m']:.4f} m (pos {values['ate_position_m']:.4f} m)  "
                f"scale_err={values['scale_error_pct']:.2f}%  "
                f"RPE rot/trans={values['rpe_rot_deg']:.3f} deg / {values['rpe_trans_m']:.4f} m"
            )

    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[out] {args.metrics_json}")

    if args.no_plot:
        print("[plot] skipped (--no-plot)")
        return 0

    ordered: list[tuple[str, np.ndarray]] = []
    captions: list[str] = []
    for role in ROLES:
        if role not in display_curves:
            continue
        ordered.append((LABELS[role], display_curves[role]))
        # Caption must show the SOURCE length, not the display-scaled length.
        caption = curve_caption(LABELS[role], curves[role])
        factor = display_scale.get(role)
        if factor and abs(factor - 1.0) > 1e-6:
            caption += f" [display x{factor:.2f}]"
        captions.append(caption)
    try:
        plot_curves(
            ordered,
            args.out,
            plane=args.plane,
            title=args.title,
            dpi=args.dpi,
            colors=[STYLES[role][0] for role in ROLES if role in curves],
            linestyles=[STYLES[role][1] for role in ROLES if role in curves],
            captions=captions,
        )
    except RuntimeError as exc:
        print(f"[plot] {exc}")
        return 3

    # Teacher-only figure: the route map hides the teacher's own shape when the
    # anchored teacher overlaps the GT almost perfectly.
    if args.teacher_out is not None and "teacher" in display_curves:
        caption = curve_caption(LABELS["teacher"], curves["teacher"])
        factor = display_scale.get("teacher")
        if factor and abs(factor - 1.0) > 1e-6:
            caption += f" [display x{factor:.2f}]"
        teacher_title = f"Teacher pseudo-GT odometry · {paths['teacher'].stem}"
        if "teacher" in display_scale:
            teacher_title += " (display Sim3)"
        elif args.align != "none":
            teacher_title += " (GT frame 0)" if teacher_gt_anchored else " (own frame 0)"
        try:
            plot_curves(
                [(LABELS["teacher"], display_curves["teacher"])],
                args.teacher_out,
                plane=args.plane,
                title=teacher_title,
                dpi=args.dpi,
                colors=[STYLES["teacher"][0]],
                linestyles=[STYLES["teacher"][1]],
                captions=[caption],
            )
        except RuntimeError as exc:
            print(f"[plot] {exc}")
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
