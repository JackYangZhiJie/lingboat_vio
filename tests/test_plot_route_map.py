"""Route map: three-curve metrics, strict mode, missing inputs (no matplotlib needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / "scripts"
_LOCATIONS = {
    "plot_route_map": "test/plot",
    "plot_trajectory": "test/plot",
    "eval_se3_metric": "test/eval",
    "stitch_trajectories": "dataset/teacher",
}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_ROOT / _LOCATIONS[name] / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _straight(n: int = 5, step: float = 1.0) -> np.ndarray:
    poses = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n) * step
    return poses


def _write(path: Path, poses: np.ndarray) -> Path:
    np.savez_compressed(path, pose_c2w_metric=poses.astype(np.float32),
                        timestamps=np.arange(len(poses), dtype=np.float64))
    return path


def test_route_map_metrics_json_has_three_roles(tmp_path: Path) -> None:
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _straight())
    teacher_poses = _straight(step=1.1)  # constant offsets would vanish under frame-0 alignment
    teacher = _write(tmp_path / "teacher.npz", teacher_poses)
    pred_poses = _straight(step=0.9)
    pred = _write(tmp_path / "pred.npz", pred_poses)
    metrics = tmp_path / "route_metrics.json"

    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--pred", str(pred),
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["reference"] == "gt"
    assert set(payload["curves"]) == {"teacher", "pred"}
    assert payload["curves"]["teacher"]["ate_se3_m"] > 0.0
    assert payload["curves"]["pred"]["scale_error_pct"] > 0.0
    for key in ("ate_se3_m", "rpe_trans_m", "rpe_rot_deg", "gt_length_m", "pred_length_m"):
        assert key in payload["curves"]["teacher"]


def test_strict_mode_requires_teacher_and_pred(tmp_path: Path) -> None:
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _straight())
    rc = mod.main(["--gt", str(gt), "--strict", "--no-plot"])
    assert rc == 2


def test_non_strict_mode_warns_and_still_reports(tmp_path: Path) -> None:
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _straight())
    pred = _write(tmp_path / "pred.npz", _straight(step=0.8))
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--pred", str(pred),
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert set(payload["curves"]) == {"pred"}


def test_build_metrics_matches_strict_eval() -> None:
    evaluate = _load("eval_se3_metric").evaluate_se3_metric
    mod = _load("plot_route_map")
    gt = _straight()
    pred = _straight(step=1.1)
    values = mod.build_metrics({"gt": gt, "pred": pred})
    direct = evaluate(pred, gt)
    assert np.isclose(values["pred"]["ate_se3_m"], round(direct["ate_se3_m"], 6))
    assert np.isclose(values["pred"]["scale_error_pct"], round(direct["scale_error_pct"], 6))


def test_diagnostic_metrics_separate_scale_from_shape() -> None:
    """A uniformly shrunk route is a global scale error, not a local shape error."""
    mod = _load("plot_route_map")
    gt = _l_shape()
    pred = gt.copy()
    pred[:, :3, 3] *= 0.8
    values = mod.build_metrics({"gt": gt, "pred": pred})["pred"]
    assert values["ate_position_m"] > 0.1
    assert values["ate_position_sim3_m"] < 1e-6
    assert values["ate_position_arclength_m"] < 1e-6
    assert np.isclose(values["sim3_scale"], 1.25, rtol=1e-3)


def test_build_metrics_resamples_different_frame_rates() -> None:
    """GT 9 poses @1 m vs pred 5 poses @2 m: same route, different sampling."""
    mod = _load("plot_route_map")
    gt = _straight(n=9, step=1.0)    # length 8 m
    pred = _straight(n=5, step=2.0)  # length 8 m, half the frames
    values = mod.build_metrics({"gt": gt, "pred": pred})
    assert values["pred"]["frames"] > 5
    assert values["pred"]["gt_frames"] == 9
    assert values["pred"]["pred_frames"] == 5
    assert values["pred"]["ate_se3_m"] < 1e-6
    assert values["pred"]["scale_error_pct"] < 1e-6


def test_auto_alignment_is_per_curve(tmp_path: Path) -> None:
    """A tiny model must not force an already-anchored teacher to be rescaled."""
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _l_shape(step=1.0))
    teacher = _write(tmp_path / "teacher.npz", _l_shape(step=1.0))
    pred = _write(tmp_path / "pred.npz", _l_shape(step=0.01))
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--pred", str(pred),
        "--align", "auto",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert set(payload["display_scale"]) == {"pred"}
    assert payload["inputs"]["gt"]["frames"] == 7
    assert payload["inputs"]["teacher"]["frames"] == 7
    assert payload["inputs"]["pred"]["frames"] == 7


def test_auto_alignment_ignores_teacher_rotation_convention() -> None:
    """Teacher rotation blocks may differ; route maps only use camera centres."""
    mod = _load("plot_route_map")
    gt = _l_shape(step=1.0)
    teacher = gt.copy()
    c, s = np.cos(np.deg2rad(90.0)), np.sin(np.deg2rad(90.0))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    teacher[:, :3, :3] = np.einsum("ij,njk->nik", rot, teacher[:, :3, :3])

    needs, ratio, ate = mod._needs_sim3(
        gt, mod.path_length(gt), None, teacher, None
    )
    assert not needs
    assert np.isclose(ratio, 1.0)
    assert ate < 1e-6


def test_auto_does_not_rescale_metric_length_mismatch(tmp_path: Path) -> None:
    """A 16% length mismatch in a metric frame is real error, not arbitrary scale."""
    mod = _load("plot_route_map")
    gt_poses = _l_shape(step=1.0)
    gt = _write(tmp_path / "gt.npz", gt_poses)
    teacher_poses = gt_poses.copy()
    teacher_poses[:, :3, 3] *= 1.16
    teacher = _write(tmp_path / "teacher.npz", teacher_poses)
    pred = _write(tmp_path / "pred.npz", _l_shape(step=0.01))
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--pred", str(pred),
        "--align", "auto",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert "teacher" not in payload.get("display_scale", {})
    assert "pred" in payload["display_scale"]


def test_auto_fits_teacher_when_scale_is_arbitrary(tmp_path: Path) -> None:
    """A gross scale mismatch (4x) still gets a display-only Sim(3) fit."""
    mod = _load("plot_route_map")
    gt_poses = _l_shape(step=1.0)
    gt = _write(tmp_path / "gt.npz", gt_poses)
    teacher_poses = gt_poses.copy()
    teacher_poses[:, :3, 3] *= 4.0
    teacher = _write(tmp_path / "teacher.npz", teacher_poses)
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--align", "auto",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert "teacher" in payload["display_scale"]
    assert np.isclose(payload["display_scale"]["teacher"], 0.25, rtol=1e-3)


def test_teacher_gt_window_only_changes_comparison_reference(tmp_path: Path) -> None:
    """GT stays full/frame-0 for display; teacher is compared against its slice."""
    mod = _load("plot_route_map")
    gt_poses = _straight(n=100, step=1.0)
    gt = _write(tmp_path / "gt.npz", gt_poses)
    teacher_poses = gt_poses[20:70]
    teacher = tmp_path / "teacher.npz"
    np.savez_compressed(
        teacher,
        pose_c2w_metric=teacher_poses.astype(np.float32),
        timestamps=np.arange(len(teacher_poses), dtype=np.float64),
        gt_window_start=np.int32(20),
        gt_window_end=np.int32(69),
        stitch_report_json=np.asarray(json.dumps({
            "gt_anchors": [
                {"used": True, "accepted": True, "window_start": 20, "window_end": 69}
            ],
        })),
    )
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["gt_window"]["start"] == 20
    assert payload["gt_window"]["end"] == 69
    # The figure's GT curve is still the full route (same as gt_odometry.png).
    assert payload["inputs"]["gt"]["frames"] == 100
    # Only the teacher's metric reference is sliced to [20..69].
    assert payload["curves"]["teacher"]["gt_frames"] == 50
    assert np.isclose(payload["curves"]["teacher"]["gt_length_m"], 49.0, rtol=1e-6)
    assert payload["curves"]["teacher"]["ate_position_m"] < 1e-6


def test_pred_own_frame_is_not_rotated_by_gt_world(tmp_path: Path) -> None:
    """A model in its own frame 0 must not receive the GT world's inv(T0_gt)."""
    mod = _load("plot_route_map")
    route = _l_shape(step=10.0)
    rot_world_cam = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    gt_world = route.copy()
    gt_world[:, :3, :3] = rot_world_cam @ route[:, :3, :3]
    gt_world[:, :3, 3] = route[:, :3, 3] @ rot_world_cam.T + np.array([120.0, 200.0, 300.0])
    gt = _write(tmp_path / "gt.npz", gt_world)
    # Perfect model output: GT expressed in its own camera-0 frame (T0 = I).
    pred_own = np.einsum(
        "ij,njk->nik", np.linalg.inv(gt_world[0]), gt_world
    )
    pred = _write(tmp_path / "pred.npz", pred_own)
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--pred", str(pred),
        "--align", "auto",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["curves"]["pred"]["ate_se3_m"] < 1e-6
    assert payload["curves"]["pred"]["ate_position_m"] < 1e-6
    assert payload["curves"]["pred"]["scale_error_pct"] < 1e-6
    assert "display_scale" not in payload


def test_pred_metrics_ignore_teacher_partial_window(tmp_path: Path) -> None:
    """A full-sequence model keeps full-GT metrics even if the teacher is partial."""
    mod = _load("plot_route_map")
    gt_poses = _straight(n=100, step=1.0)
    gt = _write(tmp_path / "gt.npz", gt_poses)
    pred = _write(tmp_path / "pred.npz", _straight(n=100, step=1.1))
    m_without = tmp_path / "without.json"
    rc = mod.main([
        "--gt", str(gt),
        "--pred", str(pred),
        "--align", "auto",
        "--metrics-json", str(m_without),
        "--no-plot",
    ])
    assert rc == 0
    teacher = tmp_path / "teacher.npz"
    np.savez_compressed(
        teacher,
        pose_c2w_metric=gt_poses[20:70].astype(np.float32),
        timestamps=np.arange(50, dtype=np.float64),
        gt_window_start=np.int32(20),
        gt_window_end=np.int32(69),
        stitch_report_json=np.asarray(json.dumps({
            "gt_anchors": [
                {"used": True, "accepted": True, "window_start": 20, "window_end": 69}
            ],
        })),
    )
    m_with = tmp_path / "with.json"
    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--pred", str(pred),
        "--align", "auto",
        "--metrics-json", str(m_with),
        "--no-plot",
    ])
    assert rc == 0
    a = json.loads(m_without.read_text(encoding="utf-8"))
    b = json.loads(m_with.read_text(encoding="utf-8"))
    assert b["curves"]["pred"] == a["curves"]["pred"]
    assert b["curves"]["pred"]["gt_frames"] == 100
    assert b["curves"]["teacher"]["gt_frames"] == 50
    assert "display_scale" not in b


def test_teacher_metadata_rejects_window_after_anchor_fallback(tmp_path: Path) -> None:
    """A fallback stitch is in the teacher's own world; never trust its window."""
    mod = _load("plot_route_map")
    path = tmp_path / "teacher.npz"
    np.savez_compressed(
        path,
        pose_c2w_metric=_straight(n=5).astype(np.float32),
        timestamps=np.arange(5, dtype=np.float64),
        gt_window_start=np.int32(20),
        gt_window_end=np.int32(69),
        stitch_report_json=np.asarray(json.dumps({
            "gt_anchor_fallback": True,
            "gt_anchors": [
                {"used": True, "accepted": True, "window_start": 20, "window_end": 69}
            ],
        })),
    )
    info = mod._teacher_metadata(path)
    assert info["gt_anchored"] is False
    assert info["gt_window"] is None


def test_scale_to_reference_only_scales_translations() -> None:
    mod = _load("plot_route_map")
    gt = _straight(step=1.0)    # length 4
    pred = _straight(step=0.1)  # length 0.4
    scaled, factors = mod.scale_to_reference({"gt": gt, "pred": pred})
    assert np.isclose(factors["pred"], 10.0)
    assert np.isclose(mod.path_length(scaled["pred"]), mod.path_length(gt))
    assert np.allclose(scaled["pred"][:, :3, :3], pred[:, :3, :3])


def _l_shape(step: float = 1.0) -> np.ndarray:
    pts = [(i * step, 0.0, 0.0) for i in range(4)]
    pts += [(3 * step, 0.0, j * step) for j in range(1, 4)]
    poses = np.tile(np.eye(4, dtype=np.float64), (len(pts), 1, 1))
    poses[:, 0, 3] = [p[0] for p in pts]
    poses[:, 2, 3] = [p[2] for p in pts]
    return poses


def test_align_sim3_recovers_rotated_scaled_route() -> None:
    mod = _load("plot_route_map")
    gt = _l_shape()
    c, s = np.cos(np.deg2rad(35.0)), np.sin(np.deg2rad(35.0))
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    pred = gt.copy()
    pred[:, :3, :3] = np.einsum("ij,njk->nik", rot, pred[:, :3, :3])
    pred[:, :3, 3] = 0.4 * (pred[:, :3, 3] @ rot.T) + np.array([5.0, 0.0, -3.0])

    aligned, factors = mod.align_sim3_to_reference({"gt": gt, "pred": pred})
    assert np.isclose(factors["pred"], 2.5, rtol=1e-3)
    assert np.isclose(mod.path_length(aligned["pred"]), mod.path_length(gt), rtol=1e-3)
    assert np.allclose(aligned["pred"][:, :3, 3], gt[:, :3, 3], atol=1e-6)


def test_align_to_reference_frame_unflattens_ned_world() -> None:
    """TartanGround world poses are NED (z down): raw xz is a line, GT frame is not.

    Regression for "route map 三条线是一条直线": the GT route lives in the x-z
    plane of its first camera, but the AirSim world frame puts "down" on z, so a
    raw world x/z projection views the ground plane edge-on.
    """
    mod = _load("plot_route_map")
    route = _l_shape(step=10.0)  # camera frame, ground plane = x-z (60 m route)
    rot_world_cam = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    world = route.copy()
    world[:, :3, :3] = rot_world_cam @ route[:, :3, :3]
    world[:, :3, 3] = route[:, :3, 3] @ rot_world_cam.T + np.array([120.0, 200.0, 300.0])

    raw = mod.project_points(world, "xz")
    assert np.ptp(raw[:, 1]) < 1e-6  # world z is constant "down"
    assert mod._looks_edge_on(world, "xz")

    aligned = mod.align_to_reference_frame({"gt": world, "teacher": world.copy()})
    pts = mod.project_points(aligned["gt"], "xz")
    assert np.ptp(pts[:, 1]) > 1.0  # ground plane is visible again
    assert not mod._looks_edge_on(aligned["gt"], "xz")
    # Relative geometry of curves sharing the GT world frame is preserved.
    assert np.allclose(aligned["gt"], aligned["teacher"])


def test_cli_teacher_out_writes_single_plot(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _l_shape())
    teacher = _write(tmp_path / "tg_x_teacher.npz", _l_shape())
    out_png = tmp_path / "route_map.png"
    teacher_png = tmp_path / "teacher_odometry.png"
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--teacher", str(teacher),
        "--out", str(out_png),
        "--teacher-out", str(teacher_png),
        "--metrics-json", str(metrics),
    ])
    assert rc == 0
    assert out_png.is_file()
    assert teacher_png.is_file()
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["teacher_plot"] == str(teacher_png)


def test_align_sim3_cli_writes_display_scale(tmp_path: Path) -> None:
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _l_shape())
    pred_poses = _l_shape()
    pred_poses[:, :3, 3] *= 0.5
    pred_poses[:, :3, 3] += np.array([3.0, 0.0, 4.0])
    pred = _write(tmp_path / "pred.npz", pred_poses)
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--pred", str(pred),
        "--align", "sim3",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["align"] == "sim3"
    assert np.isclose(payload["display_scale"]["pred"], 2.0, rtol=1e-3)
    # 严格指标仍按原尺度（0.5x）
    assert payload["curves"]["pred"]["scale_error_pct"] > 40.0


def test_align_scale_keeps_metrics_strict(tmp_path: Path) -> None:
    mod = _load("plot_route_map")
    gt = _write(tmp_path / "gt.npz", _straight(step=1.0))
    pred = _write(tmp_path / "pred.npz", _straight(step=0.1))
    metrics = tmp_path / "m.json"
    rc = mod.main([
        "--gt", str(gt),
        "--pred", str(pred),
        "--align", "scale",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert np.isclose(payload["display_scale"]["pred"], 10.0)
    # 严格指标仍然是原尺度（0.4m vs 4m -> 90%），说明缩放只影响显示
    assert payload["curves"]["pred"]["scale_error_pct"] > 80.0
