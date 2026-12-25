"""run_odometry.maybe_plot must match plot_trajectory's frame-0 aligned view."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test" / "odometry" / "run_odometry.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_odometry", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _poses(xyz: np.ndarray) -> np.ndarray:
    poses = np.tile(np.eye(4, dtype=np.float64), (len(xyz), 1, 1))
    poses[:, :3, 3] = xyz
    return poses


def test_maybe_plot_aligns_curves_like_plot_trajectory(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    import plot_trajectory as pt

    captured: dict[str, object] = {}

    def fake_plot_curves(curves, out_png, **kwargs):
        captured["curves"] = [(name, np.asarray(poses, dtype=np.float64).copy()) for name, poses in curves]
        captured["out"] = out_png
        captured["kwargs"] = kwargs

    monkeypatch.setattr(pt, "plot_curves", fake_plot_curves)

    poses = _poses(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]))
    gt = _poses(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]))
    # Teacher shards keep native C2W poses: GT may sit in an arbitrary world frame.
    transform = np.eye(4)
    transform[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    transform[:3, 3] = [10.0, -4.0, 7.0]
    gt_world = np.einsum("ij,njk->nik", transform, gt)

    out_png = tmp_path / "trajectory.png"
    mod.maybe_plot(poses, gt_world, out_png)

    curves = captured["curves"]
    assert [name for name, _ in curves] == ["odometry", "ground truth"]
    for _, curve in curves:
        assert np.allclose(curve[0], np.eye(4), atol=1e-9)
    assert np.allclose(curves[1][1][:, :3, 3], gt[:, :3, 3], atol=1e-5)
    assert captured["out"] == out_png
    assert captured["kwargs"].get("plane") == "xz"
    assert captured["kwargs"].get("linestyles") == ["-", "--"]


def test_maybe_plot_without_gt_plots_single_curve(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    import plot_trajectory as pt

    captured: dict[str, object] = {}

    def fake_plot_curves(curves, out_png, **kwargs):
        captured["curves"] = list(curves)

    monkeypatch.setattr(pt, "plot_curves", fake_plot_curves)
    poses = _poses(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))

    mod.maybe_plot(poses, None, tmp_path / "trajectory.png")

    assert [name for name, _ in captured["curves"]] == ["odometry"]
