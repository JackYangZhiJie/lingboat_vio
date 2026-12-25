"""Trajectory loading / alignment / projection and the plot CLI (works without matplotlib)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test" / "plot" / "plot_trajectory.py"


def _load():
    spec = importlib.util.spec_from_file_location("plot_trajectory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _straight(n: int = 4, step: float = 1.0) -> np.ndarray:
    poses = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n) * step
    return poses


def _write_npz(path: Path, poses: np.ndarray, times: np.ndarray | None = None) -> Path:
    payload = {"pose_c2w_metric": poses.astype(np.float32)}
    if times is not None:
        payload["timestamps"] = times
    np.savez_compressed(path, **payload)
    return path


def test_align_origin_puts_first_frame_at_identity_and_keeps_geometry() -> None:
    mod = _load()
    poses = _straight()
    shifted = poses.copy()
    shifted[:, :3, 3] += np.array([100.0, -50.0, 25.0])
    # rotate the whole trajectory 90 deg about y as well
    rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    shifted[:, :3, :3] = rot @ shifted[:, :3, :3]
    shifted[:, :3, 3] = shifted[:, :3, 3] @ rot.T

    aligned = mod.align_origin(shifted)
    assert np.allclose(aligned[0], np.eye(4), atol=1e-9)
    assert np.allclose(aligned[:, :3, 3], _straight()[:, :3, 3], atol=1e-9)
    assert np.isclose(mod.path_length(aligned), mod.path_length(poses))


def test_project_points_planes() -> None:
    mod = _load()
    poses = _straight()
    poses[:, 1, 3] = 7.0  # constant y
    assert np.allclose(mod.project_points(poses, "xz")[:, 1], 0.0)
    assert np.allclose(mod.project_points(poses, "xy")[:, 1], 7.0)
    assert np.allclose(mod.project_points(poses, "yz")[:, 0], 7.0)
    try:
        mod.project_points(poses, "aero")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unsupported plane must raise")


def test_load_npz_tum_csv_are_equivalent(tmp_path: Path) -> None:
    mod = _load()
    poses = _straight()
    times = np.arange(len(poses), dtype=np.float64) * 0.1

    npz = _write_npz(tmp_path / "a.npz", poses, times)
    tum = tmp_path / "a.tum"
    tum.write_text(
        "\n".join(f"{t:.3f} {x:.6f} 0 0 0 0 0 1" for t, x in zip(times, poses[:, 0, 3])) + "\n",
        encoding="utf-8",
    )
    csv_path = tmp_path / "a.csv"
    lines = ["frame,t,x,y,z,qx,qy,qz,qw,speed_mps"]
    for i, (t, x) in enumerate(zip(times, poses[:, 0, 3])):
        lines.append(f"{i},{t:.3f},{x:.6f},0,0,0,0,0,1,0")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for path in (npz, tum, csv_path):
        loaded, loaded_t = mod.load_trajectory(path)
        assert loaded.shape == poses.shape
        assert np.allclose(loaded[:, :3, 3], poses[:, :3, 3], atol=1e-5)
        assert len(loaded_t) == len(poses)


def test_caption_contains_frames_and_length() -> None:
    mod = _load()
    text = mod.curve_caption("dataset GT", _straight())
    assert "dataset GT" in text
    assert "4 frames" in text
    assert "3.0 m" in text


def test_cli_no_plot_writes_metrics(tmp_path: Path) -> None:
    mod = _load()
    gt = _write_npz(tmp_path / "gt.npz", _straight())
    pred_poses = _straight(step=0.9)  # a constant offset would be removed by frame-0 alignment
    pred = _write_npz(tmp_path / "pred.npz", pred_poses)
    metrics = tmp_path / "metrics.json"

    rc = mod.main([
        "--curve", f"gt={gt}",
        "--curve", f"pred={pred}",
        "--reference", "gt",
        "--metrics-json", str(metrics),
        "--no-plot",
    ])
    assert rc == 0
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["reference"] == "gt"
    assert payload["curves"]["pred"]["frames"] == 4
    assert payload["curves"]["pred"]["ate_se3_m"] > 0.0


def test_cli_missing_file_returns_2(tmp_path: Path) -> None:
    mod = _load()
    rc = mod.main(["--curve", f"gt={tmp_path / 'nope.npz'}", "--no-plot"])
    assert rc == 2


def test_cli_duplicate_curve_names_are_rejected(tmp_path: Path) -> None:
    mod = _load()
    npz = _write_npz(tmp_path / "a.npz", _straight())
    rc = mod.main(["--curve", f"gt={npz}", "--curve", f"gt={npz}", "--no-plot"])
    assert rc == 2


def test_cli_bad_curve_spec_is_rejected() -> None:
    mod = _load()
    parser = mod._build_parser()
    try:
        parser.parse_args(["--curve", "no-equals-sign"])
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover
        raise AssertionError("invalid --curve must fail argparse")


def test_cli_dashes_reference_curve(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    gt = _write_npz(tmp_path / "teacher.npz", _straight(step=1.0))
    pred = _write_npz(tmp_path / "model.npz", _straight(step=0.9))
    captured: dict[str, object] = {}

    def fake_plot_curves(curves, out_png, **kwargs):
        captured["names"] = [name for name, _ in curves]
        captured["linestyles"] = kwargs.get("linestyles")

    monkeypatch.setattr(mod, "plot_curves", fake_plot_curves)
    rc = mod.main([
        "--curve", f"model={pred}",
        "--curve", f"teacher={gt}",
        "--reference", "teacher",
        "--out", str(tmp_path / "compare.png"),
    ])
    assert rc == 0
    assert captured["names"] == ["model", "teacher"]
    assert captured["linestyles"] == ["-", "--"]


def test_plot_curves_without_matplotlib_gives_actionable_error(tmp_path: Path) -> None:
    import importlib.util as iu

    mod = _load()
    out = tmp_path / "plot.png"
    try:
        mod.plot_curves([("gt", _straight())], out)
    except RuntimeError as exc:
        assert "matplotlib" in str(exc)
        assert iu.find_spec("matplotlib") is None
    else:
        assert out.is_file()
