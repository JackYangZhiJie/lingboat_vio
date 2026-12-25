"""Tests for scripts/dataset/validate/check_teacher_vs_dataset_gt.py (raw GT vs teacher, slices)."""

from __future__ import annotations

import csv
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "validate" / "check_teacher_vs_dataset_gt.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_teacher_vs_dataset_gt", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _raw_rows(n: int) -> np.ndarray:
    """n rows of (tx ty tz qx qy qz qw) with non-trivial motion/rotation."""
    rows = np.empty((n, 7), dtype=np.float64)
    for i in range(n):
        yaw = 0.08 * i
        rows[i] = [
            0.35 * i,
            0.05 * i * i,
            0.2 * np.sin(0.2 * i),
            0.0,
            0.0,
            float(np.sin(yaw / 2.0)),
            float(np.cos(yaw / 2.0)),
        ]
    return rows


def _write_raw_tg(seq_dir: Path, n: int, *, zip_images: bool = False) -> list[bytes]:
    seq_dir.mkdir(parents=True, exist_ok=True)
    rows = _raw_rows(n)
    np.savetxt(seq_dir / "pose_lcam_front.txt", rows, fmt="%.9f")
    blobs = [f"raw-image-{i:04d}".encode() for i in range(n)]
    if zip_images:
        with zipfile.ZipFile(seq_dir / "image_lcam_front.zip", "w") as zf:
            for i, blob in enumerate(blobs):
                zf.writestr(f"{i:06d}_lcam_front.png", blob)
    else:
        img_dir = seq_dir / "image_lcam_front"
        img_dir.mkdir()
        for i, blob in enumerate(blobs):
            (img_dir / f"{i:06d}_lcam_front.png").write_bytes(blob)
    return blobs


def _write_frames(frames_dir: Path, blobs: list[bytes]) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, blob in enumerate(blobs):
        p = frames_dir / f"{i:06d}.jpg"
        p.write_bytes(blob)
        paths.append(p)
    return paths


def _transform_gt(gt_poses: np.ndarray, *, scale: float, yaw: float) -> np.ndarray:
    """Apply an arbitrary world rotation + translation + scale to teacher centers."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    tri = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    world_rot = tri @ rot
    out = np.tile(np.eye(4), (len(gt_poses), 1, 1))
    out[:, :3, :3] = np.einsum("ij,njk->nik", world_rot, gt_poses[:, :3, :3])
    out[:, :3, 3] = (gt_poses[:, :3, 3] @ world_rot.T) * scale + np.array([3.0, -2.0, 5.0])
    return out


def _write_teacher_output(
    out_dir: Path,
    poses: np.ndarray,
    frame_paths: list[Path],
    *,
    chunks: int = 1,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(poses)
    chunks = max(1, min(chunks, n))
    splits = np.array_split(np.arange(n), chunks)
    names = []
    for k, idx in enumerate(splits):
        name = f"{k:06d}_{k + len(idx):06d}.npz"
        np.savez(out_dir / name, poses_c2w=poses[idx].astype(np.float32))
        names.append(name)
    manifest = {
        "status": "complete",
        "input_count": n,
        "pose_convention": "C2W",
        "image_paths": [str(p) for p in frame_paths],
        "completed_outputs": names,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _setup_project(tmp_path: Path, *, n: int = 10) -> dict:
    mod = _load()
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    teacher_root = tmp_path / "teacher"
    seq_dir = project / "datasets" / "train" / "tartanground" / "SceneX" / "Data_diff" / "P1000"
    blobs = _write_raw_tg(seq_dir, n)
    gt = mod._TartanGroundGT(seq_dir).poses
    base = "tg_scenex_p1000"
    frames = _write_frames(project / "data" / "frames" / base, blobs)
    teacher_poses = _transform_gt(gt, scale=0.6, yaw=0.7)
    _write_teacher_output(teacher_root / "outputs" / base, teacher_poses, frames, chunks=2)
    return {
        "mod": mod,
        "project": project,
        "teacher_root": teacher_root,
        "seq_dir": seq_dir,
        "gt": gt,
        "blobs": blobs,
        "base": base,
        "out": tmp_path / "report.json",
    }


def test_teacher_vs_raw_gt_single_passes_with_global_sim3(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path)
    csv_path = tmp_path / "per_frame.csv"
    export_dir = tmp_path / "standard_csv"
    code = fx["mod"].main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", fx["base"],
            "--out", str(fx["out"]),
            "--csv", str(csv_path),
            "--export-dir", str(export_dir),
        ]
    )
    assert code == 0
    rows = json.loads(fx["out"].read_text(encoding="utf-8"))
    row = rows[0]
    assert row["status"] == "PASS"
    assert row["mode"] == "single"
    assert row["scale"] == pytest.approx(1.0 / 0.6, rel=1e-3)
    assert row["ate_sim3_rmse_m"] < 1e-3
    assert row["rot_mean_deg"] < 1e-2
    assert row["gt_first_index"] == 0 and row["gt_last_index"] == 9
    assert row["mapping"]["method"] == "image_md5"
    assert row["position_ok"] is True and row["rotation_ok"] is True
    assert set(row["axis_rmse_m"]) == {"x", "y", "z"}
    assert row["axis_rmse_m"]["x"] < 1e-3

    # Standard odometry fields: t / quaternion components / speed_mps.
    assert row["gt_time_step_s"] == pytest.approx(0.1)
    assert row["gt_time_step_source"] == "default"
    assert row["gt_duration_s"] == pytest.approx(0.9)
    assert row["teacher_duration_s"] == pytest.approx(0.9)
    assert row["time_max_diff_s"] == pytest.approx(0.0, abs=1e-9)
    assert row["gt_mean_dt_s"] == pytest.approx(0.1)
    assert set(row["quat_rmse"]) == {"qx", "qy", "qz", "qw"}
    assert max(row["quat_rmse"].values()) < 1e-3
    assert row["speed_rmse_mps"] < 1e-3
    assert row["speed_rmse_ratio"] < 1e-4
    assert row["gt_mean_speed_mps"] > 0
    assert row["teacher_aligned_mean_speed_mps"] == pytest.approx(
        row["gt_mean_speed_mps"], rel=1e-4
    )
    assert row["speed_corr"] == pytest.approx(1.0, abs=1e-4)
    assert row["sample_points"]
    first = row["sample_points"][0]
    assert first["gt_frame"] == 0
    assert first["gt_t_s"] == pytest.approx(0.0)
    assert first["gt_speed_mps"] == pytest.approx(0.0)
    assert len(first["gt_quat_xyzw"]) == 4
    assert first["teacher_aligned_speed_mps"] == pytest.approx(0.0)
    assert "dspeed_mps" in first and "dqx" in first

    assert csv_path.is_file()
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith(
        "group_id,seq_id,status,teacher_frame,gt_frame,gt_t_s,gt_x_m,gt_y_m,gt_z_m,"
        "gt_qx,gt_qy,gt_qz,gt_qw,gt_speed_mps"
    )
    for col in (
        "teacher_raw_qx",
        "teacher_aligned_qx",
        "teacher_aligned_speed_mps",
        "dspeed_mps",
        "dqx",
    ):
        assert col in lines[0].split(",")
    assert len(lines) == 11  # header + 10 frames

    # Standard trajectory exports: exact header, row-aligned GT/aligned teacher.
    header = "frame,t,x,y,z,qx,qy,qz,qw,speed_mps"
    gt_csv = export_dir / f"{fx['base']}_gt.csv"
    raw_csv = export_dir / f"{fx['base']}_teacher_raw.csv"
    aligned_csv = export_dir / f"{fx['base']}_teacher_aligned.csv"
    for path in (gt_csv, raw_csv, aligned_csv):
        assert path.is_file()
        assert path.read_text(encoding="utf-8").splitlines()[0] == header
        assert len(path.read_text(encoding="utf-8").splitlines()) == 11
    with gt_csv.open(encoding="utf-8", newline="") as handle:
        gt_rows = list(csv.DictReader(handle))
    with aligned_csv.open(encoding="utf-8", newline="") as handle:
        aligned_rows = list(csv.DictReader(handle))
    assert [int(r["frame"]) for r in gt_rows] == list(range(10))
    assert [int(r["frame"]) for r in aligned_rows] == list(range(10))
    assert float(gt_rows[1]["t"]) == pytest.approx(0.1)
    assert float(aligned_rows[1]["t"]) == pytest.approx(0.1)
    assert float(gt_rows[1]["x"]) == pytest.approx(0.35, abs=1e-4)
    assert float(aligned_rows[1]["x"]) == pytest.approx(
        float(gt_rows[1]["x"]), abs=1e-3
    )
    assert float(aligned_rows[1]["y"]) == pytest.approx(
        float(gt_rows[1]["y"]), abs=1e-3
    )
    assert float(aligned_rows[1]["speed_mps"]) == pytest.approx(
        float(gt_rows[1]["speed_mps"]), abs=1e-3
    )
    with raw_csv.open(encoding="utf-8", newline="") as handle:
        raw_dict_rows = list(csv.DictReader(handle))
    assert [int(r["frame"]) for r in raw_dict_rows] == list(range(10))
    assert float(raw_dict_rows[1]["t"]) == pytest.approx(0.1)
    assert float(raw_dict_rows[1]["x"]) == pytest.approx(3.14129, abs=1e-4)


def test_teacher_vs_raw_gt_metadata_time_step_and_gt_csv(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path)
    mod = fx["mod"]
    seq_dir = fx["seq_dir"]
    # Write time_step into metadata.zip (as the real dataset does).
    with zipfile.ZipFile(seq_dir / "metadata.zip", "w") as zf:
        zf.writestr("P1000_metadata.json", json.dumps({"time_step": 0.2}))
    export_dir = tmp_path / "standard_csv_meta"
    out = tmp_path / "report_meta_step.json"
    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", fx["base"],
            "--out", str(out),
            "--export-dir", str(export_dir),
        ]
    )
    assert code == 0
    row = json.loads(out.read_text(encoding="utf-8"))[0]
    assert row["status"] == "PASS"
    assert row["gt_time_step_s"] == pytest.approx(0.2)
    assert row["gt_time_step_source"] == "metadata"
    assert row["gt_duration_s"] == pytest.approx(1.8)
    assert row["gt_mean_dt_s"] == pytest.approx(0.2)
    assert row["time_max_diff_s"] == pytest.approx(0.0, abs=1e-9)
    assert row["speed_rmse_mps"] < 1e-3

    gt_csv = export_dir / f"{fx['base']}_gt.csv"
    with gt_csv.open(encoding="utf-8", newline="") as handle:
        gt_rows = list(csv.DictReader(handle))
    assert [float(r["t"]) for r in gt_rows] == pytest.approx([0.2 * i for i in range(10)])
    r0, r1 = gt_rows[0], gt_rows[1]
    step = float(
        np.linalg.norm([float(r1[k]) - float(r0[k]) for k in ("x", "y", "z")])
    )
    assert float(r1["speed_mps"]) == pytest.approx(step / 0.2, rel=1e-4)

    # Re-use the exported standard GT CSV as the GT source (--gt-csv).
    out_csv_gt = tmp_path / "report_csv_gt.json"
    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", fx["base"],
            "--gt-csv", str(gt_csv),
            "--out", str(out_csv_gt),
        ]
    )
    assert code == 0
    row_csv = json.loads(out_csv_gt.read_text(encoding="utf-8"))[0]
    assert row_csv["status"] == "PASS"
    assert row_csv["mapping"]["method"] == "index_1to1_gt_csv"
    assert row_csv["scale"] == pytest.approx(1.0 / 0.6, rel=1e-3)
    assert row_csv["speed_rmse_mps"] < 1e-3
    assert max(row_csv["quat_rmse"].values()) < 1e-3


def test_teacher_vs_raw_gt_uses_zip_images_and_stride_mapping(tmp_path: Path) -> None:
    mod = _load()
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    teacher_root = tmp_path / "teacher"
    seq_dir = project / "datasets" / "train" / "tartanground" / "SceneZ" / "Data_omni" / "P0000"
    _write_raw_tg(seq_dir, 12, zip_images=True)
    gt = mod._TartanGroundGT(seq_dir).poses
    base = "tg_scenez_omni_p0000"
    # teacher saw every 2nd raw frame (stride=2)
    frames = _write_frames(project / "data" / "frames" / base, [
        f"raw-image-{i:04d}".encode() for i in range(0, 12, 2)
    ])
    teacher_poses = _transform_gt(gt[::2], scale=1.8, yaw=-0.4)
    _write_teacher_output(teacher_root / "outputs" / base, teacher_poses, frames)
    out = tmp_path / "report_zip.json"
    code = mod.main(
        [
            "--data-root", str(project),
            "--teacher-root", str(teacher_root),
            "--seq", base,
            "--out", str(out),
        ]
    )
    assert code == 0
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert rows[0]["status"] == "PASS"
    assert rows[0]["gt_first_index"] == 0 and rows[0]["gt_last_index"] == 10
    assert rows[0]["gt_covered_frames"] == 6


def test_teacher_vs_raw_gt_slices_map_to_gt_subsets(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path, n=12)
    mod = fx["mod"]
    base = fx["base"]
    gt = fx["gt"]
    blobs = fx["blobs"]
    outputs = fx["teacher_root"] / "outputs"
    # Replace full output with two overlapping independent teacher slices p1/p2.
    full = outputs / base
    for p in full.glob("*"):
        p.unlink()
    full.rmdir()
    spans = [(0, 8), (6, 12)]
    for k, (lo, hi) in enumerate(spans, start=1):
        frames = _write_frames(
            fx["project"] / "data" / "frames" / f"{base}_p{k}", blobs[lo:hi]
        )
        teacher_poses = _transform_gt(
            gt[lo:hi], scale=0.7 + 0.2 * k, yaw=0.5 * k
        )
        _write_teacher_output(outputs / f"{base}_p{k}", teacher_poses, frames)

    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", base,
            "--out", str(fx["out"]),
        ]
    )
    assert code == 0
    rows = json.loads(fx["out"].read_text(encoding="utf-8"))
    row = rows[0]
    assert row["status"] == "PASS"
    assert row["mode"] == "slices"
    assert row["slice_count"] == 2
    assert row["covered_raw_frames"] == 12
    assert row["coverage"] == pytest.approx(1.0)
    parts = row["parts"]
    assert [p["seq_id"] for p in parts] == [f"{base}_p1", f"{base}_p2"]
    assert parts[0]["gt_first_index"] == 0 and parts[0]["gt_last_index"] == 7
    assert parts[1]["gt_first_index"] == 6 and parts[1]["gt_last_index"] == 11
    assert all(p["status"] == "PASS" for p in parts)


def test_teacher_vs_raw_gt_detects_corrupted_slice(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path, n=12)
    mod = fx["mod"]
    base = fx["base"]
    gt = fx["gt"]
    blobs = fx["blobs"]
    outputs = fx["teacher_root"] / "outputs"
    full = outputs / base
    for p in full.glob("*"):
        p.unlink()
    full.rmdir()
    spans = [(0, 6), (6, 12)]
    for k, (lo, hi) in enumerate(spans, start=1):
        frames = _write_frames(
            fx["project"] / "data" / "frames" / f"{base}_p{k}", blobs[lo:hi]
        )
        teacher_poses = _transform_gt(gt[lo:hi], scale=1.0, yaw=0.0)
        if k == 2:
            teacher_poses[2, 0, 3] += 5.0  # corrupt one frame
        _write_teacher_output(outputs / f"{base}_p{k}", teacher_poses, frames)

    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", base,
            "--out", str(fx["out"]),
        ]
    )
    assert code == 1
    rows = json.loads(fx["out"].read_text(encoding="utf-8"))
    assert rows[0]["status"] == "FAIL"
    assert any(p["status"] == "FAIL" for p in rows[0]["parts"])


def test_teacher_vs_raw_gt_skips_when_no_dataset_gt(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path)
    mod = fx["mod"]
    # A self-video-style teacher output with no matching raw dataset sequence.
    frames = _write_frames(fx["project"] / "data" / "frames" / "seq_unknown", [b"x"] * 10)
    teacher_poses = np.tile(np.eye(4), (10, 1, 1))
    _write_teacher_output(fx["teacher_root"] / "outputs" / "seq_unknown", teacher_poses, frames)
    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", "seq_unknown",
            "--out", str(fx["out"]),
        ]
    )
    assert code == 0
    rows = json.loads(fx["out"].read_text(encoding="utf-8"))
    assert rows[0]["status"] == "SKIP"


def test_teacher_vs_raw_gt_metadata_zip_and_teacher_suffix(tmp_path: Path) -> None:
    mod = _load()
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    teacher_root = tmp_path / "teacher"
    seq_dir = project / "datasets" / "train" / "tartanground" / "SceneM" / "Data_omni" / "P0002"
    seq_dir.mkdir(parents=True)
    rows = _raw_rows(9)
    with zipfile.ZipFile(seq_dir / "metadata.zip", "w") as zf:
        zf.writestr("pose_lcam_front.txt", "\n".join(" ".join(f"{v:.9f}" for v in row) for row in rows) + "\n")
    blobs = [f"zip-pose-img-{i:04d}".encode() for i in range(9)]
    img_dir = seq_dir / "image_lcam_front"
    img_dir.mkdir()
    for i, blob in enumerate(blobs):
        (img_dir / f"{i:06d}_lcam_front.png").write_bytes(blob)
    gt = mod._TartanGroundGT(seq_dir).poses
    base = "tg_scenem_omni_p0002_teacher"
    frames = _write_frames(project / "data" / "frames" / base, blobs)
    teacher_poses = _transform_gt(gt, scale=0.5, yaw=-0.9)
    _write_teacher_output(teacher_root / "outputs" / base, teacher_poses, frames)
    out = tmp_path / "report_meta.json"
    code = mod.main(
        [
            "--data-root", str(project),
            "--teacher-root", str(teacher_root),
            "--seq", base,
            "--out", str(out),
        ]
    )
    assert code == 0
    row = json.loads(out.read_text(encoding="utf-8"))[0]
    assert row["status"] == "PASS"
    assert row["scale"] == pytest.approx(2.0, rel=1e-3)


def test_teacher_vs_raw_gt_explicit_gt_dir(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path)
    mod = fx["mod"]
    # rename teacher output to an unrelated base; --gt-dir provides raw inference GT
    base = "my_custom_teacher_run"
    frames = _write_frames(
        fx["project"] / "data" / "frames" / base,
        [f"raw-image-{i:04d}".encode() for i in range(10)],
    )
    teacher_poses = _transform_gt(fx["gt"], scale=2.0, yaw=1.1)
    _write_teacher_output(fx["teacher_root"] / "outputs" / base, teacher_poses, frames)
    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", base,
            "--gt-dir", str(fx["seq_dir"]),
        ]
    )
    assert code == 0


def test_teacher_vs_raw_gt_report_dir_and_new_diagnostics(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path, n=12)
    mod = fx["mod"]
    report_dir = tmp_path / "bundle"
    code = mod.main(
        [
            "--data-root", str(fx["project"]),
            "--teacher-root", str(fx["teacher_root"]),
            "--seq", fx["base"],
            "--report-dir", str(report_dir),
        ]
    )
    assert code == 0
    assert (report_dir / "index.html").is_file()
    assert (report_dir / "SUMMARY.md").is_file()
    assert (report_dir / "data" / "per_frame_compact.csv").is_file()
    assert (report_dir / "data" / "per_frame_full.csv").is_file()
    assert (report_dir / "data" / "report.json").is_file()
    assert (report_dir / "data" / "std" / f"{fx['base']}_gt.csv").is_file()
    assert (report_dir / "data" / "std" / f"{fx['base']}_teacher_raw.csv").is_file()
    assert (report_dir / "data" / "std" / f"{fx['base']}_teacher_aligned.csv").is_file()
    charts = sorted((report_dir / "charts").glob("*.png"))
    assert len(charts) == 3

    row = json.loads((report_dir / "data" / "report.json").read_text(encoding="utf-8"))[0]
    assert row["time_axis_mode"] == "shared_from_gt_mapping"
    assert "rot_sim3_vs_ori_deg" in row
    assert "rot_sim3_mean_deg" in row
    assert "rot_sim3_max_deg" in row
    assert "axis_p95_abs_m" in row
    assert "rot_over_threshold_count" in row
    assert "stationary_frame_count" in row
    assert all("tags" in pt for pt in row["sample_points"])

    html_text = (report_dir / "index.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert fx["base"] in html_text

    # Ensure duplicate _teacher_teacher_ filenames are avoided.
    assert mod.export_stem("tg_foo_p1001_teacher") == "tg_foo_p1001"
    assert mod.export_stem("tg_foo_p1001_teacher", {"tg_foo_p1001", "tg_foo_p1001_teacher"}) == "tg_foo_p1001_teacher"


def test_report_chart_font_fallback_avoids_tofu_boxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    scripts_dir = str(SCRIPT.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import report_teacher_vs_gt as rpt

    # Simulate a headless Linux server with NO CJK glyphs in any font.
    monkeypatch.setattr(rpt, "_has_cjk_glyphs", lambda _fp: False)
    font, lang = rpt._resolve_chart_font("auto")
    assert font is None and lang == "en"
    font_zh, lang_zh = rpt._resolve_chart_font("zh")
    assert font_zh is None and lang_zh == "en"

    # End-to-end English fallback render + single-frame guard.
    fx = _setup_project(tmp_path, n=6)
    mod = fx["mod"]
    rep_dir = tmp_path / "en_bundle"
    assert mod.main([
        "--data-root", str(fx["project"]),
        "--teacher-root", str(fx["teacher_root"]),
        "--seq", fx["base"],
        "--report-dir", str(rep_dir),
    ]) == 0
    assert len(list((rep_dir / "charts").glob("*.png"))) == 3
    assert "data:image/png;base64," in (rep_dir / "index.html").read_text(encoding="utf-8")


def test_slices_report_ignores_empty_part_dir(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path, n=12)
    mod = fx["mod"]
    base = fx["base"]
    outputs = fx["teacher_root"] / "outputs"
    for p in (outputs / base).glob("*"):
        p.unlink()
    (outputs / base).rmdir()
    for k, (lo, hi) in enumerate([(0, 8), (6, 12)], start=1):
        frames = _write_frames(fx["project"] / "data" / "frames" / f"{base}_p{k}", fx["blobs"][lo:hi])
        _write_teacher_output(outputs / f"{base}_p{k}", _transform_gt(fx["gt"][lo:hi], scale=0.9, yaw=0.2), frames)
    # Aborted / empty leftover slice dir with no .npz must not break the valid group.
    (outputs / f"{base}_p3").mkdir()

    rep_dir = tmp_path / "slice_bundle"
    code = mod.main([
        "--data-root", str(fx["project"]),
        "--teacher-root", str(fx["teacher_root"]),
        "--seq", base,
        "--report-dir", str(rep_dir),
    ])
    assert code == 0
    row = json.loads((rep_dir / "data" / "report.json").read_text(encoding="utf-8"))[0]
    assert row["status"] == "PASS" and row["slice_count"] == 2
    assert (rep_dir / "index.html").is_file()
    assert len(list((rep_dir / "charts").glob("*.png"))) == 6


def test_slices_report_preserves_group_level_failure_reason(tmp_path: Path) -> None:
    fx = _setup_project(tmp_path, n=16)
    mod = fx["mod"]
    base = fx["base"]
    outputs = fx["teacher_root"] / "outputs"
    for p in (outputs / base).glob("*"):
        p.unlink()
    (outputs / base).rmdir()
    # Map p1 after p2 to trigger group-level order failure while both parts individually pass.
    for k, (lo, hi) in [(1, (8, 16)), (2, (0, 8))]:
        frames = _write_frames(fx["project"] / "data" / "frames" / f"{base}_p{k}", fx["blobs"][lo:hi])
        _write_teacher_output(outputs / f"{base}_p{k}", _transform_gt(fx["gt"][lo:hi], scale=1.0, yaw=0.0), frames)

    rep_dir = tmp_path / "order_bundle"
    code = mod.main([
        "--data-root", str(fx["project"]),
        "--teacher-root", str(fx["teacher_root"]),
        "--seq", base,
        "--report-dir", str(rep_dir),
    ])
    assert code == 1
    html_text = (rep_dir / "index.html").read_text(encoding="utf-8")
    md_text = (rep_dir / "SUMMARY.md").read_text(encoding="utf-8")
    assert "banner-fail" in html_text
    assert "maps before previous slice" in html_text
    assert "maps before previous slice" in md_text


def test_full_and_slices_coexist_auto_selects_newer_and_honors_prefer(tmp_path: Path) -> None:
    import os

    fx = _setup_project(tmp_path, n=16)
    mod = fx["mod"]
    base = fx["base"]
    outputs = fx["teacher_root"] / "outputs"
    # Keep full output with older mtime, add newer sliced outputs p1/p2.
    old_t = 1700000000.0
    new_t = 1700000500.0
    for npz in (outputs / base).glob("*.npz"):
        os.utime(npz, (old_t, old_t))
    for k, (lo, hi) in [(1, (0, 10)), (2, (8, 16))]:
        frames = _write_frames(fx["project"] / "data" / "frames" / f"{base}_p{k}", fx["blobs"][lo:hi])
        _write_teacher_output(outputs / f"{base}_p{k}", _transform_gt(fx["gt"][lo:hi], scale=0.8, yaw=0.2), frames)
        for npz in (outputs / f"{base}_p{k}").glob("*.npz"):
            os.utime(npz, (new_t, new_t))

    # auto selects newer slices, emits non-fatal warning, and passes report generation
    rep_auto = tmp_path / "coexist_auto"
    assert mod.main([
        "--data-root", str(fx["project"]),
        "--teacher-root", str(fx["teacher_root"]),
        "--seq", base,
        "--report-dir", str(rep_auto),
    ]) == 0
    row_auto = json.loads((rep_auto / "data" / "report.json").read_text(encoding="utf-8"))[0]
    assert row_auto["status"] == "PASS" and row_auto["mode"] == "slices" and row_auto["slice_count"] == 2
    assert "warning" in row_auto
    assert "banner-pass" in (rep_auto / "index.html").read_text(encoding="utf-8")
    assert "已自动选用较新的切片输出" in (rep_auto / "index.html").read_text(encoding="utf-8")
    assert "已自动选用较新的切片输出" in (rep_auto / "SUMMARY.md").read_text(encoding="utf-8")

    # --prefer full explicitly checks the full output
    rep_full = tmp_path / "coexist_full"
    assert mod.main([
        "--data-root", str(fx["project"]),
        "--teacher-root", str(fx["teacher_root"]),
        "--seq", base,
        "--prefer", "full",
        "--report-dir", str(rep_full),
    ]) == 0
    row_full = json.loads((rep_full / "data" / "report.json").read_text(encoding="utf-8"))[0]
    assert row_full["status"] == "PASS" and row_full["mode"] == "single"
    assert "--prefer full" in row_full["warning"]




