"""Tests for scripts/dataset/validate/verify_annotation_consistency.py (synthetic pipeline fixture)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "validate" / "verify_annotation_consistency.py"


def _load():
    spec = importlib.util.spec_from_file_location("verify_annotation_consistency", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_fixture(tmp_path: Path, *, scale: float = 1.5, n: int = 8) -> dict:
    mod = _load()
    seq = "seq_test"
    project = tmp_path / "project"
    frames_dir = project / "data" / "frames" / seq
    processed_dir = project / "data" / "processed"
    student_dir = project / "outputs" / "odom" / seq
    teacher_root = tmp_path / "teacher"
    teacher_dir = teacher_root / "outputs" / seq
    for d in (frames_dir, processed_dir, student_dir, teacher_dir):
        d.mkdir(parents=True, exist_ok=True)

    # frames: 8 JPEG images (decoded pixels reused when building the shard)
    src_h, src_w = 48, 64
    canvas_h, canvas_w = 32, 48
    frames = []
    for i in range(n):
        img = np.zeros((src_h, src_w, 3), dtype=np.uint8)
        img[:, :, 0] = 30 + 15 * i
        img[:, :, 1] = np.arange(src_w, dtype=np.uint8)[None, :]
        img[:, :, 2] = np.arange(src_h, dtype=np.uint8)[:, None]
        path = frames_dir / f"{i + 1:06d}.jpg"
        assert cv2.imwrite(str(path), img)
        frames.append(path)

    # teacher poses (c2w, arbitrary scale) and shard poses (c2w, metric scale)
    teacher_poses = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    for i in range(n):
        teacher_poses[i, :3, :3] = _rot_z(0.08 * i)
        teacher_poses[i, :3, 3] = [0.1 * i, 0.02 * i * i, 0.03 * i]
    # make motion identifiable (non-zero baseline) while remaining simple
    teacher_poses[:, :3, 3] += np.array([0.5, 0.0, 0.2])[None]
    teacher_poses[0] = np.eye(4)
    shard_poses = teacher_poses.copy()
    shard_poses[:, :3, 3] *= scale

    fx, fy, cx, cy = 40.0, 40.0, canvas_w / 2.0, canvas_h / 2.0
    teacher_intr = np.tile(
        np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32),
        (n, 1, 1),
    )
    shard_intr = np.tile(np.array([fx, fy, cx, cy], dtype=np.float32), (n, 1))

    depth = np.empty((n, canvas_h, canvas_w, 1), dtype=np.float32)
    conf = np.empty((n, canvas_h, canvas_w), dtype=np.float32)
    for i in range(n):
        depth[i, :, :, 0] = 2.0 + 0.1 * i + np.linspace(0.0, 1.0, canvas_h * canvas_w).reshape(
            canvas_h, canvas_w
        ).astype(np.float32)
        conf[i] = 2.5

    # teacher output: one 8-frame prefix chunk (matches LingBot-Map 2.0 CLI naming)
    chunk_name = f"000000_{n:06d}.npz"
    np.savez_compressed(
        teacher_dir / chunk_name,
        poses_c2w=teacher_poses.astype(np.float32),
        intrinsics=teacher_intr,
        pose_enc=np.zeros((n, 9), dtype=np.float32),
        depth=depth,
        depth_conf=conf,
        frame_indices=np.arange(n),
        raw_indices=np.arange(n),
    )
    teacher_meta = {
        "keyframe_policy": "Uniform320",
        "keyframe_interval": 1,
        "input_count": n,
        "checkpoint_sha256": "deadbeef",
        "temporal_capacity": 1024,
        "persistent_count": n,
    }
    manifest = {
        "status": "complete",
        "input_count": n,
        "image_paths": [str(p) for p in frames],
        "persistent_raw_ids": list(range(n)),
        "keyframe_policy": "Uniform320",
        "keyframe_interval": 1,
        "input_wh": [canvas_w, canvas_h],
        "pose_convention": "C2W",
        "scene_scale": "arbitrary",
        "completed_outputs": [chunk_name],
        "checkpoint_sha256": "deadbeef",
        "temporal_capacity": 1024,
    }
    (teacher_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # shard
    shard_images = []
    for path in frames:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert bgr is not None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        shard_images.append(mod._cover_resize_crop(rgb, (canvas_h, canvas_w)))
    shard_images_arr = np.stack(shard_images).astype(np.uint8)
    depth_small = np.stack(
        [
            cv2.resize((depth[i, :, :, 0] * scale).astype(np.float32), (canvas_w // 4, canvas_h // 4),
                       interpolation=cv2.INTER_NEAREST)
            for i in range(n)
        ]
    ).astype(np.float16)
    conf_small = np.stack(
        [
            cv2.resize(conf[i], (canvas_w // 4, canvas_h // 4), interpolation=cv2.INTER_NEAREST)
            for i in range(n)
        ]
    ).astype(np.float16)
    shard_path = processed_dir / f"{seq}.npz"
    np.savez_compressed(
        shard_path,
        images=shard_images_arr,
        intrinsics=shard_intr,
        pose_c2w_metric=shard_poses.astype(np.float32),
        depth_metric=depth_small,
        depth_conf=conf_small,
        scale_valid=np.array(True),
        teacher_meta_json=np.array(json.dumps(teacher_meta, sort_keys=True)),
    )

    # student trajectory (prediction, not equal to GT)
    student_poses = shard_poses.copy()
    student_poses[:, :3, 3] *= 1.02
    student_poses[2, :3, 3] += np.array([0.02, 0.0, 0.0])
    student_poses = student_poses.astype(np.float32)
    timestamps = np.arange(n, dtype=np.float64) / 10.0
    metric = mod._evaluate_se3(
        student_poses.astype(np.float64), shard_poses.astype(np.float64)
    )
    reasons = []
    if metric["scale_error_pct"] > 5.0:
        reasons.append("scale_error")
    if metric["ate_se3_m"] > 0.05 * max(metric["gt_length_m"], 1e-9):
        reasons.append("ate_over_gt")
    if metric["rpe_rot_deg"] > 0.5:
        reasons.append("rpe_rot")
    meta = {
        "input_mode": "shard",
        "source": str(shard_path),
        "gt_source": "shard",
        "gt_teacher": teacher_meta,
        "gt_scale_valid": True,
        "se3_metric": metric,
        "verdict": {"status": "PASS" if not reasons else "FAIL", "reasons": reasons},
    }
    from lingbot_mono_vo.runtime.trajectory import save_trajectory

    save_trajectory(student_poses, student_dir, timestamps, meta=meta)

    return {
        "mod": mod,
        "project": project,
        "teacher_root": teacher_root,
        "processed": processed_dir,
        "seq": seq,
        "frames": frames,
        "teacher_dir": teacher_dir,
        "shard_path": shard_path,
        "student_dir": student_dir,
        "out": tmp_path / "report.json",
    }


def test_validator_passes_synthetic_pipeline(tmp_path: Path) -> None:
    fx = _make_fixture(tmp_path)
    mod = fx["mod"]
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "8",
            "--check-images",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 0
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    assert report["schema_version"] == "1.0"
    seq_rep = report["sequences"][0]
    assert seq_rep["status"] == "PASS"
    checks = {c["id"]: c for c in seq_rep["checks"]}
    assert checks["num.pose_rotation_teacher_vs_shard"]["status"] == "PASS"
    assert checks["num.pose_translation_teacher_vs_shard"]["status"] == "PASS"
    assert checks["conv.teacher_shard_pose_mapping"]["status"] == "PASS"
    assert checks["conv.teacher_shard_pose_mapping"]["metrics"]["detected_mapping"] == "identity"
    assert checks["num.depth_teacher_vs_shard"]["status"] == "PASS"
    assert checks["seq.frame_pixels_vs_shard"]["status"] == "PASS"
    assert checks["format.shard_schema"]["status"] == "PASS"
    assert checks["conv.quaternion_order_tum"]["status"] == "PASS"
    assert checks["conv.quaternion_order_csv"]["status"] == "PASS"
    assert checks["num.student_summary_metrics"]["status"] == "PASS"
    # conventions probed, not assumed
    assert seq_rep["conventions"]["detected_teacher_to_shard_mapping"] == "identity"
    assert seq_rep["conventions"]["pose_comparison_expected_mapping"]["scale_est"] == pytest.approx(
        1.5, rel=1e-5
    )


def test_validator_detects_shard_pose_mismatch_and_locates_frame(tmp_path: Path) -> None:
    fx = _make_fixture(tmp_path)
    mod = fx["mod"]
    with np.load(fx["shard_path"], allow_pickle=False) as data:
        payload = {k: np.array(data[k]) for k in data.files}
    payload["pose_c2w_metric"][3, 0, 3] += 0.5
    np.savez_compressed(fx["shard_path"], **payload)

    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "8",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 1
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    assert report["overall_status"] == "FAIL"
    seq_rep = report["sequences"][0]
    checks = {c["id"]: c for c in seq_rep["checks"]}
    assert checks["num.pose_translation_teacher_vs_shard"]["status"] == "FAIL"
    assert checks["num.pose_matrix_teacher_vs_shard"]["status"] == "FAIL"
    issues = seq_rep["issues"]
    assert any(
        i["frame_id"] == 3 and i["field"].startswith("pose_c2w_metric.translation")
        for i in issues
    )
    # issue JSONL written
    issues_file = Path(report["issues_file"])
    assert issues_file.is_file()
    lines = [json.loads(line) for line in issues_file.read_text(encoding="utf-8").splitlines()]
    assert any(line["frame_id"] == 3 for line in lines)


def test_validator_detects_tum_quaternion_order_mismatch(tmp_path: Path) -> None:
    fx = _make_fixture(tmp_path)
    mod = fx["mod"]
    tum_path = fx["student_dir"] / "trajectory.tum"
    rows = []
    for line in tum_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        # deliberately write wxyz order instead of TUM standard xyzw
        rows.append(" ".join([parts[0], parts[1], parts[2], parts[3], parts[7], parts[4], parts[5], parts[6]]))
    tum_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "8",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 1
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    seq_rep = report["sequences"][0]
    checks = {c["id"]: c for c in seq_rep["checks"]}
    assert checks["conv.quaternion_order_tum"]["status"] == "FAIL"
    assert checks["conv.quaternion_order_tum"]["metrics"]["detected_order"] == "wxyz"
    assert any(
        i["field"] == "trajectory.tum.quaternion_order"
        and i["seq_id"] == fx["seq"]
        for i in seq_rep["issues"]
    )


def test_validator_probes_w2c_inverse_convention(tmp_path: Path) -> None:
    fx = _make_fixture(tmp_path)
    mod = fx["mod"]
    chunk = fx["teacher_dir"] / "000000_000008.npz"
    with np.load(chunk, allow_pickle=False) as data:
        payload = {k: np.array(data[k]) for k in data.files}
    # Manifests may contain W2C poses while the shard stores C2W (convert inverts).
    payload["poses_c2w"] = np.linalg.inv(payload["poses_c2w"].astype(np.float64)).astype(
        np.float32
    )
    np.savez_compressed(chunk, **payload)
    manifest_path = fx["teacher_dir"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["pose_convention"] = "W2C"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    base_args = [
        "--data-root",
        str(fx["project"]),
        "--teacher-root",
        str(fx["teacher_root"]),
        "--shard-root",
        str(fx["processed"]),
        "--seq",
        fx["seq"],
        "--sample",
        "8",
    ]
    code = mod.main(base_args + ["--out", str(fx["out"])])
    assert code == 0, "W2C teacher + C2W shard should pass via inverse probe"
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    checks = {c["id"]: c for c in report["sequences"][0]["checks"]}
    assert checks["conv.teacher_shard_pose_mapping"]["metrics"]["detected_mapping"] == "inverse"
    assert checks["conv.teacher_shard_pose_mapping"]["status"] == "PASS"
    assert checks["num.pose_rotation_teacher_vs_shard"]["status"] == "PASS"
    assert checks["num.pose_translation_teacher_vs_shard"]["status"] == "PASS"

    # Declaring C2W while data is W2C must fail the convention probe.
    manifest["pose_convention"] = "C2W"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    out_bad = tmp_path / "report_bad.json"
    code = mod.main(base_args + ["--out", str(out_bad)])
    assert code == 1
    bad_checks = {
        c["id"]: c
        for c in json.loads(out_bad.read_text(encoding="utf-8"))["sequences"][0]["checks"]
    }
    assert bad_checks["conv.teacher_shard_pose_mapping"]["status"] == "FAIL"
    assert bad_checks["conv.teacher_shard_pose_mapping"]["metrics"]["detected_mapping"] == "inverse"


def _make_gt_part_shard(path: Path, poses: np.ndarray) -> None:
    n = len(poses)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        images=np.zeros((n, 8, 8, 3), dtype=np.uint8),
        intrinsics=np.tile(np.array([4.0, 4.0, 4.0, 4.0], dtype=np.float32), (n, 1)),
        pose_c2w_metric=poses.astype(np.float32),
        depth_metric=np.ones((n, 2, 2), dtype=np.float16),
        depth_conf=np.full((n, 2, 2), 3.0, dtype=np.float16),
        scale_valid=np.array(True),
    )


def _continuous_poses(n: int) -> np.ndarray:
    poses = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    for i in range(n):
        poses[i, :3, :3] = _rot_z(0.08 * i)
        poses[i, :3, 3] = [0.2 * i, 0.05 * i, 0.02 * i]
    return poses


def _make_split_trajectory_fixture(tmp_path: Path, *, with_reference: bool = True) -> dict:
    mod = _load()
    project = tmp_path / "project"
    shard_root = project / "data" / "processed"
    processed = shard_root
    processed.mkdir(parents=True, exist_ok=True)
    seq = "tg_split"
    poses = _continuous_poses(10)
    p1, p2 = poses[:6], poses[6:]
    _make_gt_part_shard(processed / f"{seq}_p1.npz", p1)
    _make_gt_part_shard(processed / f"{seq}_p2.npz", p2)
    if with_reference:
        _make_gt_part_shard(project / "data" / "processed_unsplit" / f"{seq}.npz", poses)
    return {
        "mod": mod,
        "project": project,
        "processed": processed,
        "seq": seq,
        "poses": poses,
        "out": tmp_path / "report.json",
    }


def test_validator_split_trajectory_exact_reference(tmp_path: Path) -> None:
    fx = _make_split_trajectory_fixture(tmp_path, with_reference=True)
    mod = fx["mod"]
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "0",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 0
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    assert report["overall_status"] != "FAIL"
    assert len(report["slice_groups"]) == 1
    group = report["slice_groups"][0]
    assert group["mode"] == "split_trajectory"
    assert group["status"] == "PASS"
    assert group["reference"]["type"] == "unsplit_shard"
    checks = {c["id"]: c for c in group["checks"]}
    assert checks["slice.parts_numbering"]["status"] == "PASS"
    assert checks["slice.part_tg_split_p1.poses_vs_reference"]["status"] == "PASS"
    assert checks["slice.part_tg_split_p2.poses_vs_reference"]["status"] == "PASS"
    assert checks["slice.coverage"]["status"] == "PASS"
    assert checks["slice.order"]["status"] == "PASS"
    assert checks["slice.boundary_continuity"]["status"] == "PASS"
    # offsets in the reference are cumulative part lengths
    m2 = checks["slice.part_tg_split_p2.poses_vs_reference"]["metrics"]
    assert m2["expected_offset"] == 6
    assert m2["offset"] == 6


def test_validator_split_trajectory_detects_pose_mismatch_and_locates_part_frame(tmp_path: Path) -> None:
    fx = _make_split_trajectory_fixture(tmp_path, with_reference=True)
    mod = fx["mod"]
    with np.load(fx["processed"] / "tg_split_p2.npz", allow_pickle=False) as data:
        payload = {k: np.array(data[k]) for k in data.files}
    payload["pose_c2w_metric"][1, 0, 3] += 0.25
    np.savez_compressed(fx["processed"] / "tg_split_p2.npz", **payload)
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "0",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 1
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    group = report["slice_groups"][0]
    assert group["status"] == "FAIL"
    checks = {c["id"]: c for c in group["checks"]}
    assert checks["slice.part_tg_split_p2.poses_vs_reference"]["status"] == "FAIL"
    assert any(
        i["seq_id"] == "tg_split_p2"
        and i["frame_id"] == 1
        and i.get("global_frame_id") == 7
        and i["field"].startswith("pose_c2w_metric.translation")
        for i in group["issues"]
    )


def test_validator_split_trajectory_without_reference_detects_reanchor(tmp_path: Path) -> None:
    fx = _make_split_trajectory_fixture(tmp_path, with_reference=False)
    mod = fx["mod"]
    # Re-anchor part 2 to its own first frame (what a wrong split would do).
    poses = fx["poses"]
    p2 = poses[6:].copy()
    p2 = np.einsum("ij,njk->nik", np.linalg.inv(p2[0]), p2)
    _make_gt_part_shard(fx["processed"] / "tg_split_p2.npz", p2)
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "0",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 1
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    group = report["slice_groups"][0]
    checks = {c["id"]: c for c in group["checks"]}
    assert checks["slice.exact_reference"]["status"] == "SKIP"
    assert checks["slice.boundary_continuity"]["status"] == "FAIL"
    assert any(
        b.get("world_frame_reset_detected") for b in checks["slice.boundary_continuity"]["metrics"]["boundaries"]
    )
    assert group["status"] == "FAIL"


def _write_segment_part(
    mod,
    project: Path,
    teacher_root: Path,
    seq_name: str,
    frame_files: list[Path],
    poses: np.ndarray,
) -> None:
    import cv2

    processed = project / "data" / "processed"
    teacher_dir = teacher_root / "outputs" / seq_name
    teacher_dir.mkdir(parents=True, exist_ok=True)
    n = len(poses)
    h = w = 16
    fx, fy, cx, cy = 10.0, 10.0, 8.0, 8.0
    depth = np.full((n, h, w, 1), 2.0, dtype=np.float32)
    conf = np.full((n, h, w), 2.5, dtype=np.float32)
    intr = np.tile(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32), (n, 1, 1))
    chunk_name = f"000000_{n:06d}.npz"
    np.savez_compressed(
        teacher_dir / chunk_name,
        poses_c2w=poses.astype(np.float32),
        intrinsics=intr,
        pose_enc=np.zeros((n, 9), dtype=np.float32),
        depth=depth,
        depth_conf=conf,
        frame_indices=np.arange(n),
        raw_indices=np.arange(n),
    )
    teacher_meta = {
        "keyframe_policy": "Uniform320",
        "keyframe_interval": 1,
        "input_count": n,
        "checkpoint_sha256": "deadbeef",
        "temporal_capacity": 1024,
        "persistent_count": n,
    }
    manifest = {
        "status": "complete",
        "input_count": n,
        "image_paths": [str(p) for p in frame_files],
        "persistent_raw_ids": list(range(n)),
        "keyframe_policy": "Uniform320",
        "keyframe_interval": 1,
        "input_wh": [w, h],
        "pose_convention": "C2W",
        "scene_scale": "arbitrary",
        "completed_outputs": [chunk_name],
        "checkpoint_sha256": "deadbeef",
        "temporal_capacity": 1024,
    }
    (teacher_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shard_imgs = []
    for p in frame_files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert bgr is not None
        shard_imgs.append(mod._cover_resize_crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (h, w)))
    depth_small = np.stack(
        [cv2.resize(depth[i, :, :, 0], (w // 4, h // 4), interpolation=cv2.INTER_NEAREST) for i in range(n)]
    ).astype(np.float16)
    conf_small = np.stack(
        [cv2.resize(conf[i], (w // 4, h // 4), interpolation=cv2.INTER_NEAREST) for i in range(n)]
    ).astype(np.float16)
    np.savez_compressed(
        processed / f"{seq_name}.npz",
        images=np.stack(shard_imgs).astype(np.uint8),
        intrinsics=np.tile(np.array([fx, fy, cx, cy], dtype=np.float32), (n, 1)),
        pose_c2w_metric=poses.astype(np.float32),
        depth_metric=depth_small,
        depth_conf=conf_small,
        scale_valid=np.array(True),
        teacher_meta_json=np.array(json.dumps(teacher_meta, sort_keys=True)),
    )


def _make_segment_fixture(tmp_path: Path) -> dict:
    mod = _load()
    import shutil

    project = tmp_path / "project"
    frames_root = project / "data" / "frames"
    processed = project / "data" / "processed"
    teacher_root = tmp_path / "teacher"
    student_root = project / "outputs" / "odom"
    for d in (frames_root, processed, teacher_root, student_root):
        d.mkdir(parents=True, exist_ok=True)
    seq = "seq_seg"
    full_dir = frames_root / f"_{seq}_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    full_files: list[Path] = []
    full_count = 14
    for i in range(full_count):
        img = np.zeros((24, 32, 3), dtype=np.uint8)
        img[:, :, 0] = 20 + 10 * i
        img[:, :, 1] = np.arange(32, dtype=np.uint8)[None, :]
        img[:, :, 2] = np.arange(24, dtype=np.uint8)[:, None]
        p = full_dir / f"{i + 1:06d}.jpg"
        assert cv2.imwrite(str(p), img)
        full_files.append(p)

    part_specs = [("seq_seg_p1", range(0, 8)), ("seq_seg_p2", range(6, 14))]
    for part_name, indices in part_specs:
        pdir = frames_root / part_name
        pdir.mkdir(parents=True, exist_ok=True)
        part_files: list[Path] = []
        for local, src_i in enumerate(indices):
            dest = pdir / f"{local + 1:06d}.jpg"
            shutil.copy2(full_files[src_i], dest)
            part_files.append(dest)
        n = len(part_files)
        _write_segment_part(mod, project, teacher_root, part_name, part_files, _continuous_poses(n))

    # stitched student output at outputs/odom/<seq>/
    from lingbot_mono_vo.runtime.trajectory import save_trajectory

    stitched = student_root / seq
    stitched.mkdir(parents=True, exist_ok=True)
    save_trajectory(
        _continuous_poses(full_count).astype(np.float32),
        stitched,
        np.arange(full_count, dtype=np.float64) / 10.0,
        meta={},
    )
    (stitched / "stitch_report.json").write_text(
        json.dumps({"overlap": 2, "num_frames": full_count}, indent=2), encoding="utf-8"
    )
    (stitched / "trajectory_gt.npz").write_text("placeholder", encoding="utf-8")
    return {
        "mod": mod,
        "project": project,
        "teacher_root": teacher_root,
        "processed": processed,
        "seq": seq,
        "student_root": student_root,
        "out": tmp_path / "report.json",
    }


def test_validator_split_trajectory_teacher_full_reference(tmp_path: Path) -> None:
    fx = _make_fixture(tmp_path)
    mod = fx["mod"]
    with np.load(fx["shard_path"], allow_pickle=False) as data:
        payload_all = {k: np.array(data[k]) for k in data.files}
    fx["shard_path"].unlink()
    per_frame_keys = {"images", "intrinsics", "pose_c2w_metric", "depth_metric", "depth_conf"}
    for k, (lo, hi) in enumerate([(0, 4), (4, 8)], start=1):
        payload = {
            key: (arr[lo:hi] if key in per_frame_keys else arr)
            for key, arr in payload_all.items()
        }
        np.savez_compressed(fx["processed"] / f"seq_test_p{k}.npz", **payload)

    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            "seq_test",
            "--sample",
            "8",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 0
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    group = report["slice_groups"][0]
    assert group["mode"] == "split_trajectory"
    assert group["reference"]["type"] == "teacher_full"
    assert group["status"] == "PASS", [c for c in group["checks"] if c["status"] == "FAIL"]
    checks = {c["id"]: c for c in group["checks"]}
    assert checks["slice.part_seq_test_p1.poses_vs_teacher"]["status"] == "PASS"
    assert checks["slice.part_seq_test_p1.poses_vs_teacher"]["metrics"]["scale_est"] == pytest.approx(
        1.5, rel=1e-5
    )
    assert checks["slice.part_seq_test_p2.poses_vs_teacher"]["status"] == "PASS"
    assert checks["slice.coverage"]["status"] == "PASS"
    assert checks["slice.scale_consistency"]["status"] == "PASS"


def test_validator_independent_teacher_segments_overlap_and_stitch(tmp_path: Path) -> None:
    fx = _make_segment_fixture(tmp_path)
    mod = fx["mod"]
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "0",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 0
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    assert len(report["slice_groups"]) == 1
    group = report["slice_groups"][0]
    assert group["mode"] == "independent_teacher_segments"
    assert group["status"] == "PASS", [c for c in group["checks"] if c["status"] == "FAIL"]
    checks = {c["id"]: c for c in group["checks"]}
    assert checks["slice.overlap"]["status"] == "PASS"
    assert checks["slice.overlap"]["metrics"]["boundaries"][0]["overlap"] == 2
    assert checks["slice.coverage_full_frames"]["status"] == "PASS"
    assert checks["slice.part_frame_counts"]["status"] == "PASS"
    assert checks["slice.cross_part_pose"]["status"] == "INFO"
    assert checks["slice.stitch_report"]["status"] == "PASS"
    assert checks["format.student_npz_schema"]["status"] == "PASS"


def test_validator_independent_segments_detect_frame_mapping_corruption(tmp_path: Path) -> None:
    fx = _make_segment_fixture(tmp_path)
    mod = fx["mod"]
    # Corrupt a non-overlap frame in part 2 (local frame 2 -> full frame 8).
    bad_frame = fx["project"] / "data" / "frames" / "seq_seg_p2" / "000003.jpg"
    cv2.imwrite(str(bad_frame), np.zeros((24, 32, 3), dtype=np.uint8))
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "0",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 1
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    group = report["slice_groups"][0]
    checks = {c["id"]: c for c in group["checks"]}
    assert checks["slice.coverage_full_frames"]["status"] == "FAIL"
    assert group["status"] == "FAIL"
    assert any(
        i["seq_id"] == "seq_seg_p2" and i["field"] == "slice.frame_mapping"
        for i in group["issues"]
    )


def test_validator_sampling_mode_and_header_reader(tmp_path: Path) -> None:
    fx = _make_fixture(tmp_path)
    mod = fx["mod"]
    code = mod.main(
        [
            "--data-root",
            str(fx["project"]),
            "--teacher-root",
            str(fx["teacher_root"]),
            "--shard-root",
            str(fx["processed"]),
            "--seq",
            fx["seq"],
            "--sample",
            "3",
            "--out",
            str(fx["out"]),
        ]
    )
    assert code == 0
    report = json.loads(fx["out"].read_text(encoding="utf-8"))
    seq_rep = report["sequences"][0]
    assert seq_rep["sampling"]["n_sampled"] == 3
    checks = {c["id"]: c for c in seq_rep["checks"]}
    assert checks["num.pose_translation_teacher_vs_shard"]["metrics"]["n_sampled"] == 3
    hdr = mod.npz_header_info(fx["shard_path"])
    assert hdr["pose_c2w_metric"]["shape"] == [8, 4, 4]
    assert hdr["images"]["shape"] == [8, 32, 48, 3]
    assert hdr["depth_metric"]["dtype"] == "float16"

