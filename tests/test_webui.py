"""Tests for scripts/webui/backend/ (workspace scan, command allowlist, GPU lock, HTTP API, frontend assets)."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "scripts" / "webui" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import server as webui  # noqa: E402


def _dispatch(handler_cls, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], bytes]:
    """Invoke a ``BaseHTTPRequestHandler`` subclass in-process (works even without sockets)."""
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw_body)}\r\n"
        f"\r\n"
    ).encode("ascii") + raw_body

    class _FakeSock:
        def __init__(self, data: bytes) -> None:
            self._r = io.BytesIO(data)
            self._w = io.BytesIO()

        def makefile(self, mode: str, *_args):
            return self._r if "r" in mode else self._w

        def sendall(self, data: bytes) -> None:
            self._w.write(data)

        def close(self) -> None:
            pass

    sock = _FakeSock(req)
    handler_cls(sock, ("127.0.0.1", 0), None)
    raw_resp = sock._w.getvalue()
    head, _, payload = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("latin1").split("\r\n")
    status_code = int(lines[0].split()[1])
    headers = {k.strip().lower(): v.strip() for line in lines[1:] if ":" in line for k, v in [line.split(":", 1)]}
    return status_code, headers, payload


def _make_fake_root(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "camera_calib.yaml").write_text(
        "camera:\n  width: 1280\n  height: 720\n  fx: 615.0\n  fy: 615.0\n"
        "  cx: 640.0\n  cy: 360.0\n"
        "runtime:\n  profile: balanced\n  scale_factor: 1.0\n  max_segment_frames: 0\n",
        encoding="utf-8",
    )
    (tmp_path / "configs" / "train_distill.yaml").write_text(
        "hardware:\n  max_vram_gb: 14\ncurriculum:\n  stage1:\n    steps: 100\n  stage2:\n    steps: 50\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "train_manifest.json").write_text(
        json.dumps({"sequences": ["a.npz", "b.npz"]}), encoding="utf-8"
    )
    (tmp_path / "data" / "videos").mkdir(parents=True)
    (tmp_path / "data" / "videos" / "demo.mp4").write_bytes(b"mp4")
    (tmp_path / "outputs" / "gct_small_vo_v1" / "stage1").mkdir(parents=True)
    (tmp_path / "outputs" / "gct_small_vo_v1" / "stage1" / "best.pt").write_bytes(b"pt")
    (tmp_path / "scripts" / "reports").mkdir(parents=True)
    (tmp_path / "scripts" / "reports" / "index.html").write_text("<h1>report</h1>", encoding="utf-8")
    return tmp_path


def test_scan_workspace_and_placeholder_flag(tmp_path: Path) -> None:
    root = _make_fake_root(tmp_path)
    tg_img = root / "datasets" / "train" / "tartanground" / "AbandonedCable" / "Data_diff" / "P1001" / "image_lcam_front"
    tg_img.mkdir(parents=True)
    gt_img = root / "datasets" / "train" / "grandtour" / "2024-10-01-11-29-55" / "images" / "hdr_front"
    gt_img.mkdir(parents=True)
    # Sliced teacher dirs collapse to a single base; hidden/empty dirs are skipped
    t_out = root / "lingbot-map-v2" / "outputs"
    for name in ("tg_alpha_p1", "tg_alpha_p2", "tg_alpha_p10", "tg_beta", "_hidden"):
        d = t_out / name
        d.mkdir(parents=True)
        (d / "frame_000.npz").write_bytes(b"npz")
    (t_out / "empty_dir").mkdir(parents=True)
    status = webui.scan_workspace(root)
    assert status["counts"]["train_manifest"] == 2
    assert status["counts"]["ckpts"] == 1
    assert status["counts"]["videos"] == 1
    assert status["counts"]["reports"] == 1
    assert status["calib"]["is_placeholder"] is True
    assert [x["dataset"] for x in status["frame_sources"]] == ["tartanground", "grandtour"]
    assert status["frame_sources"][0]["seq"] == "tg_abandonedcable_diff_p1001_teacher"
    assert status["frame_sources"][1]["src"] == "datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front"
    assert isinstance(status["test_source_gt"], dict)
    assert status["teacher_outputs"] == ["tg_alpha", "tg_beta"]
    assert status["teacher_output_groups"] == [
        {"name": "tg_alpha", "parts": 3, "has_full": False},
        {"name": "tg_beta", "parts": 0, "has_full": True},
    ]
    # When both full and slices exist for the same base, has_full is True
    (t_out / "tg_alpha").mkdir()
    (t_out / "tg_alpha" / "frame_000.npz").write_bytes(b"npz")
    status2 = webui.scan_workspace(root)
    assert status2["teacher_output_groups"][0] == {"name": "tg_alpha", "parts": 3, "has_full": True}


def test_build_command_allowlist_and_traversal_guards(tmp_path: Path) -> None:
    root = _make_fake_root(tmp_path)
    argv, label, uses_gpu = webui.build_command("train_distill", {"stage": "stage1"}, root, python_exe="py")
    assert argv == ["py", "scripts/train/run/train_distill.py", "--stage", "stage1", "--log-file", "logs/stage1.log"]
    assert uses_gpu is True and "stage1" in label

    argv_vo, _, _ = webui.build_command(
        "video_odom",
        {"video": "data/videos/demo.mp4", "ckpt": "outputs/gct_small_vo_v1/stage1/best.pt", "fps": 10, "t_base_cam": True},
        root,
        python_exe="py",
    )
    assert "--t-base-cam" in argv_vo and "--source" in argv_vo

    # Disallowed action and path traversal must fail loudly
    with pytest.raises(ValueError):
        webui.build_command("rm_rf", {}, root)
    with pytest.raises(ValueError):
        webui.build_command("video_odom", {"video": "../../etc/passwd", "ckpt": "outputs/gct_small_vo_v1/stage1/best.pt"}, root)
    with pytest.raises(ValueError):
        webui.build_command("check_teacher_gt", {"seq": "bad;rm -rf /"}, root)
    argv_ct_p, _, _ = webui.build_command("check_teacher_gt", {"seq": "tg_alpha", "prefer": "slices"}, root, python_exe="py")
    assert "--prefer" in argv_ct_p and "slices" in argv_ct_p
    argv_ct_a, _, _ = webui.build_command("check_teacher_gt", {"seq": "tg_alpha", "prefer": "auto"}, root, python_exe="py")
    assert "--prefer" not in argv_ct_a
    with pytest.raises(ValueError):
        webui.build_command("build_manifest", {"pattern": "../secret/*.npz"}, root)

    # Multi-item stage_extract passes separate --only tokens safely
    argv_st, _, _ = webui.build_command(
        "stage_extract",
        {"dataset": "tartanground", "only": ["AbandonedCable/Data_diff/P1000", "AbandonedCable/Data_diff/P1001"], "overwrite": True, "no_test_sources": True},
        root,
        python_exe="py",
    )
    assert argv_st == [
        "py", "datasets/train/stage.py", "--dataset", "tartanground",
        "--only", "AbandonedCable/Data_diff/P1000", "AbandonedCable/Data_diff/P1001",
        "--overwrite", "--no-test-sources",
    ]
    with pytest.raises(ValueError):
        webui.build_command("stage_extract", {"only": ["--evil-flag"]}, root)

    argv_mc, _, _ = webui.build_command("manage_convert", {"dataset": "tartanground", "dry_run": True}, root, python_exe="py")
    assert argv_mc == ["py", "scripts/dataset/convert/manage_shards.py", "--dataset", "tartanground", "--all", "--dry-run"]

    # New video_odom / auto_odom / test-source plot options
    argv_vo2, _, _ = webui.build_command(
        "video_odom",
        {"video": "data/videos/demo.mp4", "ckpt": "outputs/gct_small_vo_v1/stage1/best.pt", "mode": "window", "keyframe_gating": True, "overwrite": True},
        root,
        python_exe="py",
    )
    assert "--mode" in argv_vo2 and "window" in argv_vo2 and "--keyframe-gating" in argv_vo2 and "--overwrite" in argv_vo2

    argv_ao, _, ao_gpu = webui.build_command(
        "auto_odom",
        {"video": "data/videos/demo.mp4", "ckpt": "outputs/gct_small_vo_v1/stage1/best.pt", "keyframe_gating": True, "skip_teacher": True, "overwrite": True, "dry_run": True},
        root,
        python_exe="py",
    )
    assert ao_gpu is True and "--keyframe-gating" in argv_ao and "--skip-teacher" in argv_ao and "--overwrite" in argv_ao and "--dry-run" in argv_ao

    ts_dir = root / "datasets" / "test" / "demo_src"
    ts_dir.mkdir(parents=True)
    (ts_dir / "plot_gt_odometry.py").write_text("", encoding="utf-8")
    (ts_dir / "plot_model_odometry.py").write_text("", encoding="utf-8")
    argv_pg, _, _ = webui.build_command("plot_gt", {"source": "demo_src"}, root, python_exe="py")
    assert argv_pg == ["py", "datasets/test/demo_src/plot_gt_odometry.py"]
    argv_pm, _, _ = webui.build_command("plot_model", {"source": "demo_src", "ckpt": "outputs/gct_small_vo_v1/stage1/best.pt", "rerun": True}, root, python_exe="py")
    assert argv_pm == ["py", "datasets/test/demo_src/plot_model_odometry.py", "--ckpt", "outputs/gct_small_vo_v1/stage1/best.pt", "--rerun"]

    # TartanGround / GrandTour teacher pipeline (QUICKSTART §2.2 steps 1-4)
    img_dir = root / "datasets" / "train" / "tartanground" / "AbandonedCable" / "Data_diff" / "P1001" / "image_lcam_front"
    img_dir.mkdir(parents=True)
    argv_ef, _, ef_gpu = webui.build_command(
        "extract_frames_ds",
        {"dataset": "tartanground", "src": "datasets/train/tartanground/AbandonedCable/Data_diff/P1001/image_lcam_front", "seq": "tg_p1001_teacher", "overwrite": True},
        root,
        python_exe="py",
    )
    assert ef_gpu is False and argv_ef == [
        "py", "scripts/dataset/frames/extract_dataset_frames.py", "--dataset", "tartanground",
        "--src", "datasets/train/tartanground/AbandonedCable/Data_diff/P1001/image_lcam_front",
        "--seq", "tg_p1001_teacher", "--overwrite",
    ]

    argv_pt_dry, _, dry_gpu = webui.build_command(
        "prepare_teacher",
        {"seq": "tg_p1001_teacher", "conda_env": "lingbot-map2", "known_distance": 0, "split_over": 800, "split_part_size": 700, "segment_overlap": 60, "no_manifest": True, "dry_run": True},
        root,
        python_exe="py",
    )
    assert dry_gpu is False and "--dry-run" in argv_pt_dry and "--no-manifest" in argv_pt_dry and "--split-part-size" in argv_pt_dry
    _, _, real_gpu = webui.build_command("prepare_teacher", {"seq": "tg_p1001_teacher"}, root, python_exe="py")
    assert real_gpu is True

    # Numerical sort for _p2 vs _p10
    (root / "data" / "processed" / "tg_p1001_teacher_p10.npz").write_bytes(b"")
    (root / "data" / "processed" / "tg_p1001_teacher_p2.npz").write_bytes(b"")
    (root / "data" / "processed" / "tg_p1001_teacher_p1.npz").write_bytes(b"")
    gt_ref = root / "datasets" / "test" / "demo_src" / "gt" / "trajectory.npz"
    gt_ref.parent.mkdir(parents=True)
    gt_ref.write_bytes(b"")
    argv_st_t, _, _ = webui.build_command(
        "stitch_teacher",
        {"prefix": "tg_p1001_teacher", "overlap": 60, "gt_reference": "datasets/test/demo_src/gt/trajectory.npz", "anchor_to_gt": True, "smooth_window": 0},
        root,
        python_exe="py",
    )
    assert argv_st_t == [
        "py", "scripts/dataset/teacher/stitch_trajectories.py", "--inputs",
        "data/processed/tg_p1001_teacher_p1.npz",
        "data/processed/tg_p1001_teacher_p2.npz",
        "data/processed/tg_p1001_teacher_p10.npz",
        "--overlap", "60",
        "--gt-reference", "datasets/test/demo_src/gt/trajectory.npz",
        "--anchor-to-gt", "--smooth-window", "0",
        "--out", "data/processed", "--prefix", "tg_p1001_teacher",
    ]
    with pytest.raises(ValueError):
        webui.build_command("stitch_teacher", {"prefix": "missing_seq"}, root)

    # Single unsplit teacher shard: must NOT overwrite raw shard, writes <prefix>_anchored.npz instead
    (root / "data" / "processed" / "single_teacher.npz").write_bytes(b"")
    with pytest.raises(ValueError):
        webui.build_command("stitch_teacher", {"prefix": "single_teacher"}, root)
    with pytest.raises(ValueError, match="导出 GT"):
        webui.build_command(
            "stitch_teacher",
            {"prefix": "single_teacher", "gt_reference": "datasets/test/demo_src/gt/missing.npz", "anchor_to_gt": True},
            root,
        )
    argv_st_s, label_s, _ = webui.build_command(
        "stitch_teacher",
        {"prefix": "single_teacher", "gt_reference": "datasets/test/demo_src/gt/trajectory.npz", "anchor_to_gt": True},
        root,
        python_exe="py",
    )
    assert "single_teacher_anchored" in label_s and argv_st_s == [
        "py", "scripts/dataset/teacher/stitch_trajectories.py", "--inputs",
        "data/processed/single_teacher.npz",
        "--overlap", "3",
        "--gt-reference", "datasets/test/demo_src/gt/trajectory.npz",
        "--anchor-to-gt", "--smooth-window", "0",
        "--out", "data/processed", "--prefix", "single_teacher_anchored",
    ]


def test_job_manager_runs_logs_and_enforces_gpu_lock(tmp_path: Path) -> None:
    mgr = webui.JobManager(tmp_path)
    j = mgr.start("echo", "echo test", [sys.executable, "-c", "print('hello'); print('world')"], uses_gpu=False)
    for _ in range(50):
        info = mgr.get(j.job_id)
        if info["status"] != "running":
            break
        time.sleep(0.05)
    assert info["status"] == "done"
    assert info["logs"] == ["hello", "world"]

    # doctor.py exit code 2 means "warnings only (non-blocking)", not "failed"
    w = mgr.start("doctor", "doctor warn", [sys.executable, "-c", "import sys; sys.exit(2)"], uses_gpu=False)
    for _ in range(50):
        wi = mgr.get(w.job_id)
        if wi["status"] != "running":
            break
        time.sleep(0.05)
    assert wi["status"] == "warn" and wi["returncode"] == 2

    # check_teacher_gt exit code 1 means report generated with FAIL verdict (warn, not crashed)
    wt = mgr.start("check_teacher_gt", "teacher check warn", [sys.executable, "-c", "import sys; sys.exit(1)"], uses_gpu=False)
    for _ in range(50):
        wti = mgr.get(wt.job_id)
        if wti["status"] != "running":
            break
        time.sleep(0.05)
    assert wti["status"] == "warn" and wti["returncode"] == 1

    # Exclusive GPU lock blocks a second concurrent GPU job
    g1 = mgr.start("sleep1", "gpu1", [sys.executable, "-c", "import time; time.sleep(2)"], uses_gpu=True)
    with pytest.raises(RuntimeError):
        mgr.start("sleep2", "gpu2", [sys.executable, "-c", "print(1)"], uses_gpu=True)
    stopped = mgr.stop(g1.job_id)
    assert stopped["status"] == "stopped"

    # Closing/deleting a job removes it (and stops it first if still running)
    d1 = mgr.start("sleep3", "del test", [sys.executable, "-c", "import time; time.sleep(2)"], uses_gpu=True)
    assert mgr.delete(d1.job_id)["deleted"] == d1.job_id
    assert all(item["id"] != d1.job_id for item in mgr.list())


def test_http_endpoints_and_calib_update(tmp_path: Path) -> None:
    root = _make_fake_root(tmp_path)
    mgr = webui.JobManager(root)
    handler_cls = webui.make_handler(root, mgr)

    code, _, html_bytes = _dispatch(handler_cls, "GET", "/")
    assert code == 200 and b"LingBot-Mono-VO" in html_bytes
    assert b"/static/styles.css" in html_bytes and b"/static/app.js" in html_bytes

    # Separated frontend assets are served with proper Content-Type and traversal guard
    code_css, hdr_css, css_bytes = _dispatch(handler_cls, "GET", "/static/styles.css")
    assert code_css == 200 and "text/css" in hdr_css.get("content-type", "") and b":root" in css_bytes
    code_js, hdr_js, js_bytes = _dispatch(handler_cls, "GET", "/static/app.js")
    assert code_js == 200 and "javascript" in hdr_js.get("content-type", "") and b"PARAM_BUILDERS" in js_bytes
    code_bad_fe, _, _ = _dispatch(handler_cls, "GET", "/static/../backend/server.py")
    assert code_bad_fe == 400

    code, _, status_bytes = _dispatch(handler_cls, "GET", "/api/status")
    status = json.loads(status_bytes.decode("utf-8"))
    assert code == 200 and status["counts"]["ckpts"] == 1

    code, _, st_bytes = _dispatch(handler_cls, "GET", "/api/stage/items?dataset=all")
    assert code == 200 and isinstance(json.loads(st_bytes.decode("utf-8"))["items"], list)
    code, _, sh_bytes = _dispatch(handler_cls, "GET", "/api/shards/items?dataset=all")
    assert code == 200 and isinstance(json.loads(sh_bytes.decode("utf-8"))["items"], list)

    # Preview endpoint
    code, _, prev_bytes = _dispatch(handler_cls, "POST", "/api/preview", {"action": "doctor", "params": {"skip_teacher": True}})
    assert code == 200 and "--skip-teacher" in json.loads(prev_bytes.decode("utf-8"))["cmd"]

    # Safe file preview works; disallowed extension / traversal blocked
    code, _, rep_bytes = _dispatch(handler_cls, "GET", "/files/scripts/reports/index.html")
    assert code == 200 and b"<h1>report</h1>" in rep_bytes
    code, _, ts_bytes = _dispatch(handler_cls, "GET", "/api/train/status?stage=stage1")
    ts_data = json.loads(ts_bytes.decode("utf-8"))
    assert code == 200 and ts_data["stage"] == "stage1" and "checks" in ts_data
    argv_cts, _, cts_gpu = webui.build_command("check_train_status", {"stage": "stage1", "eval_val": True}, root, python_exe="py")
    assert cts_gpu is True and argv_cts == ["py", "scripts/train/monitor/check_train_status.py", "--stage", "stage1", "--eval-val"]
    argv_cts_fast, _, cts_fast_gpu = webui.build_command("check_train_status", {"stage": "stage1", "eval_val": False}, root, python_exe="py")
    assert cts_fast_gpu is False and argv_cts_fast == ["py", "scripts/train/monitor/check_train_status.py", "--stage", "stage1"]
    code, _, dg_bytes = _dispatch(handler_cls, "GET", "/api/train/diagnose?stage=stage1")
    dg_data = json.loads(dg_bytes.decode("utf-8"))
    assert code == 200 and "findings" in dg_data and "summary" in dg_data
    argv_dg, _, dg_gpu = webui.build_command("diagnose_bottleneck", {"stage": "stage1", "write_config": "configs/train_distill_tuned.yaml"}, root, python_exe="py")
    assert dg_gpu is False and argv_dg == ["py", "scripts/train/monitor/diagnose_vo_bottleneck.py", "--stage", "stage1", "--write-config", "configs/train_distill_tuned.yaml"]
    with pytest.raises(ValueError, match="拒绝覆盖"):
        webui.build_command("diagnose_bottleneck", {"stage": "stage1", "write_config": "configs/train_distill.yaml"}, root, python_exe="py")
    code, _, _ = _dispatch(handler_cls, "GET", "/files/outputs/gct_small_vo_v1/stage1/best.pt")
    assert code == 403
    code, _, _ = _dispatch(handler_cls, "GET", "/files/../../etc/passwd")
    assert code == 400

    # Update camera_calib.yaml safely with backup
    code, _, upd_bytes = _dispatch(
        handler_cls,
        "POST",
        "/api/config/calib",
        {"width": 1280, "height": 720, "fx": 720, "fy": 720, "cx": 640, "cy": 360, "profile": "balanced", "scale_factor": 1.05, "max_segment_frames": 24},
    )
    updated = json.loads(upd_bytes.decode("utf-8"))
    assert code == 200 and updated["is_placeholder"] is False and updated["fx"] == 720.0
    assert (root / "configs" / "camera_calib.yaml.bak").is_file()


def test_client_disconnect_is_ignored_silently(tmp_path: Path) -> None:
    root = _make_fake_root(tmp_path)
    mgr = webui.JobManager(root)
    handler_cls = webui.make_handler(root, mgr)
    req = b"GET /files/scripts/reports/index.html HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"

    class _BrokenWriteSock:
        def __init__(self, data: bytes) -> None:
            self._r = io.BytesIO(data)

        def makefile(self, mode: str, *_args):
            if "r" in mode:
                return self._r

            class _BrokenW:
                def write(self, _b: bytes) -> int:
                    raise BrokenPipeError("client gone")

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    pass

            return _BrokenW()

        def sendall(self, _data: bytes) -> None:
            raise BrokenPipeError("client gone")

        def close(self) -> None:
            pass

    # Must return cleanly without propagating BrokenPipeError or attempting a 500 response.
    handler_cls(_BrokenWriteSock(req), ("127.0.0.1", 0), None)
