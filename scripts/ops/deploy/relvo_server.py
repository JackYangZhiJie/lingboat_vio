#!/usr/bin/env python3
"""Zero-dependency HTTP/REST inference server & Web Console for RelVO-E2E.

Designed to run directly inside the prebuilt ``lingbot-mono-vo`` PyTorch container
(uses only Python stdlib + project runtime deps: torch, numpy, opencv, yaml, matplotlib).

Endpoints:
  GET  /                         Interactive Web Console (video/frame upload + live plot)
  GET  /health                   Model, GPU, VRAM, checkpoint metadata & latency stats
  POST /api/stream/reset         Create/reset a streaming odometry session
  POST /api/stream/frame         Push one RGB frame (JSON base64 / raw image / multipart)
  GET  /api/stream/trajectory    Retrieve accumulated trajectory for a session
  POST /api/infer/video          Upload video (or pass server path) -> full trajectory & PNG
  GET  /api/outputs              List recent inference runs
  GET  /api/outputs/<id>/<file>  Download output artifact (.npz/.csv/.tum/.json/.png)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import mimetypes
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train" / "run"))

from lingbot_mono_vo.runtime.streaming_vo import StreamingConfig, StreamingVO
from lingbot_mono_vo.runtime.trajectory import (
    path_length,
    pose_to_quat_xyzw,
    save_trajectory,
    to_tum,
)
from train_distill import build_model_from_yaml, load_yaml

DEFAULT_TEACHER_REPO = REPO_ROOT.parent / "lingbot" / "lingbot-map-v2"
# 0 = run teacher in one whole stream (recommended). LingBot-Map 2.0's default
# Uniform320 policy keeps <= ~328 persistent keyframes regardless of video length,
# well below the 1024 KV-cache capacity. Splitting into independent segments breaks
# monocular scale/heading continuity and causes stitch_trajectories.py to clamp/bend
# unscaled teacher poses (~0.005 m/frame vs metric MIN_BASELINE_M=0.05 / MAX_SCALE=2.0).
TEACHER_MAX_SEGMENT_FRAMES = 0
TEACHER_OVERLAP_FRAMES = 60

MAX_JSON_BODY = 32 * 1024 * 1024  # 32 MB for single-frame base64 payloads
MAX_VIDEO_BODY = 1024 * 1024 * 1024  # 1 GB for video uploads
MAX_SESSIONS = 16
SESSION_TTL_S = 3600.0
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ALLOWED_ARTIFACT_EXTS = {".npz", ".csv", ".tum", ".json", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def load_calib_defaults(calib_path: Path) -> Dict[str, Any]:
    with open(calib_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cam = raw.get("camera", {}) or {}
    rt = raw.get("runtime", {}) or {}
    t_bc = None
    block = cam.get("T_base_cam")
    if isinstance(block, dict) and "rotation_matrix" in block and "translation" in block:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = np.asarray(block["rotation_matrix"], dtype=np.float64)
        mat[:3, 3] = np.asarray(block["translation"], dtype=np.float64)
        t_bc = mat
    return {
        "width": int(cam.get("width", 1280)),
        "height": int(cam.get("height", 720)),
        "fx": float(cam.get("fx", 615.0)),
        "fy": float(cam.get("fy", 615.0)),
        "cx": float(cam.get("cx", 640.0)),
        "cy": float(cam.get("cy", 360.0)),
        "T_base_cam": t_bc,
        "T_base_cam_inv": np.linalg.inv(t_bc) if t_bc is not None else None,
        "scale_factor": float(rt.get("scale_factor", 1.0)),
        "profile": str(rt.get("profile", "balanced")),
    }


def extract_quicktime_camera_meta(video_path: Path) -> Dict[str, Any]:
    """Scan QuickTime ``keys``/``ilst`` metadata atoms in head/tail for camera focal length."""
    size = video_path.stat().st_size
    chunks: List[bytes] = []
    with open(video_path, "rb") as f:
        chunks.append(f.read(min(size, 2 * 1024 * 1024)))
        if size > 2 * 1024 * 1024:
            f.seek(max(0, size - 4 * 1024 * 1024))
            chunks.append(f.read())

    out: Dict[str, Any] = {}
    for buf in chunks:
        search_pos = 0
        while True:
            kp = buf.find(b"keys", search_pos)
            if kp == -1 or kp < 4:
                break
            search_pos = kp + 4
            ksize = struct.unpack(">I", buf[kp - 4 : kp])[0]
            if ksize < 16 or kp - 4 + ksize > len(buf):
                continue
            kblock = buf[kp + 8 : kp - 4 + ksize]
            if len(kblock) < 4:
                continue
            cnt = struct.unpack(">I", kblock[:4])[0]
            if cnt == 0 or cnt > 512:
                continue
            keys: List[str] = []
            off = 4
            ok = True
            for _ in range(cnt):
                if off + 8 > len(kblock):
                    ok = False
                    break
                ks = struct.unpack(">I", kblock[off : off + 4])[0]
                if ks < 8 or off + ks > len(kblock):
                    ok = False
                    break
                keys.append(kblock[off + 8 : off + ks].decode("utf-8", errors="ignore"))
                off += ks
            if not ok:
                continue
            ilst_pos = buf.find(b"ilst", kp - 4 + ksize)
            if ilst_pos == -1 or ilst_pos < 4:
                continue
            isize = struct.unpack(">I", buf[ilst_pos - 4 : ilst_pos])[0]
            if isize < 8 or ilst_pos - 4 + isize > len(buf):
                continue
            iblock = buf[ilst_pos + 4 : ilst_pos - 4 + isize]
            ioff = 0
            while ioff + 8 <= len(iblock):
                esize, eidx = struct.unpack(">II", iblock[ioff : ioff + 8])
                if esize < 8 or ioff + esize > len(iblock):
                    break
                if 1 <= eidx <= len(keys):
                    kname = keys[eidx - 1]
                    entry = iblock[ioff + 8 : ioff + esize]
                    dp = entry.find(b"data")
                    if dp != -1 and dp >= 4 and dp + 12 <= len(entry):
                        dsize = struct.unpack(">I", entry[dp - 4 : dp])[0]
                        raw_val = entry[dp + 12 : dp - 4 + dsize]
                        if kname == "com.apple.quicktime.camera.focal_length.35mm_equivalent":
                            try:
                                val = float(raw_val.decode("ascii", errors="ignore").strip())
                                if 5.0 <= val <= 300.0:
                                    out["focal_length_35mm_eq"] = val
                            except ValueError:
                                pass
                        elif kname == "com.apple.quicktime.camera.lens_model":
                            text = raw_val.decode("utf-8", errors="ignore").strip()
                            if text:
                                out["lens_model"] = text
                ioff += esize
    return out


def scale_intrinsics(
    calib: Dict[str, Any],
    img_w: int,
    img_h: int,
    override: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[float, float, float, float]:
    if override is not None:
        return override
    sx = img_w / max(1.0, float(calib["width"]))
    sy = img_h / max(1.0, float(calib["height"]))
    return (
        float(calib["fx"]) * sx,
        float(calib["fy"]) * sy,
        float(calib["cx"]) * sx,
        float(calib["cy"]) * sy,
    )


def decode_image_rgb(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode image bytes (supported: JPEG/PNG/BMP/WebP)")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def parse_multipart_form(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Minimal RFC 7578 multipart/form-data parser (no deprecated cgi module needed)."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type)
    if not m:
        raise ValueError("Missing multipart boundary in Content-Type")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}
    for part in body.split(delim):
        if not part or part in (b"--", b"--\r\n", b"\r\n"):
            continue
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if b"\r\n\r\n" not in part:
            continue
        header_raw, payload = part.split(b"\r\n\r\n", 1)
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        header_text = header_raw.decode("utf-8", errors="replace")
        disp_m = re.search(r'name="([^"]+)"', header_text)
        if not disp_m:
            continue
        name = disp_m.group(1)
        fn_m = re.search(r'filename="([^"]*)"', header_text)
        if fn_m is not None:
            files[name] = (fn_m.group(1), payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace").strip()
    return fields, files


def render_trajectory_png(poses: np.ndarray, out_png: Path, title: str = "RelVO-E2E Trajectory") -> None:
    pts = poses[:, :3, 3]
    x = pts[:, 0]
    z = pts[:, 2]
    total_len = path_length(poses)

    fig, ax = plt.subplots(1, 1, figsize=(7.0, 6.2), dpi=135)
    ax.plot(x, z, color="#2563eb", linewidth=2.0, label=f"RelVO-E2E ({len(poses)} frames, {total_len:.1f} m)")
    ax.scatter([x[0]], [z[0]], color="#16a34a", s=60, zorder=5, label="Start (0, 0)")
    ax.scatter([x[-1]], [z[-1]], color="#dc2626", marker="s", s=50, zorder=5, label="End")
    ax.set_xlabel("X [m] (camera right)")
    ax.set_ylabel("Z [m] (camera forward)")
    ax.set_title(f"{title} — Top View X-Z")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def _align_origin(poses: np.ndarray) -> np.ndarray:
    p = np.asarray(poses, dtype=np.float64)
    return np.einsum("ij,njk->nik", np.linalg.inv(p[0]), p)


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Solve ``dst ~ s * (src @ R.T) + t`` for Nx3 point sets."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S_c = src - mu_s
    D_c = dst - mu_d
    cov = (D_c.T @ S_c) / max(1, len(src))
    U, sig, Vt = np.linalg.svd(cov)
    d_sign = np.ones(3, dtype=np.float64)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        d_sign[-1] = -1.0
        R = U @ Vt
    var_s = float((S_c**2).sum() / max(1, len(src)))
    scale = float((sig * d_sign).sum() / var_s) if var_s > 1e-12 else 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def _rpe_rot_deg(pred: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(pred), len(ref))
    if n < 2:
        return 0.0
    dp = np.einsum("nij,njk->nik", np.linalg.inv(pred[: n - 1]), pred[1:n])
    dr = np.einsum("nij,njk->nik", np.linalg.inv(ref[: n - 1]), ref[1:n])
    err = np.einsum("nij,njk->nik", np.linalg.inv(dr[:, :3, :3]), dp[:, :3, :3])
    tr = np.trace(err, axis1=1, axis2=2)
    ang = np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    return float(np.rad2deg(np.sqrt(np.mean(ang**2))))


def render_teacher_vs_model_png(
    model_poses: np.ndarray,
    teacher_poses: np.ndarray,
    out_png: Path,
    *,
    title: str = "Teacher vs RelVO-E2E",
    scale_calibrated: bool = False,
) -> Dict[str, Any]:
    """Compare ``model`` (blue solid) and ``teacher pseudo-GT`` (orange dashed) on one figure."""
    n = min(len(model_poses), len(teacher_poses))
    m_aln = _align_origin(model_poses[:n])
    t_aln = _align_origin(teacher_poses[:n])
    m_pts = m_aln[:, :3, 3]
    t_pts_raw = t_aln[:, :3, 3]
    m_len = path_length(m_aln)
    t_raw_len = path_length(t_aln)

    if scale_calibrated:
        align_mode = "origin"
        s_factor = 1.0
        t_pts = t_pts_raw
        err = np.linalg.norm(m_pts - t_pts, axis=1)
        ate_m = float(np.sqrt(np.mean(err**2)))
        scale_err_pct = float(100.0 * abs(m_len - t_raw_len) / max(t_raw_len, 1e-6))
        t_label = f"teacher pseudo-GT ({len(t_aln)} frames, {t_raw_len:.1f} m)"
        t_plot_mode = "metric"
    else:
        align_mode = "sim3"
        s_factor, R, tr = _umeyama_sim3(t_pts_raw, m_pts)
        # Metrics: full 3D Sim(3) shape RMSE (ignores initial heading drift)
        t_pts_sim3 = s_factor * (t_pts_raw @ R.T) + tr
        t_pts_sim3 = t_pts_sim3 - t_pts_sim3[0]
        err = np.linalg.norm(m_pts - t_pts_sim3, axis=1)
        ate_m = float(np.sqrt(np.mean(err**2)))
        scale_err_pct = float(100.0 * ate_m / max(m_len, 1e-6))
        t_scaled_len = t_raw_len * s_factor
        # Display: keep BOTH starting at (0,0) facing +Z (scale-only, no confusing global rotation)
        t_pts = s_factor * t_pts_raw
        # LingBot-Map 2.0 outputs scene_scale="arbitrary"; plot uses Sim(3)-scaled length
        t_label = f"teacher ({len(t_aln)} frames, {t_scaled_len:.1f} m)"
        t_plot_mode = "scale-only at frame 0"

    rpe_rot = _rpe_rot_deg(m_aln, t_aln)

    fig, ax = plt.subplots(1, 1, figsize=(7.4, 6.4), dpi=135)
    ax.plot(m_pts[:, 0], m_pts[:, 2], color="#2563eb", linestyle="-", linewidth=2.0, label=f"model RelVO-E2E ({len(m_aln)} frames, {m_len:.1f} m)")
    ax.plot(t_pts[:, 0], t_pts[:, 2], color="#f59e0b", linestyle="--", linewidth=2.0, label=t_label)
    # Show start/end markers on the trajectories without cluttering the legend
    ax.scatter([0.0], [0.0], color="#16a34a", s=65, zorder=6)
    ax.scatter([m_pts[-1, 0]], [m_pts[-1, 2]], color="#2563eb", marker="s", s=52, zorder=5)
    ax.scatter([t_pts[-1, 0]], [t_pts[-1, 2]], color="#f59e0b", marker="s", s=52, zorder=5)
    ax.set_xlabel("X [m] (camera right)")
    ax.set_ylabel("Z [m] (camera forward)")
    ax.set_title(f"{title} — Top View X-Z ({t_plot_mode})")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

    return {
        "align": align_mode,
        "frames": n,
        "model_length_m": round(m_len, 4),
        "teacher_raw_length": round(t_raw_len, 4),
        "teacher_scaled_length_m": round(t_raw_len * s_factor, 4),
        "scale_calibrated": bool(scale_calibrated),
        "sim3_scale_teacher_to_model": round(s_factor, 4),
        "rmse_m": round(ate_m, 4),
        "rmse_pct_of_model_len" if not scale_calibrated else "scale_error_pct": round(scale_err_pct, 2),
        "rpe_rot_deg": round(rpe_rot, 4),
    }


def run_teacher_pipeline(
    frames_dir: Path,
    *,
    num_frames: int,
    teacher_repo: Path,
    teacher_python: str,
    work_dir: Path,
    fps: float,
    known_distance: Optional[float] = None,
    max_segment_frames: int = TEACHER_MAX_SEGMENT_FRAMES,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run LingBot-Map 2.0 teacher using the repo's official scripts.

    Defaults to a single whole stream (``max_segment_frames=0``) so the official
    Uniform320 keyframe policy maintains one globally consistent scale and frame
    across the full video (matching ``prepare_all.py`` and ``auto_odometry.py --whole``).
    Only splits when ``max_segment_frames > 0`` is explicitly requested.
    """
    run_teacher_py = REPO_ROOT / "scripts" / "dataset" / "teacher" / "run_teacher.py"
    convert_py = REPO_ROOT / "scripts" / "dataset" / "convert" / "convert_v2_npz.py"
    split_py = REPO_ROOT / "scripts" / "dataset" / "frames" / "split_frames.py"
    stitch_py = REPO_ROOT / "scripts" / "dataset" / "teacher" / "stitch_trajectories.py"

    t_start = time.perf_counter()
    seg_dirs: List[Path] = []
    if max_segment_frames <= 0 or num_frames <= max_segment_frames:
        seg_dirs = [frames_dir]
    else:
        seg_root = work_dir / "segments"
        per_part = max(1, max_segment_frames - TEACHER_OVERLAP_FRAMES)
        subprocess.run(
            [
                teacher_python,
                str(split_py),
                "--frames",
                str(frames_dir),
                "--per-part",
                str(per_part),
                "--overlap",
                str(TEACHER_OVERLAP_FRAMES),
                "--out-dir",
                str(seg_root),
                "--prefix",
                "seg",
                "--overwrite",
            ],
            check=True,
            cwd=str(REPO_ROOT),
        )
        seg_dirs = sorted(
            (p for p in seg_root.iterdir() if p.is_dir() and p.name.startswith("seg_p")),
            key=lambda p: int(p.name.rsplit("p", 1)[-1]),
        )
        if not seg_dirs:
            raise RuntimeError("split_frames.py produced no segment directories")

    shard_paths: List[Path] = []
    for idx, seg_dir in enumerate(seg_dirs, start=1):
        raw_out = work_dir / f"raw_p{idx}"
        shard_out = work_dir / f"teacher_p{idx}.npz"
        subprocess.run(
            [
                teacher_python,
                str(run_teacher_py),
                "--frames",
                str(seg_dir),
                "--teacher-repo",
                str(teacher_repo),
                "--output",
                str(raw_out),
                "--python",
                teacher_python,
                "--skip-gpu-check",
                "--overwrite",
            ],
            check=True,
            cwd=str(REPO_ROOT),
        )
        conv_cmd = [
            teacher_python,
            str(convert_py),
            "--npz",
            str(raw_out),
            "--images",
            str(seg_dir),
            "--out",
            str(shard_out),
        ]
        if len(seg_dirs) == 1 and known_distance and known_distance > 0:
            conv_cmd += ["--known-distance", f"{known_distance:g}"]
        subprocess.run(conv_cmd, check=True, cwd=str(REPO_ROOT))
        shard_paths.append(shard_out)

    teacher_policy = "Uniform320"
    teacher_provenance: Dict[str, Any] = {}
    stitch_warning: Optional[str] = None
    if len(shard_paths) == 1:
        with np.load(shard_paths[0], allow_pickle=False) as d:
            poses = np.array(d["pose_c2w_metric"], dtype=np.float32)
            scale_valid = bool(d["scale_valid"].item()) if "scale_valid" in d.files else False
            if "teacher_meta_json" in d.files:
                try:
                    raw_meta = json.loads(str(d["teacher_meta_json"].item()))
                    if isinstance(raw_meta, dict):
                        teacher_provenance = raw_meta
                        if raw_meta.get("keyframe_policy"):
                            teacher_policy = str(raw_meta["keyframe_policy"])
                except (ValueError, TypeError):
                    pass
    else:
        stitch_dir = work_dir / "stitched"
        subprocess.run(
            [
                teacher_python,
                str(stitch_py),
                "--inputs",
                *[str(p) for p in shard_paths],
                "--overlap",
                str(TEACHER_OVERLAP_FRAMES),
                "--fps",
                f"{fps:g}",
                "--out",
                str(stitch_dir),
                "--prefix",
                "teacher",
                "--allow-degraded",
            ],
            check=True,
            cwd=str(REPO_ROOT),
        )
        stitch_report_path = stitch_dir / "stitch_report.json"
        if stitch_report_path.is_file():
            try:
                srep = json.loads(stitch_report_path.read_text(encoding="utf-8"))
                bad_joints = [
                    j for j in srep.get("joints", [])
                    if j.get("method") not in ("robust", "gt-anchor", "gt-scale+overlap")
                    or abs(float(j.get("rot_applied_deg", 0.0))) > 2.0
                ]
                if bad_joints:
                    stitch_warning = (
                        f"{len(bad_joints)} seam(s) degraded during teacher stitching; "
                        "rerun with --teacher-max-segment-frames 0 (single stream)"
                    )
                    print(f"[relvo-server][warn] {stitch_warning}", flush=True)
            except (OSError, ValueError):
                pass
        with np.load(stitch_dir / "teacher.npz", allow_pickle=False) as d:
            poses = np.array(d["pose_c2w_metric"], dtype=np.float32)
        scale_valid = False
        if known_distance and known_distance > 0:
            cur_len = path_length(poses)
            if cur_len > 1e-6:
                poses[:, :3, 3] *= float(known_distance) / cur_len
                scale_valid = True

    meta_out: Dict[str, Any] = {
        "teacher_segments": len(seg_dirs),
        "teacher_frames": int(len(poses)),
        "teacher_scale_valid": scale_valid,
        "teacher_wall_time_s": round(time.perf_counter() - t_start, 2),
        "teacher_policy": teacher_policy,
    }
    if teacher_provenance:
        for k in ("keyframe_interval", "persistent_count"):
            if k in teacher_provenance:
                meta_out[f"teacher_{k}"] = teacher_provenance[k]
    if stitch_warning:
        meta_out["stitch_warning"] = stitch_warning
    return poses, meta_out


@dataclass
class StreamSession:
    session_id: str
    vo: StreamingVO
    profile: str
    hw: Tuple[int, int]
    scale_factor: float
    keyframe_gating: bool
    run_depth: bool
    t_base_cam: bool
    fps: float
    intrinsics_override: Optional[Tuple[float, float, float, float]] = None
    timestamps: List[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    total_infer_ms: float = 0.0
    frame_count: int = 0


class RelVOEngine:
    def __init__(
        self,
        *,
        model_config: Path,
        train_config: Path,
        ckpt_path: Path,
        calib_path: Path,
        outputs_root: Path,
        device_str: str = "auto",
        use_bf16: bool = True,
        teacher_repo: Optional[Path] = None,
        teacher_python: Optional[str] = None,
        teacher_max_segment_frames: int = TEACHER_MAX_SEGMENT_FRAMES,
    ) -> None:
        self.model_config_path = model_config
        self.train_config_path = train_config
        self.ckpt_path = ckpt_path
        self.calib_path = calib_path
        self.outputs_root = outputs_root
        self.outputs_root.mkdir(parents=True, exist_ok=True)
        self.teacher_repo = (teacher_repo or DEFAULT_TEACHER_REPO).resolve()
        self.teacher_python = teacher_python or sys.executable
        self.teacher_max_segment_frames = int(teacher_max_segment_frames)
        self.teacher_available = self._check_teacher_available()
        if self.teacher_available:
            print(f"[relvo-server] teacher ready: {self.teacher_repo} (py={self.teacher_python})")
        else:
            print(f"[relvo-server][warn] teacher unavailable (repo={self.teacher_repo})")

        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device_str == "auto"
            else torch.device(device_str)
        )
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self.model_cfg = load_yaml(model_config)
        self.train_cfg = load_yaml(train_config)
        self.calib = load_calib_defaults(calib_path)

        profiles_raw = self.model_cfg.get("model", {}).get("resolution_profiles", {}) or {}
        self.profiles: Dict[str, Tuple[int, int]] = {
            k: (int(v[0]), int(v[1])) for k, v in profiles_raw.items() if len(v) == 2
        }
        if not self.profiles:
            self.profiles = {"fast": (196, 336), "balanced": (252, 448), "high": (280, 504)}
        self.default_profile = str(
            self.model_cfg.get("model", {}).get("default_profile", "balanced")
        )
        if self.default_profile not in self.profiles:
            self.default_profile = next(iter(self.profiles))

        print(f"[relvo-server] loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        self.ckpt_step = ckpt.get("step") if isinstance(ckpt, dict) else None
        self.ckpt_best_val = ckpt.get("best_val") if isinstance(ckpt, dict) else None
        self.ckpt_sha256_16 = sha256_prefix(ckpt_path)

        has_dino = any(k.startswith("backbone.dino_vit.") for k in state.keys())
        torch.manual_seed(0)
        self.model = build_model_from_yaml(
            self.model_cfg, self.train_cfg, skip_pretrained_load=has_dino
        )
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(
                f"[relvo-server][warn] missing={len(missing)} ({list(missing)[:5]}) "
                f"unexpected={len(unexpected)} ({list(unexpected)[:5]})"
            )
        else:
            print(f"[relvo-server] checkpoint loaded strictly (0 missing, 0 unexpected, {len(state)} keys)")
        self.missing_keys = len(missing)
        self.unexpected_keys = len(unexpected)

        self.model.to(self.device)
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

        # Warm up CUDA kernels so first request has realistic low latency
        self._warmup()

        self._lock = threading.Lock()
        self._sessions: Dict[str, StreamSession] = {}
        self._recent_ms: deque[float] = deque(maxlen=200)
        self.total_frames = 0
        self.started_at = time.time()

    def _warmup(self) -> None:
        hw = self.profiles[self.default_profile]
        dummy = torch.zeros(1, 2, 5, hw[0], hw[1], device=self.device)
        dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(
            device_type=self.device.type, enabled=self.use_bf16, dtype=dtype
        ):
            _ = self.model(dummy, run_depth=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        print(
            f"[relvo-server] warmup done on {self.device} hw={hw} "
            f"bf16={self.use_bf16} in {(time.perf_counter() - t0)*1000:.1f} ms"
        )

    def _check_teacher_available(self) -> bool:
        ckpt = self.teacher_repo / "checkpoints" / "base-streaming" / "model_weights.pt"
        cfg = self.teacher_repo / "checkpoints" / "base-streaming" / "config.json"
        if not ((self.teacher_repo / "infer.py").is_file() and ckpt.is_file() and cfg.is_file()):
            return False
        try:
            proc = subprocess.run(
                [self.teacher_python, "-c", "import lingbot_map2, flashinfer"],
                capture_output=True,
                timeout=30,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def _resolve_profile(self, profile: Optional[str]) -> Tuple[str, Tuple[int, int]]:
        name = (profile or self.default_profile).strip().lower()
        if name not in self.profiles:
            raise ValueError(f"Unknown profile {name!r}; choose from {list(self.profiles)}")
        return name, self.profiles[name]

    def _evict_sessions(self) -> None:
        now = time.time()
        expired = [k for k, s in self._sessions.items() if now - s.updated_at > SESSION_TTL_S]
        for k in expired:
            del self._sessions[k]
        while len(self._sessions) >= MAX_SESSIONS:
            oldest_key = min(self._sessions, key=lambda k: self._sessions[k].updated_at)
            del self._sessions[oldest_key]

    def health(self) -> Dict[str, Any]:
        gpu_info: Dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
        if self.device.type == "cuda" and torch.cuda.is_available():
            idx = self.device.index or 0
            gpu_info.update(
                {
                    "name": torch.cuda.get_device_name(idx),
                    "capability": list(torch.cuda.get_device_capability(idx)),
                    "memory_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024**2), 1),
                    "memory_reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024**2), 1),
                    "memory_total_mb": round(
                        torch.cuda.get_device_properties(idx).total_memory / (1024**2), 1
                    ),
                }
            )
        avg_ms = float(np.mean(self._recent_ms)) if self._recent_ms else 0.0
        return {
            "status": "ok",
            "model": self.model_cfg.get("model", {}).get("name", "relvo_e2e"),
            "params_m": round(self.param_count / 1e6, 2),
            "checkpoint": self.ckpt_path.name,
            "ckpt_sha256_16": self.ckpt_sha256_16,
            "step": self.ckpt_step,
            "best_val": self.ckpt_best_val,
            "missing_keys": self.missing_keys,
            "unexpected_keys": self.unexpected_keys,
            "device": str(self.device),
            "bf16": self.use_bf16,
            "profiles": {k: list(v) for k, v in self.profiles.items()},
            "default_profile": self.default_profile,
            "teacher_available": self.teacher_available,
            "teacher_repo": str(self.teacher_repo) if self.teacher_available else None,
            "calib": {
                "width": self.calib["width"],
                "height": self.calib["height"],
                "fx": round(self.calib["fx"], 2),
                "fy": round(self.calib["fy"], 2),
                "cx": round(self.calib["cx"], 2),
                "cy": round(self.calib["cy"], 2),
            },
            "gpu": gpu_info,
            "active_sessions": len(self._sessions),
            "frames_processed": self.total_frames,
            "avg_infer_ms": round(avg_ms, 2),
            "est_fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0,
            "uptime_s": round(time.time() - self.started_at, 1),
        }

    def reset_session(
        self,
        *,
        session_id: Optional[str] = None,
        profile: Optional[str] = None,
        scale_factor: float = 1.0,
        keyframe_gating: bool = False,
        run_depth: bool = False,
        t_base_cam: bool = False,
        fps: float = 10.0,
        intrinsics: Optional[Tuple[float, float, float, float]] = None,
    ) -> StreamSession:
        prof_name, hw = self._resolve_profile(profile)
        sid = (session_id or f"s_{secrets.token_hex(6)}").strip()
        if not SAFE_NAME_RE.match(sid):
            raise ValueError(f"Invalid session_id: {sid!r}")
        cfg = StreamingConfig(
            mode="incremental",
            hw=hw,
            use_bf16=self.use_bf16,
            run_depth=bool(run_depth),
            keyframe_gating=bool(keyframe_gating),
            scale_factor=float(scale_factor),
        )
        vo = StreamingVO(self.model, cfg, device=self.device)
        sess = StreamSession(
            session_id=sid,
            vo=vo,
            profile=prof_name,
            hw=hw,
            scale_factor=float(scale_factor),
            keyframe_gating=bool(keyframe_gating),
            run_depth=bool(run_depth),
            t_base_cam=bool(t_base_cam),
            fps=max(0.1, float(fps)),
            intrinsics_override=intrinsics,
        )
        with self._lock:
            self._evict_sessions()
            self._sessions[sid] = sess
        return sess

    def push_frame(
        self,
        session_id: str,
        image_rgb: np.ndarray,
        *,
        timestamp: Optional[float] = None,
        intrinsics: Optional[Tuple[float, float, float, float]] = None,
        profile: Optional[str] = None,
        scale_factor: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                sess = self._create_session_unlocked(
                    session_id=session_id,
                    profile=profile,
                    scale_factor=1.0 if scale_factor is None else scale_factor,
                )
            h, w = image_rgb.shape[:2]
            intr = scale_intrinsics(self.calib, w, h, intrinsics or sess.intrinsics_override)
            t0 = time.perf_counter()
            sess.vo.push(image_rgb, intr)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            poses = sess.vo.poses
            idx = len(poses) - 1
            T_cur = poses[idx].astype(np.float64)
            ts = float(timestamp) if timestamp is not None else (idx / sess.fps)
            sess.timestamps.append(ts)
            sess.updated_at = time.time()
            sess.total_infer_ms += infer_ms
            sess.frame_count += 1
            self.total_frames += 1
            self._recent_ms.append(infer_ms)

            delta_t_m = 0.0
            delta_rot_deg = 0.0
            if idx >= 1:
                T_prev = poses[idx - 1].astype(np.float64)
                dT = np.linalg.inv(T_prev) @ T_cur
                delta_t_m = float(np.linalg.norm(dT[:3, 3]))
                tr = float(np.trace(dT[:3, :3]))
                delta_rot_deg = float(np.rad2deg(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))

            q = pose_to_quat_xyzw(T_cur)
            resp: Dict[str, Any] = {
                "session_id": session_id,
                "frame_index": idx,
                "timestamp": round(ts, 6),
                "image_hw": [h, w],
                "model_hw": list(sess.hw),
                "intrinsics_used": [round(v, 3) for v in intr],
                "pose_c2w_metric": np.round(T_cur, 6).tolist(),
                "xyz_m": [round(float(v), 5) for v in T_cur[:3, 3]],
                "quat_xyzw": [round(float(v), 6) for v in q],
                "delta_t_m": round(delta_t_m, 5),
                "delta_rot_deg": round(delta_rot_deg, 4),
                "path_length_m": round(path_length(poses), 4),
                "infer_ms": round(infer_ms, 2),
                "keyframes_committed": sess.vo.keyframes_committed,
            }
            if sess.t_base_cam and self.calib["T_base_cam_inv"] is not None:
                T_base = T_cur @ self.calib["T_base_cam_inv"]
                resp["pose_base2world_metric"] = np.round(T_base, 6).tolist()
            if sess.run_depth and sess.vo.last_depth is not None:
                d = sess.vo.last_depth
                valid = d[np.isfinite(d) & (d > 0)]
                if valid.size:
                    resp["depth_stats"] = {
                        "shape": list(d.shape),
                        "min_m": round(float(valid.min()), 3),
                        "median_m": round(float(np.median(valid)), 3),
                        "max_m": round(float(valid.max()), 3),
                    }
            return resp

    def _create_session_unlocked(
        self,
        *,
        session_id: str,
        profile: Optional[str] = None,
        scale_factor: float = 1.0,
    ) -> StreamSession:
        prof_name, hw = self._resolve_profile(profile)
        self._evict_sessions()
        cfg = StreamingConfig(
            mode="incremental",
            hw=hw,
            use_bf16=self.use_bf16,
            scale_factor=float(scale_factor),
        )
        sess = StreamSession(
            session_id=session_id,
            vo=StreamingVO(self.model, cfg, device=self.device),
            profile=prof_name,
            hw=hw,
            scale_factor=float(scale_factor),
            keyframe_gating=False,
            run_depth=False,
            t_base_cam=False,
            fps=10.0,
        )
        self._sessions[session_id] = sess
        return sess

    def get_session_trajectory(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"Unknown session_id: {session_id}")
            poses = sess.vo.poses
            ts = np.asarray(sess.timestamps, dtype=np.float64)
            return {
                "session_id": session_id,
                "num_frames": len(poses),
                "path_length_m": round(path_length(poses), 4),
                "profile": sess.profile,
                "hw": list(sess.hw),
                "scale_factor": sess.scale_factor,
                "avg_infer_ms": round(sess.total_infer_ms / max(1, sess.frame_count), 2),
                "timestamps": [round(float(v), 6) for v in ts],
                "xyz_m": np.round(poses[:, :3, 3], 5).tolist() if len(poses) else [],
                "tum": to_tum(poses, ts) if len(poses) else "",
            }

    def infer_video(
        self,
        video_path: Path,
        *,
        run_name: Optional[str] = None,
        fps: float = 10.0,
        max_frames: int = 0,
        profile: Optional[str] = None,
        scale_factor: float = 1.0,
        keyframe_gating: bool = False,
        t_base_cam: bool = False,
        run_depth: bool = False,
        intrinsics: Optional[Tuple[float, float, float, float]] = None,
        intrinsics_mode: str = "auto",
        with_teacher: bool = False,
        known_distance: Optional[float] = None,
    ) -> Dict[str, Any]:
        prof_name, hw = self._resolve_profile(profile)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if src_fps <= 0 or not np.isfinite(src_fps):
            src_fps = 30.0
        target_fps = max(0.5, min(float(fps), src_fps))
        stride = max(1, int(round(src_fps / target_fps)))
        effective_fps = src_fps / stride
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (run_name or video_path.stem)).strip("_") or "video"
        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{slug}_{uuid.uuid4().hex[:6]}"
        out_dir = self.outputs_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg = StreamingConfig(
            mode="incremental",
            hw=hw,
            use_bf16=self.use_bf16,
            run_depth=bool(run_depth),
            keyframe_gating=bool(keyframe_gating),
            scale_factor=float(scale_factor),
        )

        frames_rgb: List[np.ndarray] = []
        frame_idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    if max_frames > 0 and len(frames_rgb) >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()

        if len(frames_rgb) < 2:
            raise ValueError(f"Video yielded only {len(frames_rgb)} frame(s); need >= 2 frames")

        h, w = frames_rgb[0].shape[:2]
        intrinsics_source = "calib_yaml"
        qmeta: Dict[str, Any] = {}
        if intrinsics is not None:
            intr = intrinsics
            intrinsics_source = "manual"
        elif intrinsics_mode == "auto":
            qmeta = extract_quicktime_camera_meta(video_path)
            f_eq = qmeta.get("focal_length_35mm_eq")
            if isinstance(f_eq, (int, float)) and f_eq > 0:
                f_px = float(w) * float(f_eq) / 36.0
                intr = (f_px, f_px, float(w) * 0.5, float(h) * 0.5)
                intrinsics_source = f"auto_meta:{f_eq:g}mm_eq"
            else:
                intr = scale_intrinsics(self.calib, w, h, None)
        else:
            intr = scale_intrinsics(self.calib, w, h, None)
        timestamps = np.arange(len(frames_rgb), dtype=np.float64) / effective_fps

        with self._lock:
            vo = StreamingVO(self.model, cfg, device=self.device)
            t0 = time.perf_counter()
            poses = vo.run_frames(frames_rgb, intr)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - t0
            self.total_frames += len(poses)
            if len(poses) > 0:
                per_frame_ms = (elapsed * 1000.0) / len(poses)
                self._recent_ms.append(per_frame_ms)

        plen = path_length(poses)
        infer_fps = len(poses) / max(elapsed, 1e-6)
        meta: Dict[str, Any] = {
            "run_id": run_id,
            "source_video": video_path.name,
            "src_fps": round(src_fps, 2),
            "sample_stride": stride,
            "effective_fps": round(effective_fps, 2),
            "total_src_frames": total_src_frames,
            "num_frames": len(poses),
            "duration_s": round(float(timestamps[-1]), 3),
            "image_hw": [h, w],
            "model_hw": list(hw),
            "profile": prof_name,
            "intrinsics_source": intrinsics_source,
            "intrinsics_used": [round(v, 3) for v in intr],
            "camera_meta": qmeta or None,
            "scale_factor": float(scale_factor),
            "keyframe_gating": bool(keyframe_gating),
            "keyframes_committed": vo.keyframes_committed,
            "path_length_m": round(plen, 4),
            "wall_time_s": round(elapsed, 3),
            "throughput_fps": round(infer_fps, 2),
            "avg_frame_ms": round(1000.0 / max(infer_fps, 1e-6), 2),
            "checkpoint": self.ckpt_path.name,
            "ckpt_sha256_16": self.ckpt_sha256_16,
            "ckpt_step": self.ckpt_step,
            "ckpt_best_val": self.ckpt_best_val,
            "device": str(self.device),
        }

        extras: Dict[str, np.ndarray] = {}
        artifacts: Dict[str, str] = {}
        if t_base_cam and self.calib["T_base_cam_inv"] is not None:
            base_poses = np.einsum(
                "nij,jk->nik", poses.astype(np.float64), self.calib["T_base_cam_inv"]
            ).astype(np.float32)
            extras["pose_base2world_metric"] = base_poses
            base_tum_path = out_dir / "trajectory_base.tum"
            base_tum_path.write_text(to_tum(base_poses, timestamps), encoding="utf-8")
            artifacts["base_tum"] = f"/api/outputs/{run_id}/trajectory_base.tum"
            meta["base_frame"] = "base_link"

        saved = save_trajectory(poses, out_dir, timestamps, meta=meta, extras=extras)
        for key, pstr in saved.items():
            artifacts[key] = f"/api/outputs/{run_id}/{Path(pstr).name}"

        model_plot_path = out_dir / "model_odometry.png"
        render_trajectory_png(poses, model_plot_path, title=slug)
        artifacts["model_plot"] = f"/api/outputs/{run_id}/model_odometry.png"
        primary_plot = model_plot_path

        teacher_compare: Optional[Dict[str, Any]] = None
        teacher_error: Optional[str] = None
        if with_teacher:
            if not self.teacher_available:
                teacher_error = f"Teacher unavailable (repo={self.teacher_repo})"
            else:
                work_dir = out_dir / "_teacher_tmp"
                frames_dir = work_dir / "frames"
                try:
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    for fi, rgb in enumerate(frames_rgb, start=1):
                        cv2.imwrite(
                            str(frames_dir / f"{fi:06d}.jpg"),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 95],
                        )
                    # Serialize GPU access with student model inference
                    with self._lock:
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        t_poses, t_meta = run_teacher_pipeline(
                            frames_dir,
                            num_frames=len(frames_rgb),
                            teacher_repo=self.teacher_repo,
                            teacher_python=self.teacher_python,
                            work_dir=work_dir,
                            fps=effective_fps,
                            known_distance=known_distance,
                            max_segment_frames=self.teacher_max_segment_frames,
                        )
                    t_ts = timestamps[: len(t_poses)]
                    np.savez_compressed(
                        out_dir / "teacher_trajectory.npz",
                        pose_c2w_metric=t_poses.astype(np.float32),
                        timestamps=t_ts.astype(np.float64),
                    )
                    (out_dir / "teacher_trajectory.tum").write_text(
                        to_tum(t_poses, t_ts), encoding="utf-8"
                    )
                    cmp_png = out_dir / "teacher_vs_model.png"
                    cmp_stats = render_teacher_vs_model_png(
                        poses,
                        t_poses,
                        cmp_png,
                        title=slug,
                        scale_calibrated=bool(t_meta.get("teacher_scale_valid")),
                    )
                    teacher_compare = {**t_meta, **cmp_stats}
                    (out_dir / "teacher_vs_model.json").write_text(
                        json.dumps(teacher_compare, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    artifacts["teacher_plot"] = f"/api/outputs/{run_id}/teacher_vs_model.png"
                    artifacts["teacher_tum"] = f"/api/outputs/{run_id}/teacher_trajectory.tum"
                    artifacts["teacher_npz"] = f"/api/outputs/{run_id}/teacher_trajectory.npz"
                    artifacts["teacher_json"] = f"/api/outputs/{run_id}/teacher_vs_model.json"
                    primary_plot = cmp_png
                except Exception as exc:
                    teacher_error = f"{type(exc).__name__}: {exc}"
                    print(f"[relvo-server][warn] teacher failed for {run_id}: {teacher_error}", flush=True)
                finally:
                    shutil.rmtree(work_dir, ignore_errors=True)

        # Keep trajectory.png pointing to the primary figure for consistent list/download links
        shutil.copy2(primary_plot, out_dir / "trajectory.png")
        artifacts["plot"] = f"/api/outputs/{run_id}/{primary_plot.name}"
        if teacher_compare is not None:
            meta["teacher_compare"] = teacher_compare
            (out_dir / "trajectory_summary.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if teacher_error is not None:
            meta["teacher_error"] = teacher_error

        # Downsample trajectory points for lightweight JSON response preview
        step = max(1, len(poses) // 500)
        preview_idx = list(range(0, len(poses), step))
        if preview_idx[-1] != len(poses) - 1:
            preview_idx.append(len(poses) - 1)

        return {
            **meta,
            "artifacts": artifacts,
            "preview_xyz_m": np.round(poses[preview_idx, :3, 3], 4).tolist(),
            "start_xyz_m": np.round(poses[0, :3, 3], 4).tolist(),
            "end_xyz_m": np.round(poses[-1, :3, 3], 4).tolist(),
        }

    @staticmethod
    def _build_artifacts_map(run_id: str, files: List[str]) -> Dict[str, str]:
        fset = set(files)
        mapping = [
            ("plot", "teacher_vs_model.png" if "teacher_vs_model.png" in fset else "trajectory.png"),
            ("teacher_plot", "teacher_vs_model.png"),
            ("model_plot", "model_odometry.png"),
            ("tum", "trajectory.tum"),
            ("teacher_tum", "teacher_trajectory.tum"),
            ("teacher_npz", "teacher_trajectory.npz"),
            ("teacher_json", "teacher_vs_model.json"),
            ("base_tum", "trajectory_base.tum"),
            ("csv", "trajectory.csv"),
            ("npz", "trajectory.npz"),
            ("json", "trajectory_summary.json"),
        ]
        out: Dict[str, str] = {}
        for key, fname in mapping:
            if fname in fset:
                out[key] = f"/api/outputs/{run_id}/{fname}"
        return out

    def get_output_detail(self, run_id: str) -> Dict[str, Any]:
        if not SAFE_NAME_RE.match(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        out_root = self.outputs_root.resolve()
        d = (out_root / run_id).resolve()
        if out_root not in d.parents or not d.is_dir():
            raise FileNotFoundError(f"Run not found: {run_id}")
        summary: Dict[str, Any] = {}
        summary_path = d / "trajectory_summary.json"
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        if "teacher_compare" not in summary:
            cmp_path = d / "teacher_vs_model.json"
            if cmp_path.is_file():
                try:
                    summary["teacher_compare"] = json.loads(cmp_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
        files = sorted(f.name for f in d.iterdir() if f.is_file() and f.suffix in ALLOWED_ARTIFACT_EXTS)
        artifacts = self._build_artifacts_map(run_id, files)
        return {
            **summary,
            "run_id": run_id,
            "files": files,
            "artifacts": artifacts,
            "plot_url": artifacts.get("plot"),
        }

    def delete_output(self, run_id: str) -> Dict[str, Any]:
        if not SAFE_NAME_RE.match(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        out_root = self.outputs_root.resolve()
        d = (out_root / run_id).resolve()
        if d.parent != out_root or not d.is_dir() or d.is_symlink():
            raise FileNotFoundError(f"Run not found: {run_id}")
        shutil.rmtree(d)
        return {"status": "deleted", "run_id": run_id}

    def list_outputs(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.outputs_root.is_dir():
            return []
        rows: List[Dict[str, Any]] = []
        dirs = sorted(
            (d for d in self.outputs_root.iterdir() if d.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for d in dirs[:limit]:
            summary_path = d / "trajectory_summary.json"
            summary = {}
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            files = sorted(f.name for f in d.iterdir() if f.is_file() and f.suffix in ALLOWED_ARTIFACT_EXTS)
            artifacts = self._build_artifacts_map(d.name, files)
            rows.append(
                {
                    "run_id": d.name,
                    "path_length_m": summary.get("path_length_m"),
                    "num_frames": summary.get("num_frames"),
                    "throughput_fps": summary.get("throughput_fps"),
                    "source_video": summary.get("source_video"),
                    "profile": summary.get("profile"),
                    "files": files,
                    "plot_url": artifacts.get("plot"),
                }
            )
        return rows


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RelVO-E2E 视觉里程计服务</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --ok: #22c55e; --err: #ef4444; --btn: #2563eb;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1480px; width: 96%; margin: 0 auto; padding: 20px 24px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 20px; }
  .badge { font-size: 12px; padding: 5px 10px; border-radius: 999px; background: #0b2942; border: 1px solid #0284c7; color: #7dd3fc; }
  .badge.ok { background: #052e16; border-color: #16a34a; color: #86efac; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h2 { margin: 0 0 12px; font-size: 15px; color: #f1f5f9; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input, select { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 13px; }
  .row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }
  .row2 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px; }
  .checks { display: flex; gap: 16px; margin-top: 12px; font-size: 13px; }
  .checks input { width: auto; margin-right: 6px; }
  button { margin-top: 14px; padding: 10px 16px; border: 0; border-radius: 8px; background: var(--btn); color: #fff; font-weight: 600; cursor: pointer; font-size: 13px; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }
  .stat { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 15px; font-weight: 600; margin-top: 2px; }
  #plot { width: 100%; max-height: 460px; object-fit: contain; border-radius: 8px; background: #0f172a; border: 1px solid var(--border); display: none; cursor: zoom-in; }
  @media (min-width: 861px) {
    .grid-main, .grid-bottom { align-items: stretch; }
    .preview-card, .runs-card { display: flex; flex-direction: column; min-height: 0; }
    .preview-stage { position: relative; flex: 1 1 auto; min-height: 220px; margin-top: 8px; }
    .preview-stage #plot { position: absolute; inset: 0; width: 100%; height: 100%; max-height: none; object-fit: contain; }
    .runs-stage { position: relative; flex: 1 1 auto; min-height: 180px; }
    .runs-stage .table-scroll { position: absolute; inset: 0; max-height: none; height: 100%; }
  }
  .links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .links a { font-size: 12px; color: #7dd3fc; text-decoration: none; border: 1px solid #0284c7; padding: 4px 10px; border-radius: 6px; }
  pre { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow-x: auto; font-size: 12px; color: #cbd5e1; margin: 8px 0 0; }
  #status { margin-top: 10px; font-size: 13px; color: var(--muted); }
  .err { color: #fca5a5 !important; }
  .table-scroll { max-height: 240px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th { color: var(--muted); font-weight: 500; background: #0f172a; position: sticky; top: 0; z-index: 1; }
  tbody tr.run-row { cursor: pointer; transition: background 0.12s; }
  tbody tr.run-row:hover { background: rgba(56, 189, 248, 0.10); }
  tbody tr.run-row.active { background: rgba(37, 99, 235, 0.24); }
  a.small, button.link-btn { color: #7dd3fc; text-decoration: none; background: none; border: 0; padding: 0; margin: 0 6px 0 0; font-size: 12px; font-weight: 500; cursor: pointer; }
  button.link-btn.danger { color: #f87171; }
  button.link-btn:hover, a.small:hover { text-decoration: underline; }
  .modal-mask { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.82); display: none; align-items: center; justify-content: center; z-index: 999; padding: 20px; }
  .modal-mask.open { display: flex; }
  .modal-box { background: var(--card); border: 1px solid var(--border); border-radius: 12px; max-width: 96vw; max-height: 92vh; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5); }
  .modal-head { display: flex; justify-content: space-between; align-items: center; padding: 10px 16px; border-bottom: 1px solid var(--border); gap: 16px; }
  .modal-title { font-size: 13px; font-weight: 600; color: #f1f5f9; }
  .modal-close { margin: 0; padding: 4px 10px; background: #334155; color: #f1f5f9; border-radius: 6px; font-size: 14px; }
  .modal-body { padding: 12px; overflow: auto; text-align: center; background: #0f172a; }
  .modal-body img { max-width: 100%; max-height: 78vh; border-radius: 6px; }
  .modal-foot { padding: 8px 16px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted); gap: 12px; }
  .modal-foot a { color: #7dd3fc; text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>RelVO-E2E 纯单目米制视觉里程计服务</h1>
      <div style="font-size:12px;color:#94a3b8;margin-top:4px;">升级版 LingBot-Mono-VO · 权重 relvo_step30000_infer.pt · 实时流式 &amp; 视频推理</div>
    </div>
    <div id="health-badge" class="badge">连接中...</div>
  </header>

  <div class="stats" id="health-stats">
    <div class="stat"><div class="k">GPU / 设备</div><div class="v" id="st-gpu">-</div></div>
    <div class="stat"><div class="k">权重步数 / best_val</div><div class="v" id="st-ckpt">-</div></div>
    <div class="stat"><div class="k">显存占用</div><div class="v" id="st-vram">-</div></div>
    <div class="stat"><div class="k">平均帧耗时 / FPS</div><div class="v" id="st-lat">-</div></div>
  </div>

  <div class="grid grid-main">
    <div class="card">
      <h2>1. 视频一键推理</h2>
      <form id="video-form">
        <label>上传视频文件 (.mp4 / .mov / .avi / .mkv)</label>
        <input type="file" id="video-file" accept="video/*" required>
        <div id="meta-hint" style="margin-top:6px;font-size:12px;color:#7dd3fc;min-height:16px;"></div>
        <div class="row">
          <div>
            <label>分辨率档位</label>
            <select id="profile">
              <option value="fast">fast (336×196)</option>
              <option value="balanced" selected>balanced (448×252)</option>
              <option value="high">high (504×280)</option>
            </select>
          </div>
          <div>
            <label>采样 FPS</label>
            <input type="number" id="fps" value="10" step="0.5" min="0.5" max="60">
          </div>
          <div>
            <label>最多帧数 (0=全部)</label>
            <input type="number" id="max-frames" value="0" min="0" max="10000">
          </div>
        </div>
        <div class="row" style="grid-template-columns: 1fr 1fr 2fr;">
          <div><label>scale_factor</label><input type="number" id="scale-factor" value="1.0" step="0.01" min="0.05" max="20"></div>
          <div><label>已知路程 m (教师可选)</label><input type="number" id="known-dist" step="0.1" min="0" placeholder="留空自动对齐"></div>
          <div>
            <label>内参来源</label>
            <select id="intr-mode">
              <option value="auto" selected>自动（优先读视频元数据，否则用 calib）</option>
              <option value="calib">使用当前 camera_calib.yaml</option>
              <option value="manual">手动填写</option>
            </select>
          </div>
        </div>
        <div class="row2">
          <div><label>fx (可选覆盖)</label><input type="number" id="fx" step="0.1" placeholder="自动"></div>
          <div><label>fy (可选覆盖)</label><input type="number" id="fy" step="0.1" placeholder="自动"></div>
          <div style="grid-column: span 2;"><label>cx,cy (可选覆盖)</label><input type="text" id="cxcy" placeholder="如 960,540（留空自动）"></div>
        </div>
        <div class="checks" style="flex-wrap:wrap;">
          <label><input type="checkbox" id="with-teacher" checked> <b>同时出教师模型对比图 (LingBot-Map 2.0)</b></label>
          <label><input type="checkbox" id="t-base-cam" checked> 输出 base_link 轨迹</label>
          <label><input type="checkbox" id="kf-gate"> 静止关键帧冻结</label>
        </div>
        <button type="submit" id="run-btn">开始 GPU 推理</button>
      </form>
      <div id="status"></div>
    </div>

    <div class="card preview-card">
      <h2>2. 推理结果预览</h2>
      <div id="res-summary" style="font-size:13px;color:#94a3b8;">上传视频后这里显示轨迹图、米制里程长度与下载链接。</div>
      <div class="preview-stage"><img id="plot" alt="trajectory plot" title="点击放大查看"></div>
      <div style="font-size:11px;color:#94a3b8;margin-top:6px;">Top View X-Z：水平俯视轨迹（从上往下看，X 向右、Z 向前；蓝实线=模型，橙虚线=教师，绿圆点=起点，方块=终点）。</div>
      <div class="links" id="res-links"></div>
    </div>
  </div>

  <div class="grid grid-bottom" style="margin-top:16px;">
    <div class="card runs-card">
      <h2>3. 最近推理记录</h2>
      <div class="runs-stage">
        <div class="table-scroll">
          <table>
            <thead><tr><th>Run ID</th><th>视频</th><th>帧数</th><th>里程(m)</th><th>FPS</th><th>操作</th></tr></thead>
            <tbody id="runs-body"></tbody>
          </table>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>4. API 调用示例</h2>
      <pre>curl http://192.168.1.101:8765/health

# 重置流式会话
curl -X POST http://192.168.1.101:8765/api/stream/reset \
  -H "Content-Type: application/json" \
  -d '{"session_id":"dog1","profile":"balanced","scale_factor":1.0}'

# 推送单帧图片 (返回 6-DoF 米制 C2W 位姿)
curl -X POST "http://192.168.1.101:8765/api/stream/frame?session_id=dog1" \
  -F "image=@frame_0001.jpg"

# 上传视频并获取完整轨迹
curl -X POST http://192.168.1.101:8765/api/infer/video \
  -F "video=@test.mp4" -F "fps=10" -F "profile=balanced"</pre>
    </div>
  </div>
</div>

<div id="img-modal" class="modal-mask" role="dialog" aria-modal="true">
  <div class="modal-box">
    <div class="modal-head">
      <div id="modal-title" class="modal-title">轨迹预览</div>
      <button type="button" id="modal-close" class="modal-close">✕</button>
    </div>
    <div class="modal-body"><img id="modal-img" alt="trajectory preview"></div>
    <div class="modal-foot">
      <span>Top View X-Z：水平俯视轨迹（X 向右、Z 向前）</span>
      <a id="modal-dl" href="#" download>下载原图 PNG</a>
    </div>
  </div>
</div>

<script>
let serverCalib = null;
let currentRunId = null;

const ARTIFACT_LABELS = {
  plot: '主图 PNG',
  teacher_plot: '教师vs模型 PNG',
  model_plot: '纯模型 PNG',
  tum: 'model TUM',
  teacher_tum: 'teacher TUM',
  teacher_npz: 'teacher NPZ',
  teacher_json: '对比指标 JSON',
  base_tum: 'base_link TUM',
  csv: 'CSV',
  npz: 'NPZ',
  json: 'Summary JSON',
};

function renderPreview(data) {
  currentRunId = data.run_id || null;
  const intrStr = Array.isArray(data.intrinsics_used)
    ? `fx=${data.intrinsics_used[0]}, fy=${data.intrinsics_used[1]}, cx=${data.intrinsics_used[2]}, cy=${data.intrinsics_used[3]}`
    : '';
  let teacherHtml = '';
  if (data.teacher_compare) {
    const tc = data.teacher_compare;
    const scaledLen = tc.teacher_scaled_length_m != null
      ? Number(tc.teacher_scaled_length_m).toFixed(1)
      : (tc.teacher_raw_length * tc.sim3_scale_teacher_to_model).toFixed(1);
    const modeText = tc.scale_calibrated
      ? `SE(3) ATE=${tc.rmse_m}m, scale_err=${tc.scale_error_pct}%`
      : `教师未定标(无尺度 raw=${tc.teacher_raw_length})，Sim(3) 对齐 ×${tc.sim3_scale_teacher_to_model} (≈${scaledLen}m), RMSE=${tc.rmse_m}m (${tc.rmse_pct_of_model_len}%)`;
    teacherHtml = `<br><span style="font-size:12px;color:#fcd34d;">教师对比 (${tc.teacher_segments}段, ${tc.teacher_wall_time_s}s): ${modeText} | RPE_rot=${tc.rpe_rot_deg}°</span>`;
  } else if (data.teacher_error) {
    teacherHtml = `<br><span style="font-size:12px;color:#fca5a5;">教师推理未完成（已保留模型结果）: ${data.teacher_error}</span>`;
  }
  const metaParts = [
    `Run: <b>${formatRunId(data.run_id)}</b>`,
    data.source_video ? `视频: <b>${data.source_video}</b>` : '',
    data.num_frames != null ? `${data.num_frames} 帧` : '',
    data.path_length_m != null ? `模型里程 <b>${data.path_length_m} m</b>` : '',
    data.throughput_fps != null ? `<b>${data.throughput_fps} fps</b>` : '',
  ].filter(Boolean).join(' · ');
  const intrLine = data.intrinsics_source
    ? `<br><span style="font-size:12px;color:#94a3b8;">内参来源: ${data.intrinsics_source}${intrStr ? ` (${intrStr})` : ''}</span>`
    : '';
  document.getElementById('res-summary').innerHTML = `${metaParts}${intrLine}${teacherHtml}`;

  const artifacts = data.artifacts || {};
  const img = document.getElementById('plot');
  const plotUrl = artifacts.plot || data.plot_url;
  if (plotUrl) {
    img.src = plotUrl + (plotUrl.includes('?') ? '&' : '?') + 't=' + Date.now();
    img.style.display = 'block';
  } else {
    img.removeAttribute('src');
    img.style.display = 'none';
  }
  document.getElementById('res-links').innerHTML = Object.entries(artifacts)
    .map(([k, u]) => `<a href="${u}" target="_blank">${ARTIFACT_LABELS[k] || k}</a>`).join('');
  document.querySelectorAll('#runs-body tr.run-row').forEach(tr => {
    tr.classList.toggle('active', tr.dataset.runId === currentRunId);
  });
}

async function selectRun(runId) {
  try {
    const r = await fetch(`/api/outputs/${encodeURIComponent(runId)}`);
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    renderPreview(data);
  } catch (err) {
    const st = document.getElementById('status');
    st.className = 'err';
    st.textContent = '加载记录失败: ' + err.message;
  }
}

async function deleteRun(runId) {
  const shortId = formatRunId(runId);
  if (!confirm(`确认删除记录 ${shortId} 及其所有生成文件吗？此操作不可恢复。`)) return;
  const st = document.getElementById('status');
  try {
    const r = await fetch(`/api/outputs/${encodeURIComponent(runId)}`, { method: 'DELETE' });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    if (currentRunId === runId) {
      currentRunId = null;
      document.getElementById('res-summary').textContent = '上传视频后这里显示轨迹图、米制里程长度与下载链接。';
      const img = document.getElementById('plot');
      img.removeAttribute('src');
      img.style.display = 'none';
      document.getElementById('res-links').innerHTML = '';
    }
    st.className = '';
    st.textContent = `已删除记录 ${shortId} 及其所有文件。`;
    await refreshRuns();
  } catch (err) {
    st.className = 'err';
    st.textContent = '删除失败: ' + err.message;
  }
}

function openImgModal(url, title) {
  const mask = document.getElementById('img-modal');
  document.getElementById('modal-title').textContent = title || '轨迹预览';
  document.getElementById('modal-img').src = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
  document.getElementById('modal-dl').href = url;
  mask.classList.add('open');
}

function closeImgModal() {
  document.getElementById('img-modal').classList.remove('open');
}

document.getElementById('modal-close').addEventListener('click', closeImgModal);
document.getElementById('img-modal').addEventListener('click', (e) => {
  if (e.target.id === 'img-modal') closeImgModal();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeImgModal();
});
document.getElementById('plot').addEventListener('click', function () {
  if (this.src) openImgModal(this.src.split('?')[0], '当前推理结果');
});

function formatRunId(id) {
  return String(id || '').replace(/_[0-9a-f]{6}$/i, '');
}

async function refreshHealth() {
  try {
    const r = await fetch('/health');
    const h = await r.json();
    serverCalib = h.calib || null;
    const b = document.getElementById('health-badge');
    b.textContent = h.teacher_available
      ? `ONLINE · ${h.model} (${h.params_m}M) + teacher`
      : `ONLINE · ${h.model} (${h.params_m}M)`;
    b.className = 'badge ok';
    const wt = document.getElementById('with-teacher');
    if (wt && h.teacher_available === false) {
      wt.checked = false;
      wt.disabled = true;
      wt.parentElement.title = '服务器当前环境未检测到 LingBot-Map 2.0 教师';
    }
    document.getElementById('st-gpu').textContent = h.gpu?.name || h.device;
    document.getElementById('st-ckpt').textContent = `step ${h.step} / ${Number(h.best_val).toFixed(4)}`;
    document.getElementById('st-vram').textContent = h.gpu?.memory_allocated_mb != null
      ? `${h.gpu.memory_allocated_mb} / ${h.gpu.memory_total_mb} MB` : 'CPU';
    document.getElementById('st-lat').textContent = h.avg_infer_ms > 0
      ? `${h.avg_infer_ms} ms / ${h.est_fps} fps` : '待推理';
  } catch (e) {
    document.getElementById('health-badge').textContent = 'OFFLINE';
  }
}

async function refreshRuns() {
  try {
    const r = await fetch('/api/outputs');
    const d = await r.json();
    const tb = document.getElementById('runs-body');
    tb.innerHTML = (d.runs || []).map(x => {
      const shortId = formatRunId(x.run_id);
      const safeId = String(x.run_id).replace(/'/g, '');
      const activeCls = x.run_id === currentRunId ? ' active' : '';
      return `
      <tr class="run-row${activeCls}" data-run-id="${safeId}" onclick="selectRun('${safeId}')" title="点击在上方「2. 推理结果预览」中查看">
        <td title="${x.run_id}">${shortId}</td>
        <td>${x.source_video || '-'}</td>
        <td>${x.num_frames ?? '-'}</td>
        <td>${x.path_length_m != null ? Number(x.path_length_m).toFixed(2) : '-'}</td>
        <td>${x.throughput_fps != null ? Number(x.throughput_fps).toFixed(1) : '-'}</td>
        <td><button type="button" class="link-btn danger" onclick="event.stopPropagation();deleteRun('${safeId}')">删除</button></td>
      </tr>`;
    }).join('') || '<tr><td colspan="6" style="color:#94a3b8;">暂无记录</td></tr>';
  } catch (e) {}
}

function findBytes(u8, pat, start = 0) {
  outer: for (let i = start; i <= u8.length - pat.length; i++) {
    for (let j = 0; j < pat.length; j++) {
      if (u8[i + j] !== pat[j]) continue outer;
    }
    return i;
  }
  return -1;
}

function readU32BE(u8, off) {
  return ((u8[off] << 24) | (u8[off + 1] << 16) | (u8[off + 2] << 8) | u8[off + 3]) >>> 0;
}

async function parseQuickTimeMetaFromFile(file) {
  const slices = [];
  const headEnd = Math.min(file.size, 2 * 1024 * 1024);
  slices.push(new Uint8Array(await file.slice(0, headEnd).arrayBuffer()));
  if (file.size > headEnd) {
    const tailStart = Math.max(0, file.size - 4 * 1024 * 1024);
    slices.push(new Uint8Array(await file.slice(tailStart, file.size).arrayBuffer()));
  }
  const td = new TextDecoder('utf-8');
  const keysPat = new Uint8Array([0x6b, 0x65, 0x79, 0x73]); // 'keys'
  const ilstPat = new Uint8Array([0x69, 0x6c, 0x73, 0x74]); // 'ilst'
  const dataPat = new Uint8Array([0x64, 0x61, 0x74, 0x61]); // 'data'
  const out = {};

  for (const buf of slices) {
    let sp = 0;
    while (true) {
      const kp = findBytes(buf, keysPat, sp);
      if (kp === -1 || kp < 4) break;
      sp = kp + 4;
      const ksize = readU32BE(buf, kp - 4);
      if (ksize < 16 || kp - 4 + ksize > buf.length) continue;
      const kEnd = kp - 4 + ksize;
      const cnt = readU32BE(buf, kp + 8);
      if (cnt === 0 || cnt > 512) continue;
      const keys = [];
      let off = kp + 12;
      let ok = true;
      for (let i = 0; i < cnt; i++) {
        if (off + 8 > kEnd) { ok = false; break; }
        const ks = readU32BE(buf, off);
        if (ks < 8 || off + ks > kEnd) { ok = false; break; }
        keys.push(td.decode(buf.subarray(off + 8, off + ks)));
        off += ks;
      }
      if (!ok) continue;
      const ip = findBytes(buf, ilstPat, kEnd);
      if (ip === -1 || ip < 4) continue;
      const isize = readU32BE(buf, ip - 4);
      if (isize < 8 || ip - 4 + isize > buf.length) continue;
      const iEnd = ip - 4 + isize;
      let ioff = ip + 4;
      while (ioff + 8 <= iEnd) {
        const esize = readU32BE(buf, ioff);
        const eidx = readU32BE(buf, ioff + 4);
        if (esize < 8 || ioff + esize > iEnd) break;
        if (eidx >= 1 && eidx <= keys.length) {
          const kname = keys[eidx - 1];
          const eEnd = ioff + esize;
          const dp = findBytes(buf, dataPat, ioff + 8);
          if (dp !== -1 && dp >= 4 && dp + 12 <= eEnd) {
            const dsize = readU32BE(buf, dp - 4);
            const vEnd = Math.min(eEnd, dp - 4 + dsize);
            const val = td.decode(buf.subarray(dp + 12, vEnd)).trim();
            if (kname === 'com.apple.quicktime.camera.focal_length.35mm_equivalent') {
              const num = parseFloat(val);
              if (Number.isFinite(num) && num >= 5 && num <= 300) out.focal_length_35mm_eq = num;
            } else if (kname === 'com.apple.quicktime.camera.lens_model' && val) {
              out.lens_model = val;
            }
          }
        }
        ioff += esize;
      }
    }
  }
  return out;
}

function readVideoResolution(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const v = document.createElement('video');
    v.preload = 'metadata';
    const done = (res) => {
      URL.revokeObjectURL(url);
      resolve(res);
    };
    v.onloadedmetadata = () => done({ width: v.videoWidth || 0, height: v.videoHeight || 0, duration: v.duration || 0 });
    v.onerror = () => done({ width: 0, height: 0, duration: 0 });
    v.src = url;
  });
}

document.getElementById('video-file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  const hint = document.getElementById('meta-hint');
  if (!file) { hint.textContent = ''; return; }
  hint.style.color = '#94a3b8';
  hint.textContent = '正在读取视频分辨率与焦距元数据...';
  const [res, meta] = await Promise.all([readVideoResolution(file), parseQuickTimeMetaFromFile(file)]);
  const w = res.width;
  const h = res.height;
  if (!w || !h) {
    hint.style.color = '#fca5a5';
    hint.textContent = '无法在浏览器读取视频分辨率，将在开始推理时由后端自动识别。';
    return;
  }
  const mode = document.getElementById('intr-mode').value;
  if (mode === 'calib' && serverCalib) {
    const fx = +(serverCalib.fx * w / serverCalib.width).toFixed(1);
    const fy = +(serverCalib.fy * h / serverCalib.height).toFixed(1);
    const cx = +(serverCalib.cx * w / serverCalib.width).toFixed(1);
    const cy = +(serverCalib.cy * h / serverCalib.height).toFixed(1);
    document.getElementById('fx').value = fx;
    document.getElementById('fy').value = fy;
    document.getElementById('cxcy').value = `${cx},${cy}`;
    hint.style.color = '#7dd3fc';
    hint.textContent = `已按 camera_calib.yaml 缩放到 ${w}×${h} 并填入：fx=${fx}, fy=${fy}, cx=${cx}, cy=${cy}`;
    return;
  }
  if (meta.focal_length_35mm_eq) {
    const fpx = +(w * meta.focal_length_35mm_eq / 36.0).toFixed(1);
    const cx = +(w * 0.5).toFixed(1);
    const cy = +(h * 0.5).toFixed(1);
    document.getElementById('fx').value = fpx;
    document.getElementById('fy').value = fpx;
    document.getElementById('cxcy').value = `${cx},${cy}`;
    hint.style.color = '#86efac';
    const lens = meta.lens_model ? `${meta.lens_model} · ` : '';
    hint.textContent = `已自动填入：${w}×${h} | ${lens}${meta.focal_length_35mm_eq}mm 等效 → fx=${fpx}, fy=${fpx}, cx=${cx}, cy=${cy}`;
  } else if (serverCalib) {
    const fx = +(serverCalib.fx * w / serverCalib.width).toFixed(1);
    const fy = +(serverCalib.fy * h / serverCalib.height).toFixed(1);
    const cx = +(serverCalib.cx * w / serverCalib.width).toFixed(1);
    const cy = +(serverCalib.cy * h / serverCalib.height).toFixed(1);
    document.getElementById('fx').value = fx;
    document.getElementById('fy').value = fy;
    document.getElementById('cxcy').value = `${cx},${cy}`;
    hint.style.color = '#fcd34d';
    hint.textContent = `该视频无焦距元数据，已按 camera_calib.yaml (${serverCalib.width}×${serverCalib.height}) 缩放填入：${w}×${h} → fx=${fx}, fy=${fy}, cx=${cx}, cy=${cy}`;
  } else {
    hint.style.color = '#fcd34d';
    hint.textContent = `已读取分辨率 ${w}×${h}，无焦距元数据，推理时将使用默认 calib。`;
  }
});

document.getElementById('intr-mode').addEventListener('change', () => {
  const fileInput = document.getElementById('video-file');
  if (fileInput.files[0]) fileInput.dispatchEvent(new Event('change'));
});

document.getElementById('video-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = document.getElementById('video-file').files[0];
  if (!file) return;
  const btn = document.getElementById('run-btn');
  const st = document.getElementById('status');
  btn.disabled = true;
  st.className = '';
  const withTeacher = document.getElementById('with-teacher').checked;
  st.textContent = withTeacher
    ? `正在上传并执行「模型 + 教师对比」推理 ${file.name}（教师耗时约 30~180 秒，请勿关闭页面）...`
    : `正在上传并推理 ${file.name} ...`;
  try {
    const fd = new FormData();
    fd.append('video', file);
    fd.append('profile', document.getElementById('profile').value);
    fd.append('fps', document.getElementById('fps').value);
    fd.append('max_frames', document.getElementById('max-frames').value);
    fd.append('scale_factor', document.getElementById('scale-factor').value);
    fd.append('intrinsics_mode', document.getElementById('intr-mode').value);
    fd.append('with_teacher', withTeacher ? '1' : '0');
    const kd = document.getElementById('known-dist').value.trim();
    if (kd && parseFloat(kd) > 0) fd.append('known_distance', kd);
    fd.append('t_base_cam', document.getElementById('t-base-cam').checked ? '1' : '0');
    fd.append('keyframe_gating', document.getElementById('kf-gate').checked ? '1' : '0');
    const fx = document.getElementById('fx').value.trim();
    const fy = document.getElementById('fy').value.trim();
    const cxcy = document.getElementById('cxcy').value.trim();
    if (fx && fy) {
      fd.append('fx', fx);
      fd.append('fy', fy);
      if (cxcy.includes(',')) {
        const [cx, cy] = cxcy.split(',').map(s => s.trim());
        fd.append('cx', cx); fd.append('cy', cy);
      }
    }
    const r = await fetch('/api/infer/video', { method: 'POST', body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    st.textContent = `完成！${data.num_frames} 帧，模型耗时 ${data.wall_time_s}s (${data.throughput_fps} fps)，累计里程 ${data.path_length_m} m` + (data.teacher_compare ? ` | 教师耗时 ${data.teacher_compare.teacher_wall_time_s}s` : '');
    renderPreview(data);
    refreshHealth();
    refreshRuns();
  } catch (err) {
    st.className = 'err';
    st.textContent = '推理失败: ' + err.message;
  } finally {
    btn.disabled = false;
  }
});

refreshHealth();
refreshRuns();
setInterval(refreshHealth, 10000);
</script>
</body>
</html>
"""


def _parse_intrinsics_from_mapping(d: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    if d.get("fx") and d.get("fy"):
        fx = float(d["fx"])
        fy = float(d["fy"])
        cx = float(d["cx"]) if d.get("cx") not in (None, "") else 0.0
        cy = float(d["cy"]) if d.get("cy") not in (None, "") else 0.0
        return (fx, fy, cx, cy)
    return None


def _as_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def make_handler(engine: RelVOEngine):
    outputs_res = engine.outputs_root.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _json(self, code: int, payload: Any) -> None:
            self._send(
                code,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _read_body(self, limit: int) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length < 0 or length > limit:
                raise ValueError(f"Request body too large ({length} > {limit})")
            return self.rfile.read(length) if length > 0 else b""

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = {k: v[0] for k, v in parse_qs(parsed.query).items()}

            if path in ("/", "/index.html"):
                self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/health":
                self._json(200, engine.health())
                return
            if path == "/api/outputs":
                self._json(200, {"runs": engine.list_outputs()})
                return
            if path == "/api/stream/trajectory":
                sid = qs.get("session_id", "default")
                try:
                    self._json(200, engine.get_session_trajectory(sid))
                except KeyError as exc:
                    self._json(404, {"error": str(exc)})
                return
            if path.startswith("/api/outputs/"):
                parts = [p for p in path[len("/api/outputs/") :].split("/") if p]
                if len(parts) == 1:
                    try:
                        self._json(200, engine.get_output_detail(parts[0]))
                    except ValueError as exc:
                        self._json(400, {"error": str(exc)})
                    except FileNotFoundError as exc:
                        self._json(404, {"error": str(exc)})
                    return
                if len(parts) != 2 or not all(SAFE_NAME_RE.match(p) for p in parts):
                    self._json(400, {"error": "Invalid artifact path"})
                    return
                target = (outputs_res / parts[0] / parts[1]).resolve()
                if outputs_res not in target.parents or not target.is_file():
                    self._json(404, {"error": "Artifact not found"})
                    return
                if target.suffix.lower() not in ALLOWED_ARTIFACT_EXTS:
                    self._json(403, {"error": "Forbidden file type"})
                    return
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                self._send(200, target.read_bytes(), ctype)
                return
            self._json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            ctype = (self.headers.get("Content-Type") or "").lower()

            try:
                if path == "/api/stream/reset":
                    raw = self._read_body(MAX_JSON_BODY)
                    data = json.loads(raw.decode("utf-8")) if raw else {}
                    intr = _parse_intrinsics_from_mapping(data)
                    sess = engine.reset_session(
                        session_id=data.get("session_id") or qs.get("session_id") or "default",
                        profile=data.get("profile"),
                        scale_factor=float(data.get("scale_factor", engine.calib["scale_factor"])),
                        keyframe_gating=_as_bool(data.get("keyframe_gating"), False),
                        run_depth=_as_bool(data.get("run_depth"), False),
                        t_base_cam=_as_bool(data.get("t_base_cam"), False),
                        fps=float(data.get("fps", 10.0)),
                        intrinsics=intr,
                    )
                    self._json(
                        200,
                        {
                            "status": "reset",
                            "session_id": sess.session_id,
                            "profile": sess.profile,
                            "hw": list(sess.hw),
                            "scale_factor": sess.scale_factor,
                            "keyframe_gating": sess.keyframe_gating,
                            "run_depth": sess.run_depth,
                            "t_base_cam": sess.t_base_cam,
                        },
                    )
                    return

                if path == "/api/stream/frame":
                    sid = qs.get("session_id", "default")
                    timestamp: Optional[float] = float(qs["timestamp"]) if "timestamp" in qs else None
                    intr = _parse_intrinsics_from_mapping(qs)
                    profile = qs.get("profile")
                    scale_factor = float(qs["scale_factor"]) if "scale_factor" in qs else None

                    if "multipart/form-data" in ctype:
                        raw = self._read_body(MAX_JSON_BODY)
                        fields, files = parse_multipart_form(self.headers.get("Content-Type", ""), raw)
                        file_entry = files.get("image") or files.get("file")
                        if file_entry is None:
                            raise ValueError("Multipart upload must include 'image' or 'file'")
                        rgb = decode_image_rgb(file_entry[1])
                        sid = fields.get("session_id") or sid
                        if fields.get("timestamp"):
                            timestamp = float(fields["timestamp"])
                        intr = _parse_intrinsics_from_mapping(fields) or intr
                        profile = fields.get("profile") or profile
                        if fields.get("scale_factor"):
                            scale_factor = float(fields["scale_factor"])
                    elif "application/json" in ctype:
                        raw = self._read_body(MAX_JSON_BODY)
                        data = json.loads(raw.decode("utf-8"))
                        b64 = data.get("image_b64") or data.get("image")
                        if not b64:
                            raise ValueError("JSON payload must include 'image_b64'")
                        if "," in b64 and b64.strip().startswith("data:"):
                            b64 = b64.split(",", 1)[1]
                        rgb = decode_image_rgb(base64.b64decode(b64))
                        sid = data.get("session_id") or sid
                        if data.get("timestamp") is not None:
                            timestamp = float(data["timestamp"])
                        intr = _parse_intrinsics_from_mapping(data) or intr
                        profile = data.get("profile") or profile
                        if data.get("scale_factor") is not None:
                            scale_factor = float(data["scale_factor"])
                    else:
                        raw = self._read_body(MAX_JSON_BODY)
                        rgb = decode_image_rgb(raw)

                    resp = engine.push_frame(
                        sid,
                        rgb,
                        timestamp=timestamp,
                        intrinsics=intr,
                        profile=profile,
                        scale_factor=scale_factor,
                    )
                    self._json(200, resp)
                    return

                if path == "/api/infer/video":
                    tmp_path: Optional[Path] = None
                    try:
                        if "application/json" in ctype:
                            raw = self._read_body(MAX_JSON_BODY)
                            data = json.loads(raw.decode("utf-8"))
                            vpath_str = data.get("video_path")
                            if not vpath_str:
                                raise ValueError("JSON payload must include 'video_path'")
                            video_path = Path(vpath_str)
                            if not video_path.is_absolute():
                                video_path = (REPO_ROOT / video_path).resolve()
                            if not video_path.is_file():
                                raise ValueError(f"Video file not found: {video_path}")
                            res = engine.infer_video(
                                video_path,
                                run_name=data.get("run_name"),
                                fps=float(data.get("fps", 10.0)),
                                max_frames=int(data.get("max_frames", 0)),
                                profile=data.get("profile"),
                                scale_factor=float(data.get("scale_factor", engine.calib["scale_factor"])),
                                keyframe_gating=_as_bool(data.get("keyframe_gating"), False),
                                t_base_cam=_as_bool(data.get("t_base_cam"), False),
                                run_depth=_as_bool(data.get("run_depth"), False),
                                intrinsics=_parse_intrinsics_from_mapping(data),
                                intrinsics_mode=str(data.get("intrinsics_mode") or "auto").strip().lower(),
                                with_teacher=_as_bool(data.get("with_teacher"), True),
                                known_distance=(
                                    float(data["known_distance"])
                                    if data.get("known_distance") not in (None, "", 0, "0")
                                    else None
                                ),
                            )
                        elif "multipart/form-data" in ctype:
                            raw = self._read_body(MAX_VIDEO_BODY)
                            fields, files = parse_multipart_form(self.headers.get("Content-Type", ""), raw)
                            ventry = files.get("video") or files.get("file")
                            if ventry is None:
                                raise ValueError("Multipart upload must include 'video' or 'file'")
                            orig_name, vbytes = ventry
                            suffix = Path(orig_name or "upload.mp4").suffix.lower()
                            if suffix not in ALLOWED_VIDEO_EXTS:
                                suffix = ".mp4"
                            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                                tf.write(vbytes)
                                tmp_path = Path(tf.name)
                            kd_raw = fields.get("known_distance", "").strip()
                            res = engine.infer_video(
                                tmp_path,
                                run_name=fields.get("run_name") or Path(orig_name or "upload").stem,
                                fps=float(fields.get("fps") or 10.0),
                                max_frames=int(fields.get("max_frames") or 0),
                                profile=fields.get("profile") or None,
                                scale_factor=float(fields.get("scale_factor") or engine.calib["scale_factor"]),
                                keyframe_gating=_as_bool(fields.get("keyframe_gating"), False),
                                t_base_cam=_as_bool(fields.get("t_base_cam"), False),
                                run_depth=_as_bool(fields.get("run_depth"), False),
                                intrinsics=_parse_intrinsics_from_mapping(fields),
                                intrinsics_mode=str(fields.get("intrinsics_mode") or "auto").strip().lower(),
                                with_teacher=_as_bool(fields.get("with_teacher"), True),
                                known_distance=(float(kd_raw) if kd_raw and float(kd_raw) > 0 else None),
                            )
                        else:
                            raise ValueError("Use multipart/form-data or application/json")
                        self._json(200, res)
                    finally:
                        if tmp_path is not None:
                            tmp_path.unlink(missing_ok=True)
                    return

                self._json(404, {"error": f"Not found: {path}"})
            except Exception as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/outputs/"):
                parts = [p for p in path[len("/api/outputs/") :].split("/") if p]
                if len(parts) == 1:
                    try:
                        self._json(200, engine.delete_output(parts[0]))
                    except ValueError as exc:
                        self._json(400, {"error": str(exc)})
                    except FileNotFoundError as exc:
                        self._json(404, {"error": str(exc)})
                    return
                self._json(400, {"error": "Invalid run_id"})
                return
            self._json(404, {"error": f"Not found: {path}"})

    return Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RelVO-E2E HTTP inference server & Web Console.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs" / "model_relvo_e2e.yaml")
    p.add_argument("--train-config", type=Path, default=REPO_ROOT / "configs" / "train_relvo_a100.yaml")
    p.add_argument("--ckpt", type=Path, default=REPO_ROOT / "weights" / "relvo_step30000_infer.pt")
    p.add_argument("--calib", type=Path, default=REPO_ROOT / "configs" / "camera_calib.yaml")
    p.add_argument("--outputs-root", type=Path, default=REPO_ROOT / "outputs" / "odom")
    p.add_argument("--teacher-repo", type=Path, default=DEFAULT_TEACHER_REPO)
    p.add_argument("--teacher-python", default=None)
    p.add_argument(
        "--teacher-max-segment-frames",
        type=int,
        default=TEACHER_MAX_SEGMENT_FRAMES,
        help="0 = single whole stream under Uniform320 (recommended); >0 = split & stitch fallback",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    engine = RelVOEngine(
        model_config=args.model_config,
        train_config=args.train_config,
        ckpt_path=args.ckpt,
        calib_path=args.calib,
        outputs_root=args.outputs_root,
        device_str=args.device,
        use_bf16=not args.no_bf16,
        teacher_repo=args.teacher_repo,
        teacher_python=args.teacher_python,
        teacher_max_segment_frames=args.teacher_max_segment_frames,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[relvo-server] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[relvo-server] shutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
