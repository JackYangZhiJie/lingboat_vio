#!/usr/bin/env python3
"""Human-readable visual report builder for ``check_teacher_vs_dataset_gt.py``.

Single responsibility: convert comparison results (``reports`` + per-frame rows)
into a clean, easy-to-browse bundle::

    <out-dir>/
      index.html              # 一页式可视化报告（双击即看，内嵌 Base64 图表）
      SUMMARY.md              # 简洁 Markdown 摘要（适合 VS Code / Git）
      charts/*.png            # 3 张高清诊断图（轨迹 / 时间轴 / 分段与 CDF）
      data/per_frame_compact.csv  # 14 列精简逐帧表（Excel 友好，带异常标签）

Can be called from ``check_teacher_vs_dataset_gt.py --report-dir`` or run
standalone on existing JSON + CSV files (no raw dataset required)::

    python scripts/dataset/validate/report_teacher_vs_gt.py \
        --json scripts/reports/data/report.json \
        --csv scripts/reports/data/per_frame_full.csv \
        --out-dir scripts/reports
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

COLOR_GT, COLOR_TEACHER = "#1f2937", "#2563eb"
COLOR_PASS, COLOR_WARN, COLOR_FAIL = "#059669", "#d97706", "#dc2626"
COLOR_ROT, COLOR_ROT_SIM3 = "#7c3aed", "#f97316"

_CJK_PREFERRED = (
    "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
    "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "PingFang SC", "Hiragino Sans GB",
    "SimHei", "DengXian", "Droid Sans Fallback", "Noto Sans CJK JP", "SimSun",
)
_CJK_PROBE = tuple(ord(c) for c in "轨迹误差朝向速度")
_CHART_TEXT = {
    "zh": {
        "gt": "数据集 GT 真值", "start": "起点", "end": "终点", "max_pos": "位置最差", "max_rot": "朝向最差",
        "cbar": "位置误差 (m)", "xy_title": "俯视轨迹对比（GT 坐标系 X–Y，颜色=位置误差）",
        "z_gt": "GT 高程 Z", "z_ta": "教师对齐 Z", "z_title": "高程 Z 随时间变化（Z RMSE={v:.3f} m）",
        "t_label": "时间 t (s)", "sup": "{seq}  |  [{st}]  尺度 ×{sc:.3f} · ATE={ate:.3f}m ({pct:.2f}%) · 朝向均值={rot:.2f}°",
        "pos_lbl": "位置误差 (m)", "rmse": "RMSE 均方根误差 {v:.3f} m", "p95": "P95 95%分位 {v:.3f} m",
        "pos_peak": "最差 #{f} ({v:.2f} m)", "pos_title": "逐帧位置误差（Sim(3) 对齐后）",
        "rot_lbl": "朝向误差 (°)", "r_ori": "R_ori 误差 (均值 {v:.2f}°)", "r_pos": "单一 R_pos 误差 (均值 {v:.2f}°)",
        "thr": "门槛 {v:.1f}°", "rot_title": "逐帧朝向误差（超门槛 {cnt}/{n} 帧 = {pct:.1f}%）",
        "sp_lbl": "速度 (m/s)", "sp_gt": "GT 速度 (均值 {v:.2f} m/s)", "sp_ta": "教师速度 (均值 {v:.2f} m/s)",
        "sp_peak": "偏差最大 #{f}（GT={g:.2f} / 教师={t:.2f} m/s）", "sp_title": "逐帧速度对比（路径膨胀 {inf:+.1f}%{ct}）",
        "ideal": "理想值 1.0×", "seg_title": "分段路径长度比（抖动诊断）", "seg_x": "GT 帧区间", "seg_y": "教师/GT 路径长度比",
        "med_m": "中位 {v:.2f} m", "med_d": "中位 {v:.2f}°", "cdf_y": "累积占比 (%)",
        "dcdf_title": "位置误差 CDF", "rcdf_title": "朝向误差 CDF",
    },
    "en": {
        "gt": "Dataset GT", "start": "Start", "end": "End", "max_pos": "Max Pos", "max_rot": "Max Rot",
        "cbar": "Pos Error (m)", "xy_title": "Top-Down Trajectory (GT Frame X-Y, Color = Pos Error)",
        "z_gt": "GT Elevation Z", "z_ta": "Teacher Z (aligned)", "z_title": "Elevation Z vs Time (Z RMSE={v:.3f} m)",
        "t_label": "Time t (s)", "sup": "{seq}  |  [{st}]  Scale x{sc:.3f} · ATE={ate:.3f}m ({pct:.2f}%) · Mean Rot={rot:.2f}°",
        "pos_lbl": "Pos Error (m)", "rmse": "RMSE (RMS) {v:.3f} m", "p95": "P95 (95th pct) {v:.3f} m",
        "pos_peak": "Max #{f} ({v:.2f} m)", "pos_title": "Per-Frame Position Error (after Sim(3))",
        "rot_lbl": "Rot Error (deg)", "r_ori": "R_ori error (mean {v:.2f}°)", "r_pos": "Single R_pos (mean {v:.2f}°)",
        "thr": "Limit {v:.1f}°", "rot_title": "Per-Frame Orientation Error (over limit {cnt}/{n} = {pct:.1f}%)",
        "sp_lbl": "Speed (m/s)", "sp_gt": "GT speed (mean {v:.2f} m/s)", "sp_ta": "Teacher speed (mean {v:.2f} m/s)",
        "sp_peak": "Max diff #{f} (GT={g:.2f} / T={t:.2f} m/s)", "sp_title": "Per-Frame Speed (Length {inf:+.1f}%{ct})",
        "ideal": "Ideal 1.0x", "seg_title": "Segment Length Ratio (Jitter Check)", "seg_x": "GT Frame Range", "seg_y": "Teacher / GT Ratio",
        "med_m": "Median {v:.2f} m", "med_d": "Median {v:.2f}°", "cdf_y": "Cumulative (%)",
        "dcdf_title": "Position Error CDF", "rcdf_title": "Orientation Error CDF",
    },
}

COMPACT_CSV_HEADER = [
    "gt_frame", "t_s", "dist_err_m", "rot_err_deg",
    "gt_speed_mps", "teacher_speed_mps", "dspeed_mps",
    "gt_x_m", "gt_y_m", "gt_z_m", "dx_m", "dy_m", "dz_m", "note",
]

_CSS = """
:root{--bg:#f1f5f9;--card:#fff;--text:#0f172a;--muted:#64748b;--border:#e2e8f0;
--pass:#059669;--pass-bg:#ecfdf5;--warn:#d97706;--warn-bg:#fffbeb;
--fail:#dc2626;--fail-bg:#fef2f2;--blue:#2563eb;--blue-bg:#eff6ff}
*{box-sizing:border-box}
body{margin:0;padding:24px 16px 52px;font-family:-apple-system,"Microsoft YaHei","PingFang SC","Segoe UI",sans-serif;background:var(--bg);color:var(--text);line-height:1.55}
.wrap{max-width:1220px;margin:0 auto}
.banner{border-radius:14px;padding:18px 24px;color:#fff;margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
.banner-pass{background:linear-gradient(135deg,#047857,#10b981)}
.banner-fail{background:linear-gradient(135deg,#b91c1c,#ef4444)}
.banner-skip{background:linear-gradient(135deg,#475569,#64748b)}
.banner h1{margin:0;font-size:21px}.banner p{margin:3px 0 0;opacity:.92;font-size:13px}
.banner-stat{background:rgba(255,255,255,.18);padding:7px 14px;border-radius:10px;font-weight:600;font-size:13.5px}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px 22px;margin-bottom:18px}
.seq-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;border-bottom:1px solid var(--border);padding-bottom:10px;margin-bottom:16px}
.seq-head h2{margin:0;font-size:17.5px;word-break:break-all}.muted{color:var(--muted);font-size:12.6px;margin:4px 0 0}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-family:ui-monospace,Consolas,monospace;font-size:.92em}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700;white-space:nowrap}
.b-pass{background:var(--pass-bg);color:var(--pass);border:1px solid #a7f3d0}
.b-warn{background:var(--warn-bg);color:var(--warn);border:1px solid #fde68a}
.b-fail{background:var(--fail-bg);color:var(--fail);border:1px solid #fecaca}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:10px;margin-bottom:16px}
.kpi{border:1px solid var(--border);border-left:4px solid #94a3b8;border-radius:10px;padding:10px 13px;background:#f8fafc}
.kpi-pass{border-left-color:var(--pass)}.kpi-warn{border-left-color:var(--warn);background:#fffdf5}.kpi-fail{border-left-color:var(--fail);background:#fff7f7}
.kpi-l{font-size:12px;color:var(--muted);font-weight:600}.kpi-v{font-size:19px;font-weight:700;margin:2px 0}.kpi-s{font-size:11.6px;color:var(--muted)}
.diag{border:1px solid var(--border);border-radius:10px;padding:12px 16px;margin-bottom:18px;background:#fafafa}
.diag h3{margin:0 0 8px;font-size:14px}.diag ul{list-style:none;padding:0;margin:0;display:grid;gap:7px}
.d-item{border-radius:8px;padding:8px 11px;font-size:12.8px;display:flex;flex-direction:column;gap:2px}
.d-warn{background:var(--warn-bg);border-left:4px solid var(--warn)}.d-fail{background:var(--fail-bg);border-left:4px solid var(--fail)}
.d-info{background:var(--blue-bg);border-left:4px solid var(--blue)}.d-ok{background:var(--pass-bg);border-left:4px solid var(--pass)}
.chart{margin:0 0 14px;border:1px solid var(--border);border-radius:10px;padding:10px 12px;background:#fff}
.chart figcaption{font-size:12.8px;color:#334155;margin-bottom:6px}.chart img{width:100%;height:auto;display:block;border-radius:5px}
.tw{overflow-x:auto;border:1px solid var(--border);border-radius:10px;margin:8px 0 16px}
h3{font-size:14px;margin:16px 0 6px}
table{width:100%;border-collapse:collapse;font-size:12.4px}
th,td{padding:7px 9px;text-align:left;border-bottom:1px solid var(--border);white-space:nowrap}
th{background:#f1f5f9;font-weight:700;color:#334155}tr:last-child td{border-bottom:none}tbody tr:hover{background:#f8fafc}
.tag{display:inline-block;padding:2px 7px;border-radius:6px;background:#eef2ff;color:#3730a3;font-size:11.5px;font-weight:600}
details{margin-top:12px;border:1px solid var(--border);border-radius:10px;padding:9px 12px;background:#f8fafc}
summary{cursor:pointer;font-weight:600;font-size:13px}.files{margin:6px 0 0;padding-left:18px;font-size:13px}
.files a{color:var(--blue);text-decoration:none}.files a:hover{text-decoration:underline}
""".strip()


def export_stem(seq_id: str, all_seq_ids: set[str] | None = None) -> str:
    """Clean filename stem without duplicating ``_teacher_teacher``."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(seq_id or "run"))
    if safe.endswith("_teacher") and len(safe) > len("_teacher"):
        stripped = safe[: -len("_teacher")]
        if all_seq_ids is None or stripped not in all_seq_ids:
            return stripped
    return safe


def _f(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _i(val: Any, default: int = -1) -> int:
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _vec_col(frames: list[dict[str, Any]], list_key: str, scalar_keys: tuple[str, ...]) -> np.ndarray:
    """Read an [N, K] array from either nested JSON dicts or flat CSV rows."""
    return np.array(
        [
            row[list_key]
            if isinstance(row.get(list_key), (list, tuple))
            else [_f(row.get(k)) for k in scalar_keys]
            for row in frames
        ],
        dtype=np.float64,
    )


def _offline_sim3_rot_err(
    tr_xyz: np.ndarray, gt_xyz: np.ndarray, tr_q: np.ndarray, gt_q: np.ndarray
) -> tuple[float, np.ndarray] | tuple[None, None]:
    """Fallback used only in offline CSV mode when ``rotation_error_sim3_deg`` is absent."""
    try:
        teacher_dir = str(Path(__file__).resolve().parent.parent / "teacher")
        if teacher_dir not in sys.path:
            sys.path.insert(0, teacher_dir)
        from stitch_trajectories import umeyama_sim3

        def _q2r(q: np.ndarray) -> np.ndarray:
            n = np.where(np.linalg.norm(q, axis=-1, keepdims=True) > 1e-12, np.linalg.norm(q, axis=-1, keepdims=True), 1.0)
            x, y, z, w = (q / n).T
            return np.stack([
                np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
            ], -2)

        def _ang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            d = np.einsum("nji,njk->nik", a, b)
            skew = 0.5 * np.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]], -1)
            return np.degrees(np.arctan2(np.linalg.norm(skew, axis=-1), 0.5 * (np.einsum("nii->n", d) - 1.0)))

        _, R_pos, _ = umeyama_sim3(tr_xyz, gt_xyz)
        R_gt, R_tr = _q2r(gt_q), _q2r(tr_q)
        u, _, vt = np.linalg.svd(np.einsum("nij,nkj->ik", R_gt, R_tr))
        fix = np.diag([1.0, 1.0, -1.0 if np.linalg.det(u @ vt) < 0 else 1.0])
        R_ori = u @ fix @ vt
        return float(_ang(R_pos[None], R_ori[None])[0]), _ang(np.einsum("ij,njk->nik", R_pos, R_tr), R_gt)
    except Exception:
        return None, None


def _analyze(run: dict[str, Any], frames: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(frames)
    if n == 0:
        return {"has_frames": False}

    gt_frame = np.array([_i(r.get("gt_frame", r.get("local_frame", i))) for i, r in enumerate(frames)])
    t_s = np.array([_f(r.get("gt_t_s")) for r in frames])
    gt_xyz = _vec_col(frames, "gt_xyz_m", ("gt_x_m", "gt_y_m", "gt_z_m"))
    ta_xyz = _vec_col(frames, "teacher_aligned_xyz_m", ("teacher_aligned_x_m", "teacher_aligned_y_m", "teacher_aligned_z_m"))
    gt_sp = np.array([_f(r.get("gt_speed_mps")) for r in frames])
    ta_sp = np.array([_f(r.get("teacher_aligned_speed_mps")) for r in frames])
    dist_err = np.array([_f(r.get("distance_error_m")) for r in frames])
    rot_err = np.array([_f(r.get("rotation_error_deg")) for r in frames])
    resid, dspeed = ta_xyz - gt_xyz, ta_sp - gt_sp

    # Prefer precomputed values from check_teacher_vs_dataset_gt.py; fallback for old CSVs.
    r_div = run.get("rot_sim3_vs_ori_deg")
    rot_err_sim3 = (
        np.array([_f(r.get("rotation_error_sim3_deg")) for r in frames])
        if "rotation_error_sim3_deg" in frames[0]
        else None
    )
    if (r_div is None or rot_err_sim3 is None) and n >= 3:
        tr_xyz = _vec_col(frames, "teacher_raw_xyz", ("teacher_raw_x", "teacher_raw_y", "teacher_raw_z"))
        gt_q = _vec_col(frames, "gt_quat_xyzw", ("gt_qx", "gt_qy", "gt_qz", "gt_qw"))
        tr_q = _vec_col(frames, "teacher_raw_quat_xyzw", ("teacher_raw_qx", "teacher_raw_qy", "teacher_raw_qz", "teacher_raw_qw"))
        fb_div, fb_err = _offline_sim3_rot_err(tr_xyz, gt_xyz, tr_q, gt_q)
        r_div = fb_div if r_div is None else r_div
        rot_err_sim3 = fb_err if rot_err_sim3 is None else rot_err_sim3

    thr = run.get("thresholds") or {}
    max_ate_ratio, max_rot_deg = _f(thr.get("max_ate_ratio"), 0.05), _f(thr.get("max_rot_deg"), 5.0)
    gt_steps = np.linalg.norm(np.diff(gt_xyz, axis=0), axis=-1) if n > 1 else np.zeros(0)
    ta_steps = np.linalg.norm(np.diff(ta_xyz, axis=0), axis=-1) if n > 1 else np.zeros(0)
    gt_len, ta_len = float(gt_steps.sum()), float(ta_steps.sum())
    len_ratio = ta_len / max(gt_len, 1e-9)
    len_inf_pct = (len_ratio - 1.0) * 100.0

    stat_mask = np.zeros(n, dtype=bool)
    if n > 1:
        stat_mask[1:] = gt_steps < 0.01
    stat_count = int(stat_mask.sum())
    stat_mean_sp = float(ta_sp[stat_mask].mean()) if stat_count else 0.0
    stat_max_sp = float(ta_sp[stat_mask].max()) if stat_count else 0.0
    rot_over = int(np.sum(rot_err > max_rot_deg))
    rot_over_pct = rot_over * 100.0 / n
    sp_over = int(np.sum(np.abs(dspeed) > 1.0))

    # Time-window segmentation (up to 10 windows)
    n_segs = max(1, min(10, n // 20 if n >= 40 else (4 if n >= 8 else 1)))
    edges = np.linspace(0, n, n_segs + 1).round().astype(int)
    segments = []
    for k in range(n_segs):
        lo, hi = int(edges[k]), int(edges[k + 1])
        if hi <= lo:
            continue
        sg = float(gt_steps[lo : max(lo, hi - 1)].sum()) if hi - lo > 1 else 0.0
        st = float(ta_steps[lo : max(lo, hi - 1)].sum()) if hi - lo > 1 else 0.0
        ratio = st / sg if sg > 0.2 else None
        rm = float(rot_err[lo:hi].mean())
        flag = "FAIL" if rm > max_rot_deg or (ratio is not None and ratio > 1.5) else (
            "WARN" if rm > max_rot_deg * 0.7 or (ratio is not None and ratio > 1.2) else "OK"
        )
        segments.append({
            "seg": k + 1, "lo": int(gt_frame[lo]), "hi": int(gt_frame[hi - 1]),
            "t0": float(t_s[lo]), "t1": float(t_s[hi - 1]),
            "gt_len": sg, "ta_len": st, "ratio": ratio,
            "dist_mean": float(dist_err[lo:hi].mean()), "dist_max": float(dist_err[lo:hi].max()),
            "rot_mean": rm, "rot_max": float(rot_err[lo:hi].max()),
            "sp_rmse": float(np.sqrt(np.mean(dspeed[lo:hi] ** 2))), "flag": flag,
        })

    i_dmax, i_rmax, i_smax = int(np.argmax(dist_err)), int(np.argmax(rot_err)), int(np.argmax(np.abs(dspeed)))
    key_tags: dict[int, list[str]] = {}
    for pos, tag in (
        (0, "起点"), (n // 4, "25%"), (n // 2, "中点"), ((3 * n) // 4, "75%"), (n - 1, "终点"),
        (i_dmax, "位置最差"), (i_rmax, "朝向最差"), (i_smax, "速度最差"),
    ):
        key_tags.setdefault(pos, []).append(tag)
    key_frames = [
        {
            "gt_frame": int(gt_frame[p]), "t_s": float(t_s[p]), "tags": " / ".join(key_tags[p]),
            "gt_xyz": gt_xyz[p].tolist(), "ta_xyz": ta_xyz[p].tolist(),
            "dist": float(dist_err[p]), "rot": float(rot_err[p]),
            "gt_sp": float(gt_sp[p]), "ta_sp": float(ta_sp[p]),
        }
        for p in sorted(key_tags)
    ]

    # Top-5 separated peaks per metric
    worst_rows = []
    for kind, vals in (("位置误差", dist_err), ("朝向误差", rot_err), ("速度误差", np.abs(dspeed))):
        picked: list[int] = []
        for idx in np.argsort(-vals):
            if all(abs(int(idx) - p) >= 10 for p in picked):
                picked.append(int(idx))
            if len(picked) >= 5:
                break
        for rk, p in enumerate(picked, 1):
            worst_rows.append({
                "kind": kind, "rank": rk, "gt_frame": int(gt_frame[p]), "t_s": float(t_s[p]),
                "dist": float(dist_err[p]), "rot": float(rot_err[p]),
                "gt_sp": float(gt_sp[p]), "ta_sp": float(ta_sp[p]), "dsp": float(dspeed[p]),
            })

    # Plain-Chinese automatic diagnosis
    warnings: list[tuple[str, str, str]] = []
    if len_inf_pct > 5.0:
        warnings.append((
            "warn" if len_inf_pct < 20 else "fail",
            f"轨迹长度虚高 {len_inf_pct:+.1f}%（存在逐帧高频抖动）",
            f"对齐后教师路径 {ta_len:.2f} m vs GT {gt_len:.2f} m（{len_ratio:.3f}×），起终点位移却基本一致。",
        ))
    if stat_count > 0 and stat_mean_sp > 0.3:
        warnings.append((
            "warn",
            f"静止/低速帧抖动明显（{stat_count} 帧静止时教师均值 {stat_mean_sp:.2f} m/s）",
            f"峰值 {stat_max_sp:.2f} m/s；速度最差第 {int(gt_frame[i_smax])} 帧（GT {gt_sp[i_smax]:.2f} vs 教师 {ta_sp[i_smax]:.2f} m/s），噪声被尺度 ×{_f(run.get('scale'), 1):.1f} 放大。",
        ))
    if rot_over > 0:
        warnings.append((
            "warn" if rot_over_pct < 15 else "fail",
            f"{rot_over}/{n} 帧（{rot_over_pct:.1f}%）朝向误差超过 {max_rot_deg:.1f}° 门槛",
            f"最差第 {int(gt_frame[i_rmax])} 帧达到 {float(rot_err[i_rmax]):.2f}°。",
        ))
    if isinstance(r_div, (int, float)) and r_div > 1.0 and rot_err_sim3 is not None:
        warnings.append((
            "warn",
            f"使用两套旋转对齐（R_pos 与 R_ori 相差 {r_div:.2f}°）",
            f"统一使用单一 Sim(3) 的 R_pos 时，朝向平均 {float(rot_err_sim3.mean()):.2f}°（最大 {float(rot_err_sim3.max()):.2f}°）。",
        ))
    if sp_over > 0 and sp_over * 100.0 / n > 10.0:
        warnings.append((
            "info",
            f"{sp_over}/{n} 帧（{sp_over*100/n:.1f}%）速度偏差超过 1.0 m/s",
            "速度仅作诊断（不参与 PASS/FAIL）；如用于速度监督，建议先做轻量平滑。",
        ))
    w_rot = max(segments, key=lambda s: s["rot_mean"])
    w_len = max((s for s in segments if s["ratio"] is not None), key=lambda s: s["ratio"], default=None)
    if w_rot["rot_mean"] > max_rot_deg * 0.7:
        extra = f"；第 {w_len['seg']} 段（帧 {w_len['lo']}–{w_len['hi']}）里程膨胀最明显（{w_len['ratio']:.2f}×）。" if w_len else "。"
        warnings.append((
            "info",
            f"重点关注第 {w_rot['seg']} 段（GT 帧 {w_rot['lo']}–{w_rot['hi']}）",
            f"平均朝向误差最高（{w_rot['rot_mean']:.2f}°，峰值 {w_rot['rot_max']:.2f}°）{extra}",
        ))

    return {
        "has_frames": True, "n": n, "gt_frame": gt_frame, "t_s": t_s,
        "gt_xyz": gt_xyz, "ta_xyz": ta_xyz, "resid": resid,
        "gt_sp": gt_sp, "ta_sp": ta_sp, "dspeed": dspeed,
        "dist_err": dist_err, "rot_err": rot_err, "rot_err_sim3": rot_err_sim3,
        "r_div": float(r_div) if isinstance(r_div, (int, float)) else None,
        "gt_len": gt_len, "ta_len": ta_len, "len_ratio": len_ratio, "len_inf_pct": len_inf_pct,
        "stat_count": stat_count, "stat_mean_sp": stat_mean_sp, "rot_over": rot_over, "rot_over_pct": rot_over_pct,
        "dist_p50": float(np.percentile(dist_err, 50)), "dist_p95": float(np.percentile(dist_err, 95)),
        "rot_p50": float(np.percentile(rot_err, 50)),
        "max_ate_ratio": max_ate_ratio, "max_rot_deg": max_rot_deg,
        "i_dmax": i_dmax, "i_rmax": i_rmax, "i_smax": i_smax,
        "segments": segments, "key_frames": key_frames, "worst_rows": worst_rows, "warnings": warnings,
    }


def _annotate_peak(ax: Any, x: float, y: float, text: str, frac: float) -> None:
    ax.scatter([x], [y], color=COLOR_FAIL, s=46, zorder=5)
    ax.annotate(
        text, xy=(x, y), xytext=(14 if frac < 0.72 else -145, 6), textcoords="offset points",
        fontsize=8.1, color=COLOR_FAIL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fecaca", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=COLOR_FAIL, lw=0.9),
    )


def _has_cjk_glyphs(font_path: str) -> bool:
    """Return True iff the font file truly contains our CJK chart glyphs."""
    try:
        from matplotlib.ft2font import FT2Font

        cmap = FT2Font(font_path).get_charmap()
        return all(cp in cmap for cp in _CJK_PROBE)
    except Exception:
        return False


def _resolve_chart_font(chart_lang: str = "auto") -> tuple[str | None, str]:
    """Pick a glyph-verified CJK font name, or fall back to English (no tofu boxes)."""
    if chart_lang == "en":
        return None, "en"
    by_name: dict[str, str] = {}
    for entry in fm.fontManager.ttflist:
        by_name.setdefault(entry.name, entry.fname)
    for name in _CJK_PREFERRED:
        fp = by_name.get(name)
        if fp and _has_cjk_glyphs(fp):
            return name, "zh"
    # Scan any other installed font (e.g. custom Linux CJK packs)
    for name, fp in by_name.items():
        if _has_cjk_glyphs(fp):
            return name, "zh"
    if chart_lang == "zh":
        print("[warn] 未检测到可用中文字体，为避免图表乱码已自动改用英文标注（Linux 可执行: sudo apt install fonts-noto-cjk）")
    else:
        print("[info] 未检测到可用中文字体，诊断图自动改用英文标注（如需中文图可安装 fonts-noto-cjk）")
    return None, "en"


def _plot_charts(
    seq_id: str,
    run: dict[str, Any],
    an: dict[str, Any],
    charts_dir: Path,
    stem: str,
    *,
    chart_lang: str = "auto",
) -> list[tuple[str, str, Path]]:
    if not HAS_MPL or not an.get("has_frames") or an["n"] < 2:
        return []
    gt_xyz, ta_xyz, gf, ts = an["gt_xyz"], an["ta_xyz"], an["gt_frame"], an["t_s"]
    de, re_, re_s3 = an["dist_err"], an["rot_err"], an["rot_err_sim3"]
    if not (np.all(np.isfinite(gt_xyz)) and np.all(np.isfinite(ta_xyz)) and np.all(np.isfinite(de)) and np.all(np.isfinite(re_))):
        return []
    cjk_font, lang = _resolve_chart_font(chart_lang)
    tx = _CHART_TEXT[lang]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [cjk_font, "DejaVu Sans"] if cjk_font else ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#cbd5e1", "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.7,
        "axes.titlesize": 11.0, "axes.titleweight": "bold", "axes.labelsize": 9.4, "legend.fontsize": 8.5,
        "savefig.dpi": 150,
    })
    charts_dir.mkdir(parents=True, exist_ok=True)
    id_, ir_, is_ = an["i_dmax"], an["i_rmax"], an["i_smax"]
    status = str(run.get("status", "PASS"))
    out: list[tuple[str, str, Path]] = []

    # 1. Trajectory overview + Z profile
    p1 = charts_dir / f"{stem}_01_trajectory.png"
    fig = plt.figure(figsize=(12.4, 5.0))
    gs = GridSpec(1, 2, width_ratios=[1.55, 1.0], wspace=0.22)
    ax, az = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], color=COLOR_GT, lw=2.2, alpha=0.85, label=tx["gt"], zorder=2)
    pts = ta_xyz[:, :2].reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="RdYlGn_r", norm=Normalize(0, max(float(de.max()), 0.5)), lw=2.0, zorder=3)
    lc.set_array(de[:-1])
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, fraction=0.038, pad=0.02).set_label(tx["cbar"])
    ax.scatter(gt_xyz[0, 0], gt_xyz[0, 1], s=70, c="#10b981", edgecolors="white", lw=1.3, zorder=5, label=f"{tx['start']} (#{gf[0]})")
    ax.scatter(gt_xyz[-1, 0], gt_xyz[-1, 1], s=70, c="#6366f1", marker="s", edgecolors="white", lw=1.3, zorder=5, label=f"{tx['end']} (#{gf[-1]})")
    ax.scatter(ta_xyz[id_, 0], ta_xyz[id_, 1], s=90, c=COLOR_FAIL, marker="X", edgecolors="white", lw=1.1, zorder=6, label=f"{tx['max_pos']} (#{gf[id_]}, {de[id_]:.2f}m)")
    ax.scatter(ta_xyz[ir_, 0], ta_xyz[ir_, 1], s=80, c=COLOR_WARN, marker="^", edgecolors="white", lw=1.1, zorder=6, label=f"{tx['max_rot']} (#{gf[ir_]}, {re_[ir_]:.1f}°)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(x=0.06, y=0.14)
    ax.set(title=tx["xy_title"], xlabel="X (m)", ylabel="Y (m)")
    ax.legend(loc="best", fontsize=7.9, ncol=2)
    az.plot(ts, gt_xyz[:, 2], color=COLOR_GT, lw=1.6, label=tx["z_gt"])
    az.plot(ts, ta_xyz[:, 2], color=COLOR_TEACHER, lw=1.3, alpha=0.85, label=tx["z_ta"])
    az.set(title=tx["z_title"].format(v=float(np.sqrt(np.mean(an["resid"][:, 2] ** 2)))), xlabel=tx["t_label"], ylabel="Z (m)")
    az.legend(loc="best")
    fig.suptitle(
        tx["sup"].format(seq=seq_id, st=status, sc=_f(run.get("scale"), 1), ate=_f(run.get("ate_sim3_rmse_m")), pct=_f(run.get("ate_ratio")) * 100, rot=float(re_.mean())),
        fontsize=11.6, fontweight="bold", color=COLOR_PASS if status == "PASS" else COLOR_FAIL, y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.13)
    fig.savefig(p1)
    plt.close(fig)
    out.append(("轨迹对比与高程", "GT 轨迹（黑）vs 教师对齐轨迹（颜色=位置误差）及 Z 轴高程变化。", p1))

    # 2. Error & speed timeline
    p2 = charts_dir / f"{stem}_02_errors_timeline.png"
    fig, axes = plt.subplots(3, 1, figsize=(12.4, 8.0), sharex=True)
    ax = axes[0]
    ax.fill_between(ts, 0, de, color=COLOR_TEACHER, alpha=0.14)
    ax.plot(ts, de, color=COLOR_TEACHER, lw=1.45, label=tx["pos_lbl"])
    ax.axhline(float(np.sqrt(np.mean(de ** 2))), color=COLOR_PASS, ls="--", lw=1.1, label=tx["rmse"].format(v=float(np.sqrt(np.mean(de ** 2)))))
    ax.axhline(an["dist_p95"], color=COLOR_WARN, ls=":", lw=1.1, label=tx["p95"].format(v=an["dist_p95"]))
    ax.set_ylim(0, max(float(de.max()) * 1.25, 0.5))
    _annotate_peak(ax, ts[id_], de[id_], tx["pos_peak"].format(f=gf[id_], v=de[id_]), id_ / len(ts))
    ax.set(ylabel=tx["pos_lbl"], title=tx["pos_title"])
    ax.legend(loc="upper right", ncol=3)

    ax = axes[1]
    ax.plot(ts, re_, color=COLOR_ROT, lw=1.4, label=tx["r_ori"].format(v=float(re_.mean())))
    rmax_y = max(float(re_.max()), an["max_rot_deg"])
    if re_s3 is not None and (an["r_div"] or 0.0) > 0.2:
        ax.plot(ts, re_s3, color=COLOR_ROT_SIM3, lw=1.0, ls="--", alpha=0.82, label=tx["r_pos"].format(v=float(re_s3.mean())))
        rmax_y = max(rmax_y, float(re_s3.max()))
    ax.axhline(an["max_rot_deg"], color=COLOR_FAIL, ls="--", lw=1.1, label=tx["thr"].format(v=an["max_rot_deg"]))
    ax.fill_between(ts, an["max_rot_deg"], np.maximum(re_, an["max_rot_deg"]), color=COLOR_FAIL, alpha=0.14)
    ax.set_ylim(0, max(rmax_y * 1.28, 1.0))
    _annotate_peak(ax, ts[ir_], re_[ir_], tx["pos_peak"].format(f=gf[ir_], v=re_[ir_]).replace(" m)", "°)"), ir_ / len(ts))
    ax.set(ylabel=tx["rot_lbl"], title=tx["rot_title"].format(cnt=an["rot_over"], n=an["n"], pct=an["rot_over_pct"]))
    ax.legend(loc="upper right", ncol=3)

    ax = axes[2]
    ax.plot(ts, an["gt_sp"], color=COLOR_GT, lw=1.5, label=tx["sp_gt"].format(v=float(an["gt_sp"].mean())))
    ax.plot(ts, an["ta_sp"], color=COLOR_TEACHER, lw=1.0, alpha=0.78, label=tx["sp_ta"].format(v=float(an["ta_sp"].mean())))
    ax.set_ylim(0, max(float(an["gt_sp"].max()), float(an["ta_sp"].max()), 0.5) * 1.2)
    _annotate_peak(ax, ts[is_], an["ta_sp"][is_], tx["sp_peak"].format(f=gf[is_], g=an["gt_sp"][is_], t=an["ta_sp"][is_]), is_ / len(ts))
    corr = run.get("speed_corr")
    ct = f", r={float(corr):.3f}" if isinstance(corr, (int, float)) else ""
    ax.set(ylabel=tx["sp_lbl"], xlabel=tx["t_label"], title=tx["sp_title"].format(inf=an["len_inf_pct"], ct=ct))
    ax.legend(loc="upper right", ncol=2)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.94, bottom=0.07, hspace=0.28)
    fig.savefig(p2)
    plt.close(fig)
    out.append(("逐帧误差与速度时间轴", "位置、朝向（含单一 R_pos 对比）与速度随时间变化曲线。RMSE=均方根误差（综合平均偏离，对大误差更敏感）；P95=95%分位（95% 的帧误差不超过此值，用来过滤偶发尖峰）。", p2))

    # 3. Segment jitter + CDFs
    p3 = charts_dir / f"{stem}_03_segments_dist.png"
    fig = plt.figure(figsize=(12.4, 4.7))
    gs = GridSpec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.28)
    axs, axd, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    segs = an["segments"]
    ratios = [s["ratio"] or 0.0 for s in segs]
    bars = axs.bar(np.arange(len(segs)), ratios, color=[COLOR_FAIL if r > 1.5 else (COLOR_WARN if r > 1.2 else COLOR_PASS) for r in ratios], alpha=0.88, width=0.72)
    axs.axhline(1.0, color=COLOR_GT, ls="--", lw=1.0, label=tx["ideal"])
    for b, r in zip(bars, ratios):
        if r > 0:
            axs.text(b.get_x() + b.get_width() / 2, r + 0.03, f"{r:.2f}x", ha="center", va="bottom", fontsize=7.5)
    axs.set_xticks(np.arange(len(segs)))
    axs.set_xticklabels([f"{s['lo']}\n-{s['hi']}" for s in segs], fontsize=7.4)
    axs.set_ylim(0, max(max(ratios, default=1.2) * 1.22, 1.35))
    axs.set(title=tx["seg_title"], xlabel=tx["seg_x"], ylabel=tx["seg_y"])
    axs.legend(loc="upper left", fontsize=8.0)

    cdf = np.linspace(0, 100, len(de))
    axd.plot(np.sort(de), cdf, color=COLOR_TEACHER, lw=2.0)
    axd.axvline(an["dist_p50"], color=COLOR_PASS, ls="--", lw=1.1, label=tx["med_m"].format(v=an["dist_p50"]))
    axd.axvline(an["dist_p95"], color=COLOR_WARN, ls=":", lw=1.2, label=tx["p95"].format(v=an["dist_p95"]))
    axd.set(title=tx["dcdf_title"], xlabel=tx["pos_lbl"], ylabel=tx["cdf_y"])
    axd.legend(loc="lower right", fontsize=8.1)

    axr.plot(np.sort(re_), cdf, color=COLOR_ROT, lw=2.0)
    axr.axvline(an["rot_p50"], color=COLOR_PASS, ls="--", lw=1.1, label=tx["med_d"].format(v=an["rot_p50"]))
    axr.axvline(an["max_rot_deg"], color=COLOR_FAIL, ls="--", lw=1.2, label=tx["thr"].format(v=an["max_rot_deg"]))
    axr.set(title=tx["rcdf_title"], xlabel=tx["rot_lbl"], ylabel=tx["cdf_y"])
    axr.legend(loc="lower right", fontsize=8.1)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.16)
    fig.savefig(p3)
    plt.close(fig)
    out.append(("分段诊断与误差分布", "分段路径长度比（>1.2× 提示抖动）与位置/朝向累积分布。", p3))
    return out


def _write_compact_csv(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    multi = len(entries) > 1
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow((["seq_id"] if multi else []) + COMPACT_CSV_HEADER)
        for e in entries:
            an = e["analytics"]
            if not an.get("has_frames"):
                continue
            for i in range(an["n"]):
                notes = [
                    lbl for cond, lbl in (
                        (i == an["i_dmax"], "位置最差"), (i == an["i_rmax"], "朝向最差"), (i == an["i_smax"], "速度最差"),
                        (an["rot_err"][i] > an["max_rot_deg"], "朝向超限"), (abs(an["dspeed"][i]) > 1.5, "速度异常"),
                    ) if cond
                ]
                row = [
                    int(an["gt_frame"][i]), f"{an['t_s'][i]:.2f}", f"{an['dist_err'][i]:.3f}", f"{an['rot_err'][i]:.2f}",
                    f"{an['gt_sp'][i]:.3f}", f"{an['ta_sp'][i]:.3f}", f"{an['dspeed'][i]:+.3f}",
                    f"{an['gt_xyz'][i, 0]:.3f}", f"{an['gt_xyz'][i, 1]:.3f}", f"{an['gt_xyz'][i, 2]:.3f}",
                    f"{an['resid'][i, 0]:+.3f}", f"{an['resid'][i, 1]:+.3f}", f"{an['resid'][i, 2]:+.3f}", " / ".join(notes),
                ]
                w.writerow(([str(e["run"].get("seq_id") or "")] if multi else []) + row)


def _badge(status: str) -> str:
    s = status.upper()
    cls = "pass" if s in {"PASS", "OK"} else ("warn" if s in {"WARN", "SKIP"} else "fail")
    txt = {"PASS": "PASS 通过", "FAIL": "FAIL 未通过", "SKIP": "SKIP 跳过", "OK": "正常", "WARN": "偏高"}.get(s, s)
    return f'<span class="badge b-{cls}">{html.escape(txt)}</span>'


def _render_html(
    title: str,
    entries: list[dict[str, Any]],
    links: list[tuple[str, str, str]],
    group_issues: list[tuple[str, str, str]] | None = None,
) -> str:
    group_issues = group_issues or []
    np_ = sum(1 for e in entries if e["run"].get("status") == "PASS")
    nf_ = sum(1 for e in entries if e["run"].get("status") == "FAIL")
    ns_ = len(entries) - np_ - nf_
    overall = "fail" if (nf_ or any(st == "FAIL" for _, st, _ in group_issues)) else ("pass" if np_ else "skip")
    sections = [
        f'<section class="card"><div class="seq-head"><div><h2>切片组 {html.escape(gid)}</h2></div>{_badge(st)}</div>'
        f'<div class="d-item {"d-warn" if st == "WARN" else "d-fail"}"><strong>{"提示" if st == "WARN" else "组级校验异常"}</strong><span>{html.escape(rsn)}</span></div></section>'
        for gid, st, rsn in group_issues
    ]
    for e in entries:
        run, an, charts = e["run"], e["analytics"], e["charts"]
        seq, st = str(run.get("seq_id") or ""), str(run.get("status") or "SKIP")
        if not an.get("has_frames"):
            sections.append(f'<section class="card"><h2>{html.escape(seq)} {_badge(st)}</h2><p class="muted">{html.escape(str(run.get("reason", "无逐帧数据")))}</p></section>')
            continue
        corr = run.get("speed_corr")
        r_div = an["r_div"]
        kpis = [
            ("帧覆盖", f"{an['n']} 帧", f"{an['t_s'][-1]:.1f} s", ""),
            ("位置误差 ATE RMSE", f"{_f(run.get('ate_sim3_rmse_m')):.3f} m", f"均方根误差 · 占 GT {_f(run.get('ate_ratio'))*100:.2f}%（门槛 ≤{an['max_ate_ratio']*100:.1f}%）", "pass" if run.get("position_ok", True) else "fail"),
            ("位置 P95 / 最大", f"{an['dist_p95']:.2f} / {_f(run.get('ate_sim3_max_m')):.2f} m", f"95% 的帧 ≤ P95 · 中位 {an['dist_p50']:.2f} m", ""),
            ("朝向均值 / 最大", f"{_f(run.get('rot_mean_deg')):.2f}° / {_f(run.get('rot_max_deg')):.2f}°", f"超限 {an['rot_over']} 帧 ({an['rot_over_pct']:.1f}%)", "pass" if run.get("rotation_ok", True) and an["rot_over_pct"] < 10 else "warn"),
            ("尺度系数 scale", f"×{_f(run.get('scale'), 1):.2f}", "教师单位→GT 米制（非误差）", ""),
            ("路径长度比", f"{an['len_ratio']:.3f}×", f"对齐 {an['ta_len']:.1f} vs GT {an['gt_len']:.1f} m（{an['len_inf_pct']:+.1f}%）", "warn" if abs(an["len_inf_pct"]) > 5 else "pass"),
            ("速度相关 / RMSE", f"r={float(corr):.3f}" if isinstance(corr, (int, float)) else "-", f"速度均方根误差 {_f(run.get('speed_rmse_mps')):.2f} m/s · 静止均值 {an['stat_mean_sp']:.2f}", "warn" if an["stat_mean_sp"] > 0.3 else ""),
            ("R_pos vs R_ori 夹角", f"{r_div:.2f}°" if r_div is not None else "-", f"单一 R_pos 均值 {an['rot_err_sim3'].mean():.2f}°" if an["rot_err_sim3"] is not None else "", "warn" if r_div and r_div > 1 else "pass"),
        ]
        kpi_h = "".join(f'<div class="kpi {"kpi-"+c if c else ""}"><div class="kpi-l">{l}</div><div class="kpi-v">{v}</div><div class="kpi-s">{s}</div></div>' for l, v, s, c in kpis)
        diag_h = (
            '<div class="diag"><h3>关键发现与风险提示</h3><ul>'
            + "".join(f'<li class="d-item d-{lv}"><strong>{html.escape(t)}</strong><span>{html.escape(d)}</span></li>' for lv, t, d in an["warnings"])
            + "</ul></div>"
            if an["warnings"]
            else '<div class="diag"><div class="d-item d-ok"><strong>各项指标健康，未发现明显抖动或异常尖峰。</strong></div></div>'
        )
        chart_h = "".join(
            f'<figure class="chart"><figcaption><strong>{html.escape(ct)}</strong> — {html.escape(cd)}</figcaption>'
            f'<img src="data:image/png;base64,{base64.b64encode(cp.read_bytes()).decode()}" alt="{html.escape(ct)}"></figure>'
            for ct, cd, cp in charts
        )
        def _lr(v: Any) -> str:
            return f"{v:.2f}×" if v else "-"

        seg_h = "".join(
            f'<tr><td>第 {s["seg"]} 段</td><td>{s["lo"]}–{s["hi"]}</td><td>{s["t0"]:.1f}–{s["t1"]:.1f} s</td>'
            f'<td>{s["gt_len"]:.1f}/{s["ta_len"]:.1f} m</td><td>{_lr(s["ratio"])}</td>'
            f'<td>{s["dist_mean"]:.2f}/{s["dist_max"]:.2f} m</td><td>{s["rot_mean"]:.2f}°/{s["rot_max"]:.2f}°</td>'
            f'<td>{s["sp_rmse"]:.2f} m/s</td><td>{_badge(s["flag"])}</td></tr>'
            for s in an["segments"]
        )
        kf_h = "".join(
            f'<tr><td><strong>#{k["gt_frame"]}</strong></td><td>{k["t_s"]:.1f} s</td><td><span class="tag">{html.escape(k["tags"])}</span></td>'
            f'<td>({k["gt_xyz"][0]:.2f}, {k["gt_xyz"][1]:.2f}, {k["gt_xyz"][2]:.2f})</td>'
            f'<td>({k["ta_xyz"][0]:.2f}, {k["ta_xyz"][1]:.2f}, {k["ta_xyz"][2]:.2f})</td>'
            f'<td>{k["dist"]:.3f} m</td><td>{k["rot"]:.2f}°</td><td>{k["gt_sp"]:.2f} / {k["ta_sp"]:.2f} m/s</td></tr>'
            for k in an["key_frames"]
        )
        wr_h = "".join(
            f'<tr><td><span class="tag">{html.escape(w["kind"])} #{w["rank"]}</span></td><td><strong>{w["gt_frame"]}</strong></td>'
            f'<td>{w["t_s"]:.1f} s</td><td>{w["dist"]:.3f} m</td><td>{w["rot"]:.2f}°</td>'
            f'<td>{w["gt_sp"]:.2f} → {w["ta_sp"]:.2f} ({w["dsp"]:+.2f})</td></tr>'
            for w in an["worst_rows"]
        )
        gt_src = str(run.get("gt_source") or "").split(" (", 1)[0].removeprefix("tartanground:")
        tinfo = run.get("teacher") or {}
        sections.append(
            f'<section class="card"><div class="seq-head"><div><h2>{html.escape(seq)}</h2>'
            f'<p class="muted">GT：<code>{html.escape(gt_src)}</code> · chunks：{tinfo.get("chunks","?")} · '
            f'约定：{tinfo.get("pose_convention","?")} · 映射：{(run.get("mapping") or {}).get("method","-")}</p></div>'
            f'{_badge(st)}</div><div class="kpis">{kpi_h}</div>{diag_h}{chart_h}'
            f'<h3>分段质量一览</h3><div class="tw"><table><thead><tr><th>分段</th><th>GT 帧</th><th>时间</th><th>路径 GT/教师</th><th>长度比</th><th>位置 均/最大</th><th>朝向 均/最大</th><th>速度 RMSE</th><th>状态</th></tr></thead><tbody>{seg_h}</tbody></table></div>'
            f'<h3>关键帧对照</h3><div class="tw"><table><thead><tr><th>GT 帧</th><th>时间</th><th>标签</th><th>GT (x,y,z) m</th><th>教师对齐 (x,y,z) m</th><th>距离误差</th><th>朝向误差</th><th>速度 GT/教师</th></tr></thead><tbody>{kf_h}</tbody></table></div>'
            f'<details><summary>展开查看：Top-5 异常峰值帧</summary><div class="tw"><table><thead><tr><th>排名</th><th>GT 帧</th><th>时间</th><th>距离误差</th><th>朝向误差</th><th>速度 GT→教师 (偏差)</th></tr></thead><tbody>{wr_h}</tbody></table></div></details></section>'
        )

    link_h = "".join(f'<li><a href="{html.escape(u)}"><code>{html.escape(lb)}</code></a> — {html.escape(ds)}</li>' for lb, u, ds in links)
    return (
        f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)}</title><style>{_CSS}</style></head><body><div class="wrap">'
        f'<header class="banner banner-{overall}"><div><h1>{html.escape(title)}</h1>'
        f'<p>数据集真值 (GT) vs 教师伪值 (poses_c2w) · 生成时间 {datetime.now():%Y-%m-%d %H:%M}</p></div>'
        f'<div class="banner-stat">通过 {np_} · 失败 {nf_} · 跳过 {ns_}</div></header>'
        f'{"".join(sections)}'
        f'<section class="card"><h3>产物目录说明</h3><ul class="files">{link_h}</ul>'
        f'<p class="muted"><strong>指标说明：</strong><b>RMSE</b>（均方根误差）= 先对每帧误差平方取平均再开方，反映整体偏离程度且对大误差更敏感，越小越好；<b>P95</b>（95% 分位）= 把所有帧误差从小到大排序后第 95% 处的值（即 95% 的帧误差都不超过它），用来衡量“绝大多数帧的上限表现”并避免被个别尖峰帧误导。</p>'
        f'<p class="muted">注：scale 是教师任意单位→GT 米制的拟合系数（非误差）；教师时间戳绑定到匹配出的 GT 帧（非独立记录）。</p>'
        f'</section></div></body></html>\n'
    )


def _render_md(
    title: str,
    entries: list[dict[str, Any]],
    links: list[tuple[str, str, str]],
    group_issues: list[tuple[str, str, str]] | None = None,
) -> str:
    group_issues = group_issues or []
    np_ = sum(1 for e in entries if e["run"].get("status") == "PASS")
    nf_ = sum(1 for e in entries if e["run"].get("status") == "FAIL")
    lines = [f"# {title}", "", f"> 总结：共 {len(entries)} 项 — **通过 {np_}** / 失败 {nf_} / 跳过 {len(entries)-np_-nf_}；推荐双击打开 [`index.html`](index.html)。", ""]
    for gid, st, rsn in group_issues:
        label = "提示" if st == "WARN" else "组级校验异常"
        lines += [f"## 切片组 {gid}（{st}）", "", f"- **{label}**：{rsn}", ""]
    for e in entries:
        run, an, charts = e["run"], e["analytics"], e["charts"]
        lines += [f"## {run.get('seq_id')}（{run.get('status')}）", ""]
        if not an.get("has_frames"):
            lines += [f"- 原因：{run.get('reason', '无逐帧数据')}", ""]
            continue
        corr = run.get("speed_corr")
        r_div = an["r_div"]
        lines += [
            "| 指标 | 数值 | 说明 |", "| :--- | :--- | :--- |",
            f"| 帧覆盖 | {an['n']} 帧（{an['t_s'][-1]:.1f} s） | 映射：`{(run.get('mapping') or {}).get('method', '-')}` |",
            f"| **ATE RMSE** | **{_f(run.get('ate_sim3_rmse_m')):.3f} m**（{_f(run.get('ate_ratio'))*100:.2f}%） | 均方根误差（综合平均偏离，对大误差更敏感）· 门槛 ≤ {an['max_ate_ratio']*100:.1f}% |",
            f"| **位置 P95 / 最大** | **{an['dist_p95']:.2f} / {_f(run.get('ate_sim3_max_m')):.2f} m** | 95% 的帧误差 ≤ P95（过滤偶发尖峰）· 中位 {an['dist_p50']:.2f} m |",
            f"| **朝向均值 / 最大** | **{_f(run.get('rot_mean_deg')):.2f}° / {_f(run.get('rot_max_deg')):.2f}°** | 超限 {an['rot_over']} 帧 ({an['rot_over_pct']:.1f}%) |",
            f"| R_pos vs R_ori | {f'{r_div:.2f}°' if r_div is not None else '-'} | " + (f"单一 R_pos 均值 {an['rot_err_sim3'].mean():.2f}°" if an["rot_err_sim3"] is not None else "-") + " |",
            f"| **路径长度比** | **{an['len_ratio']:.3f}×**（{an['len_inf_pct']:+.1f}%） | 尺度系数 scale=×{_f(run.get('scale'), 1):.3f} |",
            f"| 速度 RMSE / r | {_f(run.get('speed_rmse_mps')):.3f} m/s / {f'{float(corr):.3f}' if isinstance(corr,(int,float)) else '-'} | 静止({an['stat_count']})均值 {an['stat_mean_sp']:.2f} m/s |",
            "",
        ]
        if an["warnings"]:
            lines += ["### 关键发现", ""] + [f"- **{'🔴' if lv=='fail' else ('🟡' if lv=='warn' else 'ℹ️')} {t}**：{d}" for lv, t, d in an["warnings"]] + [""]
        for ct, cd, cp in charts:
            lines += [f"**{ct}** — {cd}", "", f"![{ct}](charts/{cp.name})", ""]
        lines += ["### 分段质量", "", "| 段 | 帧范围 | 路径 GT/教师 | 长度比 | 位置均/最大 | 朝向均/最大 | 状态 |", "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for s in an["segments"]:
            lr = f"{s['ratio']:.2f}×" if s["ratio"] else "-"
            lines.append(f"| {s['seg']} | {s['lo']}–{s['hi']} | {s['gt_len']:.1f}/{s['ta_len']:.1f} | {lr} | {s['dist_mean']:.2f}/{s['dist_max']:.2f} | {s['rot_mean']:.2f}/{s['rot_max']:.2f} | {s['flag']} |")
        lines += ["", "### 关键帧对照", "", "| GT 帧 | 时间 | 标签 | 距离 (m) | 朝向 (°) | 速度 GT/教师 |", "| :---: | :---: | :---: | :---: | :---: | :---: |"]
        lines += [f"| {k['gt_frame']} | {k['t_s']:.1f} s | {k['tags']} | {k['dist']:.3f} | {k['rot']:.2f} | {k['gt_sp']:.2f}/{k['ta_sp']:.2f} |" for k in an["key_frames"]] + [""]
    lines += ["## 文件索引", ""] + [f"- [`{lb}`]({u}) — {ds}" for lb, u, ds in links] + [""]
    return "\n".join(lines)


def generate_report_bundle(
    reports: list[dict[str, Any]],
    out_dir: Path,
    *,
    title: str = "数据集 GT vs 教师伪值 · 里程计对比报告",
    extra_per_frame: dict[str, list[dict[str, Any]]] | None = None,
    std_dir_src: Path | None = None,
    chart_lang: str = "auto",
) -> dict[str, Path]:
    """Write ``index.html``, ``SUMMARY.md``, ``charts/*.png`` and ``data/per_frame_compact.csv``."""
    out_dir = Path(out_dir)
    charts_dir, data_dir = out_dir / "charts", out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    flat: list[dict[str, Any]] = []
    group_issues: list[tuple[str, str, str]] = []
    for rep in reports:
        if rep.get("mode") == "slices" and rep.get("parts"):
            if rep.get("warning"):
                group_issues.append((
                    str(rep.get("seq_id") or "slices"),
                    "WARN",
                    str(rep.get("warning")),
                ))
            if rep.get("reason"):
                group_issues.append((
                    str(rep.get("seq_id") or "slices"),
                    str(rep.get("status") or "FAIL"),
                    str(rep.get("reason")),
                ))
            flat.extend(rep["parts"])
        else:
            if rep.get("warning"):
                group_issues.append((
                    str(rep.get("seq_id") or "run"),
                    "WARN",
                    str(rep.get("warning")),
                ))
            flat.append(rep)
    all_ids = {str(r.get("seq_id") or "") for r in flat}

    entries = []
    for run in flat:
        seq_id = str(run.get("seq_id") or "run")
        frames = run.get("_per_frame") or (extra_per_frame or {}).get(seq_id) or []
        an = _analyze(run, frames)
        stem = export_stem(seq_id, all_ids)
        charts = _plot_charts(seq_id, run, an, charts_dir, stem, chart_lang=chart_lang) if an.get("has_frames") else []
        entries.append({"run": run, "analytics": an, "charts": charts})

    compact_csv = data_dir / "per_frame_compact.csv"
    _write_compact_csv(compact_csv, entries)

    if std_dir_src is not None and std_dir_src.is_dir():
        std_dst = data_dir / "std"
        std_dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(std_dir_src.glob("*.csv")):
            shutil.copy2(p, std_dst / p.name.replace("_teacher_teacher_", "_teacher_").replace("_teacher_gt.csv", "_gt.csv"))

    links = [
        ("index.html", "index.html", "一页式可视化报告（内嵌图表）"),
        ("SUMMARY.md", "SUMMARY.md", "简洁 Markdown 摘要"),
        ("charts/", "charts/", "高清 PNG 诊断图"),
        ("data/per_frame_compact.csv", "data/per_frame_compact.csv", "14 列精简逐帧表（Excel 友好）"),
    ]
    for rel, desc in (("data/per_frame_full.csv", "41 列完整逐帧表"), ("data/report.json", "结构化 JSON 报告"), ("data/std/", "标准轨迹 CSV（GT / 教师原始 / 教师对齐）")):
        if (out_dir / rel).exists():
            links.append((rel, rel, desc))

    html_path, md_path = out_dir / "index.html", out_dir / "SUMMARY.md"
    html_path.write_text(_render_html(title, entries, links, group_issues), encoding="utf-8")
    md_path.write_text(_render_md(title, entries, links, group_issues), encoding="utf-8")
    return {"html": html_path, "md": md_path, "charts_dir": charts_dir, "compact_csv": compact_csv}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render HTML/Markdown/PNG report bundle from existing teacher-vs-GT JSON + CSV.")
    p.add_argument("--json", type=Path, required=True, help="Existing report JSON path.")
    p.add_argument("--csv", type=Path, required=True, help="Existing 41-col per-frame CSV path.")
    p.add_argument("--std-dir", type=Path, default=None, help="Optional existing standard CSV export dir.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output report directory.")
    p.add_argument("--title", default="数据集 GT vs 教师伪值 · 里程计对比报告")
    p.add_argument("--chart-lang", choices=("auto", "zh", "en"), default="auto", help="Chart label language (auto falls back to en if no CJK font is installed).")
    args = p.parse_args(argv)

    reports = json.loads(args.json.read_text(encoding="utf-8"))
    if isinstance(reports, dict):
        reports = [reports]
    grouped: dict[str, list[dict[str, Any]]] = {}
    with args.csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            grouped.setdefault(str(row.get("seq_id") or ""), []).append(row)
    res = generate_report_bundle(reports, args.out_dir, title=args.title, extra_per_frame=grouped, std_dir_src=args.std_dir, chart_lang=args.chart_lang)
    print(f"[html] {res['html']}\n[md]   {res['md']}\n[csv]  {res['compact_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
