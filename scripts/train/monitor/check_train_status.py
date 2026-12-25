#!/usr/bin/env python3
"""Concise training acceptance checker for GCT-Small-VO distillation runs.

Evaluates a stage (``stage1`` / ``stage2``) into one of these clear levels:

    SUCCESS  (训练成功)    — hits strict targets + validation plateaued, safe to stop
    USABLE   (正常可用)    — passes repo SE(3) gates (<5% scale/ATE, <0.5° rot)
    MINIMAL  (最低可用)    — no divergence, step >= 10k, rough trajectory usable
    FAIL     (未达标)      — still undertrained or accuracy too low
    PENDING  (待评测)      — no val/summary metrics yet (run with --eval-val)
    ROLLBACK (需回滚/排查) — NaN/Inf, validation divergence, or crashed run

Important distinction:
    * ``current_step`` = latest training progress (max of run_state.json,
      latest.pt, highest step_XXXXXXX.pt, and latest log step).
    * ``best_step``    = step saved inside best.pt (used for acceptance eval).

Usage:
    python scripts/train/monitor/check_train_status.py --stage stage1
    python scripts/train/monitor/check_train_status.py --stage stage1 --eval-val
    python scripts/train/monitor/check_train_status.py --stage stage1 --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

# Concise thresholds aligned with run_odometry.py (<5% / <0.5 deg) & docs/03 (<3%)
THRESHOLDS: dict[str, dict[str, float]] = {
    "min_step": {"minimal": 10_000, "usable": 10_000, "success": 10_000},
    "scale_error_pct": {"minimal": 20.0, "usable": 5.0, "success": 3.0},
    "rel_ate_pct": {"minimal": 15.0, "usable": 5.0, "success": 3.0},
    "rpe_rot_deg": {"minimal": 2.0, "usable": 0.5, "success": 0.5},
    "plateau_checks": {"success": 5},
    "plateau_min_gap_steps": {"success": 1_000},
}

LEVEL_LABELS = {
    "SUCCESS": "训练成功",
    "USABLE": "正常可用",
    "MINIMAL": "最低可用",
    "PENDING": "待评测",
    "FAIL": "未达标",
    "ROLLBACK": "需回滚/排查",
}

VAL_RE = re.compile(
    r"\[val\]\s+step=(\d+)\s+loss=([0-9eE.+\-]+|nan|inf|-inf)"
    r"(?:\s+abs=([0-9eE.+\-]+|nan|inf|-inf))?"
    r"(?:\s+rel=([0-9eE.+\-]+|nan|inf|-inf))?"
    r"(?:\s+depth=([0-9eE.+\-]+|nan|inf|-inf))?"
    r"\s+best=([0-9eE.+\-]+|nan|inf|-inf)"
)
TRAIN_STEP_RE = re.compile(r"\[stage[12]\]\s+step=(\d+)/(\d+)")
TRAIN_NAN_RE = re.compile(r"\b(?:loss|abs|rel)=(?:nan|-?inf)\b", re.IGNORECASE)
STEP_FILE_RE = re.compile(r"^step_(\d+)\.pt$")
RUN_BOUNDARY_RE = re.compile(r"^\[(?:run|log)\s*\]")

_CACHE_LOCK = threading.Lock()
_CKPT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _safe_float(val: Any) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        pass
    return None


def _file_sig(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _sha256_16(path: Path) -> str | None:
    sig = _file_sig(path)
    if sig is None:
        return None
    with _CACHE_LOCK:
        cached = _SHA_CACHE.get(sig)
    if cached is not None:
        return cached
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        val = digest.hexdigest()[:16]
    except OSError:
        return None
    with _CACHE_LOCK:
        _SHA_CACHE[sig] = val
    return val


def _read_ckpt_meta(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.is_file():
        return {"exists": False, "path": str(ckpt_path)}
    sig = _file_sig(ckpt_path)
    if sig is not None:
        with _CACHE_LOCK:
            cached = _CKPT_CACHE.get(sig)
        if cached is not None:
            return dict(cached)
    out: dict[str, Any] = {"exists": True, "path": str(ckpt_path)}
    try:
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            step = ckpt.get("step")
            out["step"] = int(step) if isinstance(step, (int, float)) else None
            bv = ckpt.get("best_val")
            out["best_val"] = _safe_float(bv) if bv is not None else None
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    if sig is not None and "error" not in out:
        with _CACHE_LOCK:
            _CKPT_CACHE[sig] = dict(out)
    return out


def _scan_latest_step_file(stage_dir: Path) -> tuple[int | None, str | None]:
    """Return ``(max_step, filename)`` from ``step_XXXXXXX.pt`` without torch.load."""
    if not stage_dir.is_dir():
        return None, None
    best_step: int | None = None
    best_name: str | None = None
    try:
        for p in stage_dir.iterdir():
            if not p.is_file():
                continue
            m = STEP_FILE_RE.match(p.name)
            if m:
                s = int(m.group(1))
                if best_step is None or s > best_step:
                    best_step = s
                    best_name = p.name
    except OSError:
        return None, None
    return best_step, best_name


def _parse_log(log_path: Path) -> dict[str, Any]:
    """Parse training log, isolating the latest continuous run segment.

    ``train_distill.py`` appends to ``logs/<stage>.log`` across restarts, so
    reading the whole file naively would let an old NaN or an old run's lower
    val loss corrupt the current verdict.
    """
    info: dict[str, Any] = {
        "exists": False,
        "val_count": 0,
        "total_val_count": 0,
        "has_nan": False,
        "historical_nan": False,
        "last_train_step": None,
        "total_steps": None,
        "last_val_step": None,
        "last_val_loss": None,
        "best_val_step": None,
        "best_val_loss": None,
        "checks_since_best": 0,
        "steps_since_best": 0,
        "val_diverged": False,
        "plateau": False,
        "run_segments": 0,
        "val_recent": [],
    }
    if not log_path.is_file():
        return info
    info["exists"] = True

    segments: list[dict[str, Any]] = []
    cur: dict[str, Any] = {"val_rows": [], "has_nan": False, "last_step": None, "total_steps": None}
    historical_nan = False
    total_val_count = 0

    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if RUN_BOUNDARY_RE.search(line) and (cur["val_rows"] or cur["has_nan"] or cur["last_step"] is not None):
                    segments.append(cur)
                    cur = {"val_rows": [], "has_nan": False, "last_step": None, "total_steps": None}
                    continue
                if TRAIN_NAN_RE.search(line):
                    cur["has_nan"] = True
                    historical_nan = True
                tm = TRAIN_STEP_RE.search(line)
                if tm:
                    s_tr = int(tm.group(1))
                    tot_tr = int(tm.group(2))
                    # Step went backward -> new run even without a [run] header
                    if cur["last_step"] is not None and s_tr < cur["last_step"]:
                        segments.append(cur)
                        cur = {"val_rows": [], "has_nan": False, "last_step": None, "total_steps": None}
                    cur["last_step"] = s_tr
                    cur["total_steps"] = tot_tr
                m = VAL_RE.search(line)
                if m:
                    step = int(m.group(1))
                    loss = _safe_float(m.group(2))
                    best = _safe_float(m.group(6))
                    if cur["val_rows"] and step < cur["val_rows"][-1][0]:
                        segments.append(cur)
                        cur = {"val_rows": [], "has_nan": False, "last_step": None, "total_steps": None}
                    if loss is None or best is None:
                        cur["has_nan"] = True
                        historical_nan = True
                        continue
                    cur["val_rows"].append((step, loss, best))
                    total_val_count += 1
    except OSError:
        return info

    if cur["val_rows"] or cur["has_nan"] or cur["last_step"] is not None or not segments:
        segments.append(cur)

    # Merge contiguous non-decreasing val rows across clean --resume restarts so
    # plateau detection survives normal resume/interrupt cycles.
    merged_val: list[tuple[int, float, float]] = []
    for seg in segments:
        for row in seg["val_rows"]:
            if merged_val and row[0] < merged_val[-1][0]:
                merged_val = [row]
            else:
                merged_val.append(row)

    latest = segments[-1]
    info["run_segments"] = len(segments)
    info["total_val_count"] = total_val_count
    info["has_nan"] = bool(latest["has_nan"])
    info["historical_nan"] = bool(historical_nan and not latest["has_nan"])
    info["last_train_step"] = latest["last_step"]
    info["total_steps"] = latest["total_steps"]
    info["val_count"] = len(merged_val)
    if not merged_val:
        return info

    # Use <= so ties record the earliest step achieving the best loss.
    best_idx = 0
    for i in range(1, len(merged_val)):
        if merged_val[i][1] < merged_val[best_idx][1]:
            best_idx = i
    best_step, best_loss, _ = merged_val[best_idx]
    last_step, last_loss, _ = merged_val[-1]
    checks_since_best = len(merged_val) - 1 - best_idx
    steps_since_best = max(0, last_step - best_step)
    diverged = bool(best_loss > 0 and last_loss > 1.5 * best_loss and checks_since_best >= 3)
    plateau = bool(
        checks_since_best >= int(THRESHOLDS["plateau_checks"]["success"])
        and steps_since_best >= int(THRESHOLDS["plateau_min_gap_steps"]["success"])
        and not diverged
    )

    info.update(
        {
            "last_val_step": last_step,
            "last_val_loss": round(last_loss, 4),
            "best_val_step": best_step,
            "best_val_loss": round(best_loss, 4),
            "checks_since_best": checks_since_best,
            "steps_since_best": steps_since_best,
            "val_diverged": diverged,
            "plateau": plateau,
            "val_recent": [{"step": s, "loss": round(l, 4)} for s, l, _ in merged_val[-6:]],
        }
    )
    return info


def _extract_metrics(
    batch_summary_path: Path | None,
    summary_path: Path | None,
) -> tuple[dict[str, Any], str | None]:
    """Extract comparable SE(3) metrics + provenance from batch or single summary JSON."""
    if batch_summary_path is not None and batch_summary_path.is_file():
        data = _read_json(batch_summary_path)
        if data:
            summary = data.get("summary") or {}
            med = summary.get("median") or {}
            rows = data.get("rows") or []
            ratios = [
                r["pred_length_m"] / r["gt_length_m"]
                for r in rows
                if not r.get("error")
                and (_safe_float(r.get("gt_length_m")) or 0) > 1e-6
                and _safe_float(r.get("pred_length_m")) is not None
            ]
            lr_med = float(statistics.median(ratios)) if ratios else None
            return (
                {
                    "scale_error_pct": _safe_float(med.get("scale_error_pct")),
                    "rel_ate_pct": _safe_float(med.get("rel_ate_pct")),
                    "rpe_rot_deg": _safe_float(med.get("rpe_rot_deg")),
                    "rpe_trans_m": _safe_float(med.get("rpe_trans_m")),
                    "length_ratio": round(lr_med, 4) if lr_med is not None else None,
                    "sequences": int(summary.get("sequences", len(rows))),
                    "failed": int(summary.get("failed", 0)),
                    "verdict_status": None,
                    "eval_ckpt": summary.get("ckpt"),
                    "eval_ckpt_sha256_16": summary.get("ckpt_sha256_16"),
                    "eval_ckpt_step": None,
                },
                str(batch_summary_path),
            )

    if summary_path is not None and summary_path.is_file():
        data = _read_json(summary_path)
        if data:
            se3 = data.get("se3_metric") or {}
            gt_len = _safe_float(se3.get("gt_length_m"))
            ate = _safe_float(se3.get("ate_se3_m"))
            rel_ate = (100.0 * ate / gt_len) if (ate is not None and gt_len and gt_len > 1e-6) else None
            verdict = data.get("verdict") or {}
            ckpt_step = data.get("ckpt_step")
            return (
                {
                    "scale_error_pct": _safe_float(se3.get("scale_error_pct")),
                    "rel_ate_pct": round(rel_ate, 4) if rel_ate is not None else None,
                    "rpe_rot_deg": _safe_float(se3.get("rpe_rot_deg")),
                    "rpe_trans_m": _safe_float(se3.get("rpe_trans_m")),
                    "length_ratio": _safe_float(verdict.get("length_ratio")),
                    "sequences": 1,
                    "failed": 0,
                    "verdict_status": verdict.get("status"),
                    "eval_ckpt": data.get("ckpt"),
                    "eval_ckpt_sha256_16": data.get("ckpt_sha256_16"),
                    "eval_ckpt_step": int(ckpt_step) if isinstance(ckpt_step, (int, float)) else None,
                },
                str(summary_path),
            )
    return {}, None


def _metric_state(val: float | None, limits: dict[str, float]) -> str:
    if val is None:
        return "PENDING"
    if val < limits["success"]:
        return "SUCCESS"
    if val < limits["usable"]:
        return "USABLE"
    if val < limits["minimal"]:
        return "MINIMAL"
    return "FAIL"


def _manifest_counts(root: Path) -> dict[str, Any]:
    tr_p = root / "data" / "processed" / "train_manifest.json"
    va_p = root / "data" / "processed" / "val_manifest.json"
    tr = (_read_json(tr_p) or {}).get("sequences") or []
    va = (_read_json(va_p) or {}).get("sequences") or []
    tr_s = {x["path"] if isinstance(x, dict) else str(x) for x in tr}
    va_s = {x["path"] if isinstance(x, dict) else str(x) for x in va}
    return {"train": len(tr_s), "val": len(va_s), "overlap": len(tr_s & va_s)}


def _read_total_steps(root: Path, stage: str) -> int | None:
    cfg_p = root / "configs" / "train_distill.yaml"
    if not cfg_p.is_file():
        return None
    try:
        import yaml

        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        val = ((cfg.get("curriculum") or {}).get(stage) or {}).get("steps")
        return int(val) if isinstance(val, (int, float)) else None
    except Exception:  # noqa: BLE001
        return None


def evaluate_training_status(
    root: Path,
    *,
    stage: str = "stage1",
    ckpt_path: Path | None = None,
    state_path: Path | None = None,
    log_path: Path | None = None,
    batch_summary_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Compute a concise, structured training acceptance report."""
    root = root.resolve()
    stage_dir = root / "outputs" / "gct_small_vo_v1" / stage
    ckpt_p = ckpt_path or (stage_dir / "best.pt")
    state_p = state_path or (stage_dir / "run_state.json")
    log_p = log_path or (root / "logs" / f"{stage}.log")
    bs_p = batch_summary_path or (root / "outputs" / "odom" / f"{stage}_val" / "batch_summary.json")

    if not ckpt_p.is_absolute():
        ckpt_p = root / ckpt_p
    if not state_p.is_absolute():
        state_p = root / state_p
    if not log_p.is_absolute():
        log_p = root / log_p
    if not bs_p.is_absolute():
        bs_p = root / bs_p
    if summary_path is not None and not summary_path.is_absolute():
        summary_path = root / summary_path

    # Always inspect best.pt / run_state.json / step_*.pt separately so we never
    # confuse best_step (e.g. 194,400) with current_step (e.g. 330,100).
    ckpt_meta = _read_ckpt_meta(ckpt_p)
    state = _read_json(state_p) or {}
    log_info = _parse_log(log_p)
    step_file_num, step_file_name = _scan_latest_step_file(stage_dir)
    metrics, metric_source = _extract_metrics(bs_p if bs_p.is_file() else None, summary_path)
    manifests = _manifest_counts(root)

    best_step = ckpt_meta.get("step")
    if best_step is None:
        best_step = log_info.get("best_val_step")
    best_step_int = int(best_step) if isinstance(best_step, (int, float)) else None

    state_step = state.get("step")
    current_candidates = [
        int(x)
        for x in (
            state_step if isinstance(state_step, (int, float)) else None,
            step_file_num,
            log_info.get("last_train_step"),
            log_info.get("last_val_step"),
            best_step_int,
        )
        if x is not None
    ]
    current_step = max(current_candidates) if current_candidates else None
    total_steps = (
        int(state["total_steps"]) if isinstance(state.get("total_steps"), (int, float))
        else log_info.get("total_steps")
        or _read_total_steps(root, stage)
    )
    steps_behind_best = (
        max(0, current_step - best_step_int)
        if (current_step is not None and best_step_int is not None)
        else 0
    )

    # Combine log-based plateau with step-gap fallback (survives log rotation).
    plateau = bool(
        log_info["plateau"]
        or (
            not log_info["val_diverged"]
            and best_step_int is not None
            and current_step is not None
            and steps_behind_best >= int(THRESHOLDS["plateau_min_gap_steps"]["success"])
            and log_info["val_count"] == 0
        )
    )

    # For accuracy gate, use evaluated checkpoint's step (best_step when best.pt is evaluated).
    eval_step_int = metrics.get("eval_ckpt_step") or best_step_int or current_step

    skipped = int(state.get("skipped_steps") or 0)
    run_status = state.get("status")
    crashed = run_status == "crashed"

    scale_err = metrics.get("scale_error_pct")
    rel_ate = metrics.get("rel_ate_pct")
    rpe_rot = metrics.get("rpe_rot_deg")
    len_ratio = metrics.get("length_ratio")
    len_ok = len_ratio is None or (0.5 <= len_ratio <= 2.0)
    all_eval_failed = bool(
        metric_source
        and metrics.get("sequences", 0) > 0
        and metrics.get("failed", 0) >= metrics.get("sequences", 0)
    )

    # Detect stale batch_summary.json / trajectory_summary.json relative to best.pt
    eval_stale = False
    eval_sha = metrics.get("eval_ckpt_sha256_16")
    if metric_source and eval_sha and ckpt_meta["exists"]:
        cur_sha = _sha256_16(ckpt_p)
        if cur_sha and cur_sha != eval_sha:
            eval_stale = True

    if current_step is not None and best_step_int is not None and current_step != best_step_int:
        step_display = f"当前 {current_step:,} / best {best_step_int:,}"
    elif current_step is not None:
        step_display = f"{current_step:,}" + (f" / {total_steps:,}" if total_steps else "")
    else:
        step_display = None

    step_status = (
        "PENDING" if current_step is None
        else ("USABLE" if (eval_step_int or current_step) >= 10_000 else "FAIL")
    )

    stability_val = (
        "NaN/Inf" if log_info["has_nan"]
        else "已崩溃" if crashed
        else "验证发散" if log_info["val_diverged"]
        else f"未创新低 {steps_behind_best:,} 步"
        if (steps_behind_best >= 1_000 and log_info["val_count"] == 0)
        else f"skip={skipped}, 未创新低 {log_info['checks_since_best']}次 ({steps_behind_best:,} 步)"
        if log_info["val_count"]
        else f"skip={skipped}"
    )
    stability_status = (
        "ROLLBACK" if (log_info["has_nan"] or log_info["val_diverged"] or crashed)
        else "FAIL" if (skipped >= 3 or (not len_ok and metric_source))
        else "SUCCESS" if plateau
        else "USABLE" if (log_info["val_count"] or skipped == 0)
        else "PENDING"
    )

    checks: list[dict[str, Any]] = [
        {
            "key": "step",
            "label": "训练步数 step（当前 / 最优）",
            "value": step_display,
            "target": "≥ 10,000（正常/成功）",
            "status": step_status,
        },
        {
            "key": "scale_error_pct",
            "label": "尺度误差 scale_error_pct",
            "value": f"{scale_err:.2f}%" if scale_err is not None else None,
            "target": "<20% / <5% / <3%",
            "status": _metric_state(scale_err, THRESHOLDS["scale_error_pct"]),
        },
        {
            "key": "rel_ate_pct",
            "label": "轨迹误差 ATE/GT",
            "value": f"{rel_ate:.2f}%" if rel_ate is not None else None,
            "target": "<15% / <5% / <3%",
            "status": _metric_state(rel_ate, THRESHOLDS["rel_ate_pct"]),
        },
        {
            "key": "rpe_rot_deg",
            "label": "旋转误差 rpe_rot_deg",
            "value": f"{rpe_rot:.3f}°" if rpe_rot is not None else None,
            "target": "<2.0° / <0.5° / <0.5°",
            "status": _metric_state(rpe_rot, THRESHOLDS["rpe_rot_deg"]),
        },
        {
            "key": "stability",
            "label": "稳定性 / 收敛",
            "value": stability_val,
            "target": "无NaN；连续≥5次未创新低=平台期",
            "status": stability_status,
        },
    ]

    reasons: list[str] = []
    if manifests["val"] == 0:
        reasons.append("val_manifest 为空（验证指标偏乐观，建议先重建独立验证清单）")
    if manifests["overlap"] > 0:
        reasons.append(f"train/val 清单存在 {manifests['overlap']} 条重叠")
    if not ckpt_meta["exists"]:
        rel_ck = ckpt_p.relative_to(root).as_posix() if ckpt_p.is_relative_to(root) else str(ckpt_p)
        reasons.append(f"未找到权重: {rel_ck}")
    if eval_stale:
        reasons.append("当前验证报告对应的权重与 best.pt 不一致（报告已过期），建议重跑「跑验证集并判定」")
    if log_info["historical_nan"]:
        reasons.append("历史旧运行日志里曾有 NaN/Inf，但最新一次运行正常（已按最新段判定）")
    if skipped > 0:
        reasons.append(f"本轮存在 OOM/跳步记录 skip={skipped}（若持续增加需检查显存配置）")
    if steps_behind_best >= 20_000:
        reasons.append(
            f"当前步数 {current_step:,} 已比 best.pt ({best_step_int:,}) 多跑了 {steps_behind_best:,} 步未刷新最优，"
            "高度疑似已平台化或 LR 未退火（建议停训或切 stage2 降 LR）"
        )
    if all_eval_failed:
        reasons.append(f"验证报告中全部 {metrics.get('sequences')} 条序列均评测失败，请查看 batch_summary.json 的 error 字段")

    # Overall verdict + one-line action recommendation
    if log_info["has_nan"] or log_info["val_diverged"] or crashed:
        level = "ROLLBACK"
        if log_info["has_nan"]:
            reasons.append("最新训练段日志出现 NaN/Inf")
        if log_info["val_diverged"]:
            reasons.append(
                f"验证集发散（last={log_info['last_val_loss']} > 1.5×best={log_info['best_val_loss']}）"
            )
        if crashed:
            reasons.append(f"run_state 状态为 crashed：{state.get('error') or '请查看 logs/' + stage + '.log'}")
        action = "回滚到上一个正常 best.pt，排查脏 shard / OOM / 学习率"
    elif not metric_source or all_eval_failed:
        level = "PENDING"
        if not metric_source:
            reasons.append("尚无验证集评估报告（请运行 --eval-val 或指定 --batch-summary / --summary）")
        action = f"运行 python scripts/train/monitor/check_train_status.py --stage {stage} --eval-val"
    else:
        if eval_step_int is not None and eval_step_int < 10_000:
            reasons.append(f"被评测权重 step={eval_step_int:,} < 10,000（中间权重，不建议上线）")
        if not len_ok:
            reasons.append(f"length_ratio={len_ratio} 超出 [0.5, 2.0]")
        s_ok = scale_err is not None and scale_err < 3.0
        a_ok = rel_ate is not None and rel_ate < 3.0
        u_ok = (
            (eval_step_int is None or eval_step_int >= 10_000)
            and len_ok
            and scale_err is not None and scale_err < 5.0
            and rel_ate is not None and rel_ate < 5.0
            and rpe_rot is not None and rpe_rot < 0.5
        )
        m_ok = (
            len_ok
            and scale_err is not None and scale_err < 20.0
            and rel_ate is not None and rel_ate < 15.0
            and rpe_rot is not None and rpe_rot < 2.0
        )
        if u_ok and s_ok and a_ok and plateau:
            level = "SUCCESS"
            action = "停止训练，锁定当前 best.pt 并归档交付"
        elif u_ok:
            level = "USABLE"
            if plateau:
                action = "停止训练，已达正常可用且进入平台期（可交付）"
            elif stage == "stage1":
                action = "可交付；若需更低长程漂移，可继续或切 stage2 降 LR 退火"
            else:
                action = "已达正常可用，可继续观察直到平台期或直接交付"
        elif m_ok:
            level = "MINIMAL"
            if plateau and stage == "stage1":
                action = "stage1 已平台化但未达上线线，建议停掉当前 stage1，切 stage2 降 LR 或检查数据/标定"
            else:
                action = "继续训练，每 2k~5k step 重评一次"
        else:
            level = "FAIL"
            if plateau and stage == "stage1":
                action = "已平台化仍未达最低线，优先查标定/内参/数据质量，或切 stage2 降 LR"
            else:
                action = "继续训练（先确认标定与内参无误）"

    def _rel(p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return str(p)

    return {
        "stage": stage,
        "level": level,
        "label": LEVEL_LABELS[level],
        "action": action,
        "reasons": reasons,
        "checks": checks,
        "metrics": metrics,
        "metric_source": _rel(Path(metric_source)) if metric_source else None,
        "eval_stale": eval_stale,
        "step_info": {
            "current_step": current_step,
            "best_step": best_step_int,
            "latest_step_file": step_file_name,
            "latest_step_file_num": step_file_num,
            "run_state_step": state_step,
            "total_steps": total_steps,
            "steps_behind_best": steps_behind_best,
            "eval_step": eval_step_int,
            "plateau": plateau,
        },
        "ckpt": ckpt_meta,
        "run_state": {
            "status": run_status,
            "step": state_step,
            "total_steps": total_steps,
            "skipped_steps": skipped,
            "oom_events": int(state.get("oom_events") or 0),
        },
        "log": log_info,
        "manifests": manifests,
        "paths": {
            "ckpt": _rel(ckpt_p),
            "state": _rel(state_p),
            "log": _rel(log_p),
            "batch_summary": _rel(bs_p),
        },
    }


def _print_report(rep: dict[str, Any]) -> None:
    si = rep["step_info"]
    print(f"=== 训练验收判定 [{rep['stage']}] ===")
    print(f"  结论 : {rep['label']} ({rep['level']})")
    print(f"  建议 : {rep['action']}")
    if si["current_step"] is not None:
        tot = f" / {si['total_steps']:,}" if si["total_steps"] else ""
        best = f"{si['best_step']:,}" if si["best_step"] is not None else "—"
        sf = f" · 最新存档 {si['latest_step_file']}" if si["latest_step_file"] else ""
        print(f"  进度 : 当前 {si['current_step']:,}{tot} · best.pt @ {best}{sf}")
    if rep["metric_source"]:
        stale = "（已过期）" if rep.get("eval_stale") else ""
        print(f"  评测 : {rep['metric_source']}{stale}")
    print()
    print(f"  {'指标':28s} {'当前值':26s} {'标准 (最低/正常/成功)':26s} 状态")
    print("  " + "-" * 92)
    for c in rep["checks"]:
        val = "—" if c["value"] is None else str(c["value"])
        print(f"  {c['label']:28s} {val:26s} {c['target']:26s} {LEVEL_LABELS.get(c['status'], c['status'])}")
    if rep["reasons"]:
        print("\n  说明:")
        for r in rep["reasons"]:
            print(f"   - {r}")
    print(f"\n  清单 : train={rep['manifests']['train']}  val={rep['manifests']['val']}  overlap={rep['manifests']['overlap']}")
    if rep["log"]["exists"] and rep["log"]["val_count"]:
        lg = rep["log"]
        print(
            f"  日志 : best_val={lg['best_val_loss']} @ step={lg['best_val_step']}, "
            f"last={lg['last_val_loss']} @ step={lg['last_val_step']}, "
            f"未创新低={lg['checks_since_best']}次 ({lg['steps_since_best']:,} step)"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Concise training acceptance verdict for GCT-Small-VO.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--state", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--batch-summary", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None, help="Single trajectory_summary.json fallback.")
    parser.add_argument("--eval-val", action="store_true", help="Run batch_odometry.py on val_manifest first.")
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/val_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=None, help="Output root for --eval-val.")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    parser.add_argument("--out-json", type=Path, default=None, help="Save JSON report to file.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    ckpt_p = args.ckpt or (root / "outputs" / "gct_small_vo_v1" / args.stage / "best.pt")
    bs_p = args.batch_summary or (
        args.out_dir / "batch_summary.json"
        if args.out_dir
        else root / "outputs" / "odom" / f"{args.stage}_val" / "batch_summary.json"
    )

    if args.eval_val:
        out_root = args.out_dir or (root / "outputs" / "odom" / f"{args.stage}_val")
        vm = args.val_manifest if args.val_manifest.is_absolute() else (root / args.val_manifest)
        vm_data = _read_json(vm) or {}
        if not (vm_data.get("sequences") or []):
            print(f"[error] 验证清单为空或不存在: {vm}；请先运行 python scripts/dataset/convert/build_manifest.py --npz-dir data/processed", file=sys.stderr)
            return 2
        if not ckpt_p.is_file():
            print(f"[error] 未找到待评测权重: {ckpt_p}", file=sys.stderr)
            return 2
        cmd = [
            sys.executable,
            str(root / "scripts" / "test" / "odometry" / "batch_odometry.py"),
            "--ckpt", str(ckpt_p),
            "--manifest", str(vm),
            "--window", str(args.window),
            "--stride", str(args.stride),
            "--out-root", str(out_root),
        ]
        if not args.json:
            print("[eval] " + " ".join(cmd))
        rc = subprocess.call(cmd, cwd=str(root))
        if rc != 0:
            print(f"[warn] batch_odometry.py exited with code {rc}", file=sys.stderr)
        bs_p = out_root / "batch_summary.json"

    rep = evaluate_training_status(
        root,
        stage=args.stage,
        ckpt_path=ckpt_p,
        state_path=args.state,
        log_path=args.log,
        batch_summary_path=bs_p,
        summary_path=args.summary,
    )

    if args.out_json is not None:
        out_p = args.out_json if args.out_json.is_absolute() else (root / args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_report(rep)

    return 0 if rep["level"] in {"USABLE", "SUCCESS"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
