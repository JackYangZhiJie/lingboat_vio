#!/usr/bin/env python3
"""Diagnose why GCT-Small-VO training stalled or disagrees with GT, and suggest fixes.

Checks the actual codebase, config, shards, training log, and camera calibration:
  1. Un-reanchored world poses in dataset.py / vo_loss.py (L_abs_pose毒化)
  2. Missing LR decay / early stopping in train_distill.py
  3. train_distill.py total_steps ordering bug
  4. Unclipped far-depth values in linear L1 depth loss & missing teacher_special
  5. Image aspect ratio vs train_resolutions buckets (e.g. 1:1 square -> 16:9 crop)
  6. val_batches noise / train-val overlap / loss breakdown (abs vs rel vs depth)
  7. camera_calib.yaml placeholder intrinsics

Usage:
    python scripts/train/monitor/diagnose_vo_bottleneck.py --stage stage1
    python scripts/train/monitor/diagnose_vo_bottleneck.py --stage stage1 --write-config configs/train_distill_tuned.yaml
    python scripts/train/monitor/diagnose_vo_bottleneck.py --stage stage1 --json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

VAL_BREAKDOWN_RE = re.compile(
    r"\[val\]\s+step=(\d+)\s+loss=([0-9eE.+\-]+)"
    r"\s+abs=([0-9eE.+\-]+)\s+rel=([0-9eE.+\-]+)\s+depth=([0-9eE.+\-]+)"
)


def _add(findings: list[dict[str, str]], severity: str, title: str, detail: str, fix: str) -> None:
    findings.append({"severity": severity, "title": title, "detail": detail, "fix": fix})


def _check_code_patterns(root: Path, findings: list[dict[str, str]]) -> dict[str, Any]:
    info: dict[str, Any] = {}

    # 1. Check dataset.py pose re-anchoring to frame 0
    ds_p = root / "src" / "lingbot_mono_vo" / "data" / "dataset.py"
    if ds_p.is_file():
        src = ds_p.read_text(encoding="utf-8", errors="replace")
        has_reanchor = bool(
            re.search(r"inv\(.*pose|se3_inverse|T0_inv|pose_t\[0\]|reanchor_poses_to_first", src)
        )
        info["dataset_reanchors_pose"] = has_reanchor
        if not has_reanchor:
            _add(
                findings,
                "P0",
                "绝对位姿未重锚定到第 0 帧（dataset.py + vo_loss.py）",
                "dataset.py 直接返回原始世界系 pose_c2w_metric，但模型 empty_pose 初始化在原点单位阵，L_abs_pose 强迫单目网络去猜不可观的绝对世界坐标和绝对朝向。",
                "在 dataset.py（或 vo_loss._abs_pose_loss）将每段 clip 位姿先左乘 inv(T[0]) 对齐到首帧相机系，或把 lambda_abs_pose 降为 0.1~0.2、提高 lambda_rel_pose。",
            )

    # 2. Check train_distill.py LR scheduler & total_steps ordering
    tr_p = root / "scripts" / "train" / "run" / "train_distill.py"
    if not tr_p.is_file():
        tr_p = root / "scripts" / "train_distill.py"
    if tr_p.is_file():
        src = tr_p.read_text(encoding="utf-8", errors="replace")
        has_decay = bool(re.search(r"CosineAnnealing|cosine|lr_scheduler|StepLR|OneCycle", src))
        info["has_lr_decay"] = has_decay
        if not has_decay:
            _add(
                findings,
                "P0",
                "训练脚本缺少学习率退火（只有 warmup）",
                "train_distill.py 在 warmup 后保持恒定高 LR（stage1: backbone=5e-5, other=2e-4）跑满 50 万步，后期极易卡在平台期震荡，导致 best.pt 长期不刷新。",
                "短期：使用 --write-config 生成降 LR 配置并从 best.pt 切 stage2 续训；长期：在 train_distill.py 加入余弦退火（CosineAnnealingLR）。",
            )
        m_use = re.search(r"warmup_steps\s*=.*total_steps", src)
        m_def = re.search(r"^\s*total_steps\s*=\s*int\(stage_cfg", src, re.M)
        if m_use and m_def and m_use.start() < m_def.start():
            info["total_steps_order_bug"] = True
            _add(
                findings,
                "P0",
                "train_distill.py 存在 total_steps 先引用后定义 Bug",
                "warmup_steps 计算早于 total_steps = int(stage_cfg['steps'])，直接运行该版本会触发 UnboundLocalError。",
                "将 total_steps = int(stage_cfg['steps']) 移到 warmup_steps 计算之前。",
            )

    # 3. Check vo_loss.py depth clipping / linear L1
    vl_p = root / "src" / "lingbot_mono_vo" / "losses" / "vo_loss.py"
    if vl_p.is_file():
        src = vl_p.read_text(encoding="utf-8", errors="replace")
        uses_log_or_clamp = bool(re.search(r"log\(|max_depth|depth_gt\.clamp|safe_gt\.clamp", src))
        info["depth_loss_clipped_or_log"] = uses_log_or_clamp
        if not uses_log_or_clamp:
            _add(
                findings,
                "P1",
                "深度损失未做截断或对数化（vo_loss.py）",
                "_conf_depth_loss 使用线性 L1 绝对误差 |pred - gt|，100~200m 的远景/天空边缘像素梯度权重是 1m 近景地面的上百倍，会拉歪骨干特征与尺度。",
                "对 depth_gt > 50m（或 >80m）置无效，或改用 log-depth L1 / silog loss，或先下调 lambda_depth。",
            )

    return info


def _sample_shards(root: Path, max_shards: int = 3) -> list[Path]:
    for mf_name in ("train_manifest.json", "val_manifest.json"):
        mf = root / "data" / "processed" / mf_name
        if mf.is_file():
            try:
                seqs = json.loads(mf.read_text(encoding="utf-8")).get("sequences") or []
                paths = []
                for x in seqs:
                    p = Path(x["path"] if isinstance(x, dict) else str(x))
                    if not p.is_absolute():
                        p = root / p
                    if p.is_file():
                        paths.append(p)
                if paths:
                    return paths[:max_shards]
            except (OSError, ValueError):
                pass
    proc = root / "data" / "processed"
    if proc.is_dir():
        return sorted(proc.glob("*.npz"))[:max_shards]
    return []


def _check_shards(root: Path, train_cfg: dict[str, Any], findings: list[dict[str, str]], max_shards: int) -> dict[str, Any]:
    shards = _sample_shards(root, max_shards=max_shards)
    stats: dict[str, Any] = {"sampled_shards": len(shards), "details": []}
    if not shards:
        _add(findings, "P1", "本地未找到训练 shard 可供抽检", "data/processed/ 下无可用 .npz 或清单指向文件不在当前目录。", "请在训练服务器上运行本脚本抽检真实 shard。")
        return stats

    buckets = (train_cfg.get("data") or {}).get("train_resolutions") or []
    bucket_ratios = [float(w) / float(h) for h, w in buckets if h and w]
    any_unanchored = False
    any_far_depth = False
    any_aspect_mismatch = False
    any_no_teacher_tok = False
    any_scale_invalid = False

    for p in shards:
        try:
            with np.load(str(p), allow_pickle=False) as d:
                if "pose_c2w_metric" not in d.files:
                    continue
                T = np.asarray(d["pose_c2w_metric"], dtype=np.float64)
                t0_norm = float(np.linalg.norm(T[0, :3, 3]))
                r_err = float(np.degrees(np.arccos(np.clip((np.trace(T[0, :3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
                t_span = float(np.linalg.norm(T[:, :3, 3].max(axis=0) - T[:, :3, 3].min(axis=0)))
                has_tok = "teacher_special" in d.files
                sv = bool(np.asarray(d["scale_valid"]).item()) if "scale_valid" in d.files else True
                d_max = d_med = None
                if "depth_metric" in d.files:
                    dm = np.asarray(d["depth_metric"], dtype=np.float32)
                    valid = np.isfinite(dm) & (dm > 0)
                    if valid.any():
                        d_max = float(np.max(dm[valid]))
                        d_med = float(np.median(dm[valid]))
                img_hw = None
                aspect = None
                if "images" in d.files:
                    img_hw = [int(d["images"].shape[1]), int(d["images"].shape[2])]
                    aspect = img_hw[1] / float(max(img_hw[0], 1))
                stats["details"].append(
                    {
                        "name": p.name,
                        "frames": int(len(T)),
                        "t0_offset_m": round(t0_norm, 2),
                        "r0_offset_deg": round(r_err, 1),
                        "traj_span_m": round(t_span, 1),
                        "depth_med_m": round(d_med, 2) if d_med is not None else None,
                        "depth_max_m": round(d_max, 1) if d_max is not None else None,
                        "scale_valid": sv,
                        "has_teacher_special": has_tok,
                        "img_hw": img_hw,
                    }
                )
                if t0_norm > 1.0 or r_err > 15.0 or t_span > 30.0:
                    any_unanchored = True
                if d_max is not None and d_max > 80.0:
                    any_far_depth = True
                if not has_tok:
                    any_no_teacher_tok = True
                if not sv:
                    any_scale_invalid = True
                if aspect is not None and bucket_ratios and min(abs(aspect - br) / br for br in bucket_ratios) > 0.25:
                    any_aspect_mismatch = True
        except Exception:  # noqa: BLE001
            continue

    if any_unanchored:
        _add(
            findings,
            "P0",
            "实测 shard 位姿不在首帧坐标系（跨度大/起点偏移）",
            "抽检发现首帧平移/旋转明显偏离原点单位阵，或轨迹跨度 >30m；配合未重锚定的 dataset.py 会直接放大 L_abs_pose 噪声。",
            "务必先修复 dataset.py / vo_loss.py 的首帧 SE(3) 对齐，或在重训前检查分片坐标系。",
        )
    if any_far_depth:
        _add(
            findings,
            "P1",
            "实测 shard 存在超远深度值（>80m）",
            "抽检到 depth_metric 最大值超过 80m（常见于 TartanGround 远景），远大于中位数 1~5m，线性 L1 深度损失会被远景主导。",
            "训练前将深度裁剪至 [0.1, 50m] 或在 vo_loss.py 改用 log-depth L1。",
        )
    if any_aspect_mismatch:
        _add(
            findings,
            "P1",
            "训练图像宽高比与分辨率桶严重不匹配",
            "例如 640×640（1:1）被中心裁剪成 16:9（如 252×448）会切掉近 44% 垂直视野（地面和近景线索丢失）。",
            "在 train_resolutions 增加接近原始比例的桶（如 1:1 可加 [280, 280] / [336, 336]），避免过度裁切。",
        )
    if any_no_teacher_tok:
        _add(
            findings,
            "P2",
            "shard 不含 teacher_special（token 蒸馏自动跳过）",
            "lingbot-map-2.0 产物无 6×2048 聚合 token，loss_token_distill 未实际生效；配置中保持 lambda_token_distill=0 即可。",
            "将 configs/train_distill.yaml 的 lambda_token_distill 改为 0，避免误解。",
        )
    if any_scale_invalid:
        _add(
            findings,
            "P1",
            "存在 scale_valid=False 的 shard",
            "无有效米制尺度的序列会触发归一化分支，比例过高会导致米制尺度收敛困难。",
            "检查并剔除/重标定 scale_valid=False 比例过高的片段。",
        )
    return stats


def _check_config_and_calib(root: Path, train_cfg: dict[str, Any], stage: str, findings: list[dict[str, str]]) -> None:
    ckpt_cfg = train_cfg.get("checkpointing") or {}
    val_batches = int(ckpt_cfg.get("val_batches", 4))
    if val_batches <= 4:
        _add(
            findings,
            "P2",
            f"验证批数过小（val_batches={val_batches}）",
            "每次验证仅采样 4 个单序列 clip 且固定最小分辨率桶，噪声很大，容易误选 best.pt 或误判平台期。",
            "建议将 checkpointing.val_batches 提到 16~24（验证耗时仍可控）。",
        )
    lam_tok = float((train_cfg.get("loss") or {}).get("lambda_token_distill", 0))
    if lam_tok > 0:
        _add(
            findings,
            "P2",
            f"lambda_token_distill={lam_tok} 与 2.0 教师不匹配",
            "lingbot-map-2.0 不输出 2048 维 token，该项会被自动跳过，建议显式置 0。",
            "使用 --write-config 自动置为 0.0。",
        )
    st_cfg = (train_cfg.get("curriculum") or {}).get(stage) or {}
    if stage == "stage1" and int(st_cfg.get("steps", 0)) >= 300_000:
        _add(
            findings,
            "P2",
            f"stage1.steps={st_cfg.get('steps')} 偏大（无 LR 退火时易空转）",
            "100G 视频约每 1,000 step 过一遍帧量；无退火时跑 30w~50w 步很容易进入无效震荡。",
            "建议在达平台期后切 stage2（seq_len 32→128，降 LR）并用 check_train_status.py 验收早停。",
        )
    calib_p = root / "configs" / "camera_calib.yaml"
    if calib_p.is_file():
        cb = yaml.safe_load(calib_p.read_text(encoding="utf-8")) or {}
        cam = cb.get("camera") or {}
        fx, fy = float(cam.get("fx", 0) or 0), float(cam.get("fy", 0) or 0)
        if abs(fx - 615.0) < 1e-3 and abs(fy - 615.0) < 1e-3:
            _add(
                findings,
                "P1",
                "camera_calib.yaml 仍是默认占位参数",
                f"fx={fx}, fy={fy}。自拍视频/实车推理时，错内参会直接导致轨迹尺度和转弯比例严重失真。",
                "先完成棋盘格标定，在 WebUI「参数配置」中保存真实相机内参 (fx, fy, cx, cy)。",
            )


def _check_log_breakdown(root: Path, stage: str, findings: list[dict[str, str]]) -> dict[str, Any]:
    log_p = root / "logs" / f"{stage}.log"
    if not log_p.is_file():
        return {"exists": False}
    rows: list[tuple[int, float, float, float, float]] = []
    with log_p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = VAL_BREAKDOWN_RE.search(line)
            if m:
                vals = [float(m.group(i)) for i in range(2, 6)]
                if all(math.isfinite(v) for v in vals):
                    rows.append((int(m.group(1)), *vals))
    if len(rows) < 2:
        return {"exists": True, "val_rows": len(rows)}
    last = rows[-1]
    dominant = max(("abs", last[2]), ("rel", last[3]), ("depth", last[4]), key=lambda x: x[1])
    if last[2] > 0.3 and last[2] > last[3]:
        _add(
            findings,
            "P1",
            f"日志显示验证损失被 abs 项主导（abs={last[2]:.3f} > rel={last[3]:.3f}）",
            "绝对位姿误差居高不下，典型表现为未做首帧重锚定或尺度未收敛。",
            "优先修复 dataset.py / vo_loss.py 首帧对齐，再继续训练。",
        )
    return {
        "exists": True,
        "val_rows": len(rows),
        "latest": {"step": last[0], "loss": last[1], "abs": last[2], "rel": last[3], "depth": last[4]},
        "dominant_term": dominant[0],
    }


def build_tuned_config(train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Generate a conservative, safer tuning YAML without mutating the original."""
    cfg = copy.deepcopy(train_cfg)
    loss = cfg.setdefault("loss", {})
    # Reduce noisy abs pose domination (until dataset re-anchor patch is applied) and disable unused token term
    loss["lambda_abs_pose"] = 0.2
    loss["lambda_rel_pose"] = 3.0
    loss["lambda_depth"] = 0.25
    loss["lambda_token_distill"] = 0.0
    loss["pure_rot_trans_weight"] = 4.0

    cur = cfg.setdefault("curriculum", {})
    if "stage1" in cur:
        cur["stage1"]["lr_backbone"] = 2.0e-5
        cur["stage1"]["lr_other"] = 8.0e-5
        cur["stage1"]["steps"] = min(int(cur["stage1"].get("steps", 150000)), 200000)
    if "stage2" in cur:
        cur["stage2"]["lr_backbone"] = 1.0e-5
        cur["stage2"]["lr_other"] = 4.0e-5
        cur["stage2"]["steps"] = 60000

    ckpt = cfg.setdefault("checkpointing", {})
    ckpt["val_batches"] = 16
    ckpt["val_every_steps"] = 500
    return cfg


def diagnose(root: Path, *, stage: str = "stage1", max_shards: int = 3) -> dict[str, Any]:
    root = root.resolve()
    cfg_p = root / "configs" / "train_distill.yaml"
    train_cfg = (yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}) if cfg_p.is_file() else {}
    findings: list[dict[str, str]] = []
    code_info = _check_code_patterns(root, findings)
    shard_info = _check_shards(root, train_cfg, findings, max_shards=max_shards)
    _check_config_and_calib(root, train_cfg, stage, findings)
    log_info = _check_log_breakdown(root, stage, findings)

    order = {"P0": 0, "P1": 1, "P2": 2}
    findings.sort(key=lambda x: order.get(x["severity"], 9))
    counts = {k: sum(1 for f in findings if f["severity"] == k) for k in ("P0", "P1", "P2")}
    return {
        "stage": stage,
        "summary": counts,
        "findings": findings,
        "code": code_info,
        "shards": shard_info,
        "log": log_info,
    }


def _print_report(rep: dict[str, Any]) -> None:
    s = rep["summary"]
    print(f"=== VO 瓶颈诊断 [{rep['stage']}] : P0={s['P0']}  P1={s['P1']}  P2={s['P2']} ===")
    for i, f in enumerate(rep["findings"], 1):
        print(f"\n[{f['severity']}] {i}. {f['title']}")
        print(f"  原因: {f['detail']}")
        print(f"  建议: {f['fix']}")
    if rep["shards"]["details"]:
        print("\n--- 抽检 shard ---")
        for d in rep["shards"]["details"]:
            print(
                f"  {d['name']}: N={d['frames']} t0_off={d['t0_offset_m']}m r0={d['r0_offset_deg']}° "
                f"span={d['traj_span_m']}m depth_med/max={d['depth_med_m']}/{d['depth_max_m']}m "
                f"hw={d['img_hw']} scale_valid={d['scale_valid']} tok={d['has_teacher_special']}"
            )
    if rep["log"].get("latest"):
        lt = rep["log"]["latest"]
        print(f"\n--- 最新 val 拆解 (主导项: {rep['log']['dominant_term']}) ---")
        print(f"  step={lt['step']} loss={lt['loss']:.4f} abs={lt['abs']:.4f} rel={lt['rel']:.4f} depth={lt['depth']:.4f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose GCT-Small-VO training bottlenecks & emit tuned YAML.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    parser.add_argument("--max-shards", type=int, default=3)
    parser.add_argument("--write-config", type=Path, default=None, help="Write a safer tuned YAML (never overwrites train_distill.yaml).")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    rep = diagnose(root, stage=args.stage, max_shards=args.max_shards)

    if args.write_config is not None:
        cfg_p = root / "configs" / "train_distill.yaml"
        base_cfg = (yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}) if cfg_p.is_file() else {}
        tuned = build_tuned_config(base_cfg)
        out_p = args.write_config if args.write_config.is_absolute() else (root / args.write_config)
        if out_p.resolve() == cfg_p.resolve():
            print("[error] 拒绝直接覆盖 configs/train_distill.yaml，请另存为新文件名（如 configs/train_distill_tuned.yaml）", file=sys.stderr)
            return 2
        out_p.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Auto-generated conservative tuning config by scripts/train/monitor/diagnose_vo_bottleneck.py\n"
            "# Key changes: lower LR, boost rel_pose vs abs_pose, lower unclipped depth weight,\n"
            "# disable unused token distill, raise val_batches to 16.\n"
        )
        out_p.write_text(header + yaml.safe_dump(tuned, allow_unicode=True, sort_keys=False), encoding="utf-8")
        rep["written_config"] = str(out_p)
        if not args.json:
            print(f"\n[ok] 已生成调优配置: {out_p}")
            print(f"     使用示例: python scripts/train/run/train_distill.py --train-config {out_p.name if out_p.parent == root else args.write_config} --stage stage2 --resume outputs/gct_small_vo_v1/stage1/best.pt")

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_report(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
