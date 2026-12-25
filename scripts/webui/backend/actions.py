"""Strict allowlist command builder wrapping the modular CLI scripts."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

try:
    from .common import choice, rel_str, safe_num, safe_rel, safe_seq
except ImportError:
    from common import choice, rel_str, safe_num, safe_rel, safe_seq


def build_command(
    action_id: str,
    params: dict[str, Any],
    root: Path,
    python_exe: str | None = None,
) -> tuple[list[str], str, bool]:
    """Build a strictly validated ``(argv, label, uses_gpu)`` tuple for an allowlisted action."""
    py, p = python_exe or sys.executable, params or {}

    if action_id == "doctor":
        return [py, "scripts/ops/check/doctor.py"] + (["--skip-teacher"] if p.get("skip_teacher") else []), "环境与目录体检", False
    if action_id == "gpu_guard":
        return [py, "scripts/ops/check/gpu_guard.py"], "GPU 状态自检", False
    if action_id == "check_raw":
        return [py, "scripts/dataset/download/check_raw_datasets.py"], "原始数据集体检", False

    if action_id == "stage_extract":
        ds = choice(p.get("dataset"), {"all", "tartanground", "grandtour", "tum_rgbd"}, "dataset", "all")
        argv = [py, "datasets/train/stage.py", "--dataset", ds]
        raw_only = p.get("only")
        tokens = (
            [str(t).strip() for t in raw_only if str(t).strip()]
            if isinstance(raw_only, list)
            else [t.strip() for t in str(raw_only or "").split() if t.strip()]
        )
        if tokens:
            for tok in tokens:
                if ".." in tok or "\x00" in tok or tok.startswith("-"):
                    raise ValueError(f"非法过滤词: {tok}")
            argv += ["--only", *tokens]
        elif p.get("list_unextracted"):
            argv.append("--list-unextracted")
        elif p.get("all_unextracted"):
            argv.append("--all-unextracted")
        if p.get("overwrite"):
            argv.append("--overwrite")
        if p.get("no_test_sources"):
            argv.append("--no-test-sources")
        if p.get("dry_run"):
            argv.append("--dry-run")
        return argv, f"解压数据集 ({len(tokens)} 项)" if tokens else f"解压数据集 ({ds})", False

    if action_id == "manage_convert":
        ds = choice(p.get("dataset"), {"all", "tartanground", "tum_rgbd", "grandtour"}, "dataset", "all")
        argv = [py, "scripts/dataset/convert/manage_shards.py", "--dataset", ds, "--all"]
        if p.get("no_split"):
            argv.append("--no-split")
        if p.get("dry_run"):
            argv.append("--dry-run")
        return argv, f"批量转换缺失 Shard ({ds})", False

    if action_id == "convert_tartan":
        seq = safe_seq(p.get("seq"))
        argv = [py, "scripts/dataset/convert/convert_tartan_gt.py", "--seq-dir", rel_str(root, p.get("seq_dir")), "--seq", seq]
        if (fps := safe_num(p.get("frames_per_shard"), 600, lo=0, hi=10000, as_int=True)) > 0:
            argv += ["--frames-per-shard", str(fps)]
        if p.get("overwrite"):
            argv.append("--overwrite")
        if p.get("dry_run"):
            argv.append("--dry-run")
        return argv, f"转换 Shard ({seq})", False

    if action_id == "extract_frames_ds":
        ds = choice(p.get("dataset"), {"tartanground", "grandtour"}, "dataset", "tartanground")
        seq = safe_seq(p.get("seq"))
        argv = [py, "scripts/dataset/frames/extract_dataset_frames.py", "--dataset", ds, "--src", rel_str(root, p.get("src")), "--seq", seq]
        if (stride := safe_num(p.get("stride"), 1, lo=1, hi=100, as_int=True)) > 1:
            argv += ["--stride", str(stride)]
        if (mf := safe_num(p.get("max_frames"), 0, lo=0, hi=100000, as_int=True)) > 0:
            argv += ["--max-frames", str(mf)]
        if p.get("overwrite"):
            argv.append("--overwrite")
        return argv, f"整理教师帧 ({seq})", False

    if action_id == "prepare_teacher":
        seq = safe_seq(p.get("seq"))
        env = safe_seq(p.get("conda_env") if p.get("conda_env") is not None else "lingbot-map2", allow_empty=True)
        kd = safe_num(p.get("known_distance"), 0.0, lo=0.0, hi=100000.0)
        so = safe_num(p.get("split_over"), 800, lo=0, hi=100000, as_int=True)
        sp = safe_num(p.get("split_part_size"), 700, lo=32, hi=1024, as_int=True)
        ov = safe_num(p.get("segment_overlap"), 60, lo=0, hi=500, as_int=True)
        dry = bool(p.get("dry_run"))
        argv = [py, "scripts/dataset/convert/prepare_all.py", "--only", seq, "--conda-env", env]
        if kd > 0:
            argv += ["--known-distance", f"{kd:g}"]
        if (mdm := str(p.get("metric_depth_model") or "").strip()):
            argv += ["--metric-depth-model", mdm]
        if so > 0:
            argv += ["--split-over", str(so), "--split-part-size", str(sp), "--segment-overlap", str(ov)]
        for flag in ("no_manifest", "skip_teacher", "overwrite", "dry_run"):
            if p.get(flag):
                argv.append("--" + flag.replace("_", "-"))
        return argv, f"{'预览切段' if dry else '跑教师+Shard'} ({seq})", not dry

    if action_id == "stitch_teacher":
        prefix = safe_seq(p.get("prefix") or p.get("seq"))
        proc_dir = root.resolve() / "data" / "processed"
        pat = re.compile(rf"^{re.escape(prefix)}_p(\d+)\.npz$")
        parts = sorted(
            ((int(m.group(1)), f) for f in (proc_dir.glob(f"{prefix}_p*.npz") if proc_dir.is_dir() else ()) if (m := pat.match(f.name))),
            key=lambda x: x[0],
        )
        single = proc_dir / f"{prefix}.npz"
        gt_ref = str(p.get("gt_reference") or "").strip()
        out_dir = rel_str(root, p.get("out_dir") or "data/processed", must_exist=False)
        if parts:
            inputs = [f.relative_to(root.resolve()).as_posix() for _, f in parts]
            ov = safe_num(p.get("overlap"), 60, lo=0, hi=500, as_int=True)
            out_prefix, label = prefix, f"锚定拼接教师 ({prefix})"
        elif single.is_file():
            if not gt_ref:
                raise ValueError(f"检测到单段未切分 shard（{single.name}），无需拼接；如需对齐到 GT，请先填写「④ GT 参考轨迹」")
            inputs = [single.relative_to(root.resolve()).as_posix()]
            ov = 3  # stitch_trajectories.py requires MIN_OVERLAP >= 3 and len(poses) > overlap; unused with 1 segment.
            # Never overwrite the raw full shard (images/depth) with a pose-only npz.
            out_prefix, label = f"{prefix}_anchored", f"单段锚定教师 ({prefix}_anchored)"
        else:
            raise ValueError(f"未找到教师 shard: data/processed/{prefix}_p*.npz 或 {prefix}.npz（请先执行步骤 ③）")
        sw = safe_num(p.get("smooth_window"), 0, lo=0, hi=101, as_int=True)
        argv = [py, "scripts/dataset/teacher/stitch_trajectories.py", "--inputs", *inputs, "--overlap", str(ov)]
        if gt_ref:
            gt_path = safe_rel(root, gt_ref, must_exist=False)
            if not gt_path.is_file():
                raise ValueError(f"GT 轨迹尚不存在：{gt_ref}。请先点击「导出 GT」生成后再执行「④ 锚定拼接」。")
            argv += ["--gt-reference", gt_path.relative_to(root.resolve()).as_posix()]
            if p.get("anchor_to_gt", True):
                argv.append("--anchor-to-gt")
        argv += ["--smooth-window", str(sw), "--out", out_dir, "--prefix", out_prefix]
        return argv, label, False

    if action_id == "manage_rebuild":
        vr = safe_num(p.get("val_ratio"), 0.2, lo=0.0, hi=0.9)
        argv = [py, "scripts/dataset/convert/manage_shards.py", "--rebuild-manifest", "--val-ratio", f"{vr:g}"]
        if p.get("no_split"):
            argv.append("--no-split")
        if p.get("dry_run"):
            argv.append("--dry-run")
        return argv, "重建 train/val 清单", False

    if action_id == "build_manifest":
        vr = safe_num(p.get("val_ratio"), 0.2, lo=0.0, hi=0.9)
        argv = [py, "scripts/dataset/convert/build_manifest.py", "--npz-dir", "data/processed", "--val-ratio", f"{vr:g}"]
        if (pat := str(p.get("pattern") or "").strip()):
            if ".." in pat or "/" in pat or "\\" in pat:
                raise ValueError(f"非法 pattern: {pat}")
            argv += ["--pattern", pat]
        return argv, "按 pattern 重建清单", False

    if action_id == "train_distill":
        stage = choice(p.get("stage"), {"stage1", "stage2"}, "stage", "stage1")
        argv = [py, "scripts/train/run/train_distill.py", "--stage", stage, "--log-file", f"logs/{stage}.log"]
        if (res := str(p.get("resume") or "").strip()):
            argv += ["--resume", rel_str(root, res)]
        return argv, f"蒸馏训练 ({stage})", True

    if action_id == "check_train_status":
        stage = choice(p.get("stage"), {"stage1", "stage2"}, "stage", "stage1")
        eval_val = bool(p.get("eval_val"))
        argv = [py, "scripts/train/monitor/check_train_status.py", "--stage", stage]
        if (ckpt := str(p.get("ckpt") or "").strip()):
            argv += ["--ckpt", rel_str(root, ckpt)]
        if (bs := str(p.get("batch_summary") or "").strip()):
            argv += ["--batch-summary", rel_str(root, bs)]
        if eval_val:
            argv.append("--eval-val")
            if (vm := str(p.get("val_manifest") or "").strip()):
                argv += ["--val-manifest", rel_str(root, vm)]
        return argv, f"{'验证集评测+验收' if eval_val else '训练快速体检'} ({stage})", eval_val

    if action_id == "diagnose_bottleneck":
        stage = choice(p.get("stage"), {"stage1", "stage2"}, "stage", "stage1")
        argv = [py, "scripts/train/monitor/diagnose_vo_bottleneck.py", "--stage", stage]
        wc = str(p.get("write_config") or "").strip()
        if wc:
            out_rel = rel_str(root, wc, must_exist=False)
            if out_rel == "configs/train_distill.yaml":
                raise ValueError("拒绝覆盖原 configs/train_distill.yaml，请使用新文件名")
            argv += ["--write-config", out_rel]
        return argv, f"{'生成调优配置' if wc else 'VO 瓶颈诊断'} ({stage})", False

    if action_id == "check_teacher_gt":
        seq = safe_seq(p.get("seq"), allow_empty=True)
        out_name = safe_seq(p.get("report_name") or seq or "all_runs")
        argv = [py, "scripts/dataset/validate/check_teacher_vs_dataset_gt.py"]
        if seq:
            argv += ["--seq", seq]
        if (smp := safe_num(p.get("sample"), 0, lo=0, hi=100000, as_int=True)) > 0:
            argv += ["--sample", str(smp)]
        if (gt_d := str(p.get("gt_dir") or "").strip()):
            argv += ["--gt-dir", rel_str(root, gt_d)]
        prefer = choice(p.get("prefer"), {"auto", "slices", "full"}, "prefer", "auto")
        if prefer != "auto":
            argv += ["--prefer", prefer]
        argv += ["--report-dir", f"reports/{out_name}"]
        return argv, f"GT vs 教师校验 ({seq or '全部'})", False

    if action_id == "render_report":
        jp = rel_str(root, p.get("json") or "scripts/reports/data/report.json")
        cp = rel_str(root, p.get("csv") or "scripts/reports/data/per_frame_full.csv")
        default_out = str(Path(jp).parent.parent) if Path(jp).parent.name == "data" else "scripts/reports"
        od = rel_str(root, p.get("out_dir") or default_out, must_exist=False)
        lang = choice(p.get("chart_lang"), {"auto", "zh", "en"}, "chart_lang", "auto")
        return [
            py, "scripts/dataset/validate/report_teacher_vs_gt.py",
            "--json", jp, "--csv", cp, "--out-dir", od, "--chart-lang", lang,
        ], f"离线重绘报告 ({Path(od).name})", False

    if action_id == "video_odom":
        vid, ckpt = rel_str(root, p.get("video")), rel_str(root, p.get("ckpt"))
        src = choice(p.get("source"), {"auto", "images", "shard"}, "source", "images")
        mode = choice(p.get("mode"), {"incremental", "window"}, "mode", "incremental")
        fps = safe_num(p.get("fps"), 10.0, lo=0.5, hi=120.0)
        argv = [py, "scripts/test/odometry/video_to_odometry.py", vid, "--ckpt", ckpt, "--source", src, "--mode", mode, "--fps", f"{fps:g}"]
        if (sf := str(p.get("scale_factor") or "").strip()):
            argv += ["--scale-factor", f"{safe_num(sf, 1.0, lo=0.05, hi=20.0):g}"]
        if (ms := str(p.get("max_segment_frames") or "").strip()):
            argv += ["--max-segment-frames", str(safe_num(ms, 0, lo=0, hi=1024, as_int=True))]
        for flag in ("t_base_cam", "keyframe_gating", "overwrite", "dry_run"):
            if p.get(flag):
                argv.append("--" + flag.replace("_", "-"))
        return argv, f"纯模型视频里程计 ({Path(vid).stem})", False

    if action_id == "auto_odom":
        vid, ckpt = rel_str(root, p.get("video")), rel_str(root, p.get("ckpt"))
        env = safe_seq(p.get("conda_env") or "lingbot-map2")
        fps = safe_num(p.get("fps"), 10.0, lo=0.5, hi=120.0)
        argv = [py, "scripts/test/odometry/auto_odometry.py", vid, "--ckpt", ckpt, "--conda-env", env, "--fps", f"{fps:g}"]
        if (sf := str(p.get("scale_factor") or "").strip()):
            argv += ["--scale-factor", f"{safe_num(sf, 1.0, lo=0.05, hi=20.0):g}"]
        if (ms := str(p.get("max_segment_frames") or "").strip()):
            argv += ["--max-segment-frames", str(safe_num(ms, 0, lo=0, hi=1024, as_int=True))]
        for flag in ("whole", "skip_teacher", "t_base_cam", "keyframe_gating", "overwrite", "dry_run"):
            if p.get(flag):
                argv.append("--" + flag.replace("_", "-"))
        return argv, f"教师+模型对比 ({Path(vid).stem})", True

    if action_id == "plot_gt":
        src = safe_seq(p.get("source"))
        return [py, rel_str(root, f"datasets/test/{src}/plot_gt_odometry.py")], f"导出测试源 GT ({src})", False

    if action_id == "plot_model":
        src = safe_seq(p.get("source"))
        argv = [py, rel_str(root, f"datasets/test/{src}/plot_model_odometry.py"), "--ckpt", rel_str(root, p.get("ckpt"))]
        if p.get("rerun"):
            argv.append("--rerun")
        return argv, f"测试源模型单图 ({src})", False

    if action_id == "plot_route":
        src = safe_seq(p.get("source"))
        argv = [py, "datasets/test/plot_route_map.py", src, "--ckpt", rel_str(root, p.get("ckpt"))]
        if (t := str(p.get("teacher") or "").strip()):
            argv += ["--teacher", rel_str(root, t)]
        return argv, f"测试源路线图 ({src})", False

    if action_id == "eval_se3":
        return [
            py, "scripts/test/eval/eval_se3_metric.py",
            "--pred-npz", rel_str(root, p.get("pred_npz")),
            "--gt-npz", rel_str(root, p.get("gt_npz")),
        ], "严格 SE(3) 评测", False

    raise ValueError(f"不支持的操作: {action_id}")
