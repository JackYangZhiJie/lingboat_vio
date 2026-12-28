#!/usr/bin/env python3
"""One command: video -> segmented frames -> teacher -> shards -> odometry -> stitch.

This is a thin orchestrator (same style as ``prepare_all.py``): it never
re-implements the pipeline, it just calls the existing scripts in order.

    data/videos/<seq>.mp4
        -> extract_frames.py --split-size 1024 --overlap 60    (data/frames/<seq>_p1..)
        -> run_teacher.py --seq <seq>_pN                       (teacher outputs)
        -> convert_v2_npz.py                                   (data/processed/<seq>_pN.npz)
        -> run_odometry.py --images <frames> --gt-shard <shard> (outputs/odom_teacher/<seq>_pN/trajectory.npz)
        -> stitch_trajectories.py --overlap 60                 (outputs/odom_teacher/<seq>/trajectory.*)
        -> plot_trajectory.py                                  (outputs/odom_teacher/<seq>/teacher_vs_model.{png,json})

The student model always consumes the same deployment inputs as
``video_to_odometry.py``: raw frames + ``camera_calib.yaml``.  The teacher shard
is passed only as ``--gt-shard`` (teacher pseudo-GT + metrics), so for the same
video/checkpoint/calibration/runtime flags the model trajectory in
``teacher_vs_model.png`` is identical to the standalone ``model_odometry.png``
(single-pass ``--whole`` / one segment).

Outputs live under ``--out-root outputs/odom_teacher`` by default so the diagnostic
(teacher + model) run never overwrites the model-only delivery run in ``outputs/odom``.
It also produces exactly one figure: ``teacher_vs_model.png`` (no duplicate ``trajectory.png``).

Policy: prefer one whole stream (``--whole``) whenever the clip fits the teacher
capacity (1024 persistent frames). Segmentation is a crash-recovery envelope,
not an accuracy feature: every joint costs one extra scale estimate and a
memory reset. See docs/09 §4.

Usage:
    python scripts/test/odometry/auto_odometry.py seq_0002 --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
        --conda-env lingbot-map2 --known-distance 10.0 --dry-run

    python scripts/test/odometry/auto_odometry.py seq_0002 --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
        --conda-env lingbot-map2 --metric-depth-model yolo26n-depth.pt --t-base-cam
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
FRAMES_SCRIPTS = ROOT / "scripts" / "dataset" / "frames"
TEACHER_SCRIPTS = ROOT / "scripts" / "dataset" / "teacher"
CONVERT_SCRIPTS = ROOT / "scripts" / "dataset" / "convert"
PLOT_SCRIPTS = ROOT / "scripts" / "test" / "plot"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibration_config import resolve_runtime_options  # noqa: E402


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path)


def resolve_video(token: str, videos_dir: Path) -> Path:
    path = Path(token)
    if path.is_file():
        return path.resolve()
    for suffix in (".mp4", ".mov", ".avi", ".mkv"):
        candidate = videos_dir / f"{token}{suffix}"
        if candidate.is_file():
            return candidate.resolve()
    raise SystemExit(
        f"[error] 找不到视频: {token}\n"
        f"        先放到 {videos_dir}/<seq>.mp4，或直接传视频路径"
    )


def list_parts(frames_root: Path, seq: str) -> list[Path]:
    parts: list[Path] = []
    index = 1
    while (frames_root / f"{seq}_p{index}").is_dir():
        parts.append(frames_root / f"{seq}_p{index}")
        index += 1
    return parts


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def has_frames(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in folder.iterdir())


def count_frames(folder: Path) -> int:
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _md5(path: Path, block: int = 1 << 16) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_overlap(prev_dir: Path, next_dir: Path, max_check: int = 64) -> int | None:
    """Infer the real overlap by comparing the tail of ``prev_dir`` with the head of ``next_dir``.

    Split scripts copy the shared frames, so bytes are identical. This matters when
    re-running an old 300/8 split after the defaults changed to 1024/60: stitching
    with the wrong overlap silently destroys the alignment.
    """
    prev_files = sorted(p for p in prev_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    next_files = sorted(p for p in next_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    limit = min(max_check, len(prev_files), len(next_files))
    if limit < 3:
        return None
    prev_hashes = [_md5(p) for p in prev_files[-limit:]]
    next_hashes = [_md5(p) for p in next_files[:limit]]
    for size in range(limit, 2, -1):
        if prev_hashes[-size:] == next_hashes[:size]:
            return size
    return None


def run(cmd: list[str], dry: bool) -> None:
    print("    $ " + " ".join(cmd))
    if dry:
        return
    try:
        subprocess.run(cmd, check=True, cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"[error] 命令失败（退出码 {exc.returncode}）: {' '.join(cmd)}\n"
            f"        修好后重跑同一条命令；已完成的段可加 --skip-teacher 跳过。"
        ) from None


def build_odom_cmd(
    python: str,
    frames_dir: Path,
    gt_shard: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    """Build the student inference command: model input == delivery inputs.

    Raw frames + camera_calib.yaml are the model input; the teacher shard is only
    ``--gt-shard`` for metrics/plots, so this produces the same model trajectory
    as ``video_to_odometry.py --source images`` for the same settings.
    """
    cmd = [
        python, str(SCRIPTS / "run_odometry.py"),
        "--ckpt", str(args.ckpt),
        "--model-config", str(args.model_config),
        "--train-config", str(args.train_config),
        "--images", str(frames_dir), "--gt-shard", str(gt_shard),
        "--calib", str(args.calib), "--fps", str(args.fps),
        "--mode", "incremental",
        "--out-dir", str(out_dir),
        "--scale-factor", str(args.scale_factor),
    ]
    if getattr(args, "max_segment_frames", 0):
        cmd += ["--max-segment-frames", str(args.max_segment_frames)]
    if getattr(args, "keyframe_gating", False):
        cmd.append("--keyframe-gating")
    if args.t_base_cam:
        cmd.append("--t-base-cam")
    return cmd


def compare_plot_files(final_dir: Path) -> tuple[Path, Path]:
    """Canonical paths of the teacher-vs-model comparison derived from this run."""
    return final_dir / "teacher_vs_model.png", final_dir / "teacher_vs_model.json"


def run_compare_plot(
    py: str,
    final_dir: Path,
    gt_path: Path | None,
    model_path: Path,
    dry: bool,
) -> None:
    """Generate (or refresh) teacher_vs_model.{png,json} from the SAME run.

    ``teacher_vs_model.*`` is derived from the final ``trajectory.npz`` and the
    teacher/GT poses. It used to be a separate manual command, so re-running
    ``auto_odometry`` (e.g. with a new checkpoint or ``--skip-teacher``) refreshed
    ``trajectory.*`` but silently left an old comparison figure/metrics behind —
    the two plots then showed different model trajectories.

    If no comparable GT exists, stale comparison files are removed so they can
    never be mistaken for the current run's result.
    """
    png, js = compare_plot_files(final_dir)
    usable = (
        gt_path is not None
        and (dry or gt_path.is_file())
        and (dry or model_path.is_file())
    )
    if usable:
        cmd = [
            py, str(PLOT_SCRIPTS / "plot_trajectory.py"),
            "--curve", f"model={model_path}",
            "--curve", f"teacher pseudo-GT={gt_path}",
            "--reference", "teacher pseudo-GT",
            "--title", "Teacher pseudo-GT vs model",
            "--out", str(png),
            "--metrics-json", str(js),
        ]
        print("[compare] teacher pseudo-GT vs model（与本次 trajectory.* 同源）")
        print("    $ " + " ".join(cmd))
        if dry:
            return
        try:
            subprocess.run(cmd, check=True, cwd=ROOT)
        except subprocess.CalledProcessError as exc:
            print(
                f"[warn] teacher_vs_model 生成失败（退出码 {exc.returncode}）；"
                "trajectory.* 已保存，可手动运行上面的命令"
            )
        return
    if dry:
        return
    for path in (png, js):
        if path.is_file():
            path.unlink()
            print(f"[clean] 删除过期对比产物 {path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="视频 -> 自动分段 -> 教师 -> shard -> 逐段推理 -> 拼接为一条轨迹。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("inputs", help="视频路径，或 data/videos 下的序列名（不带后缀）")
    parser.add_argument("--ckpt", type=Path, required=True, help="训练权重 best.pt / latest.pt")
    parser.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--frames-root", type=Path, default=Path("data/frames"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("outputs/odom_teacher"),
        help="教师诊断输出根目录（默认 outputs/odom_teacher，避免覆盖 outputs/odom 下的纯模型交付产物）",
    )
    parser.add_argument("--calib", type=Path, default=Path("configs/camera_calib.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--teacher-repo", type=Path, default=Path.home() / "Program" / "lingbot" / "lingbot-map-v2")
    parser.add_argument("--conda-env", default="lingbot-map2", help="教师所用 conda 环境")
    parser.add_argument("--fps", type=float, default=10.0, help="抽帧率与时间戳帧率（默认 10）")
    parser.add_argument("--segment-frames", type=int, default=1024,
                        help="每段最多帧数（默认 1024 = 教师持久容量；不要超过）")
    parser.add_argument("--segment-overlap", type=int, default=None,
                        help="段间重叠帧数（新切段默认 60；已有分段会按帧内容自动识别）")
    parser.add_argument("--whole", action="store_true",
                        help="不分段：整段抽帧，教师一条流跑完（≤1024 帧推荐）")
    parser.add_argument("--teacher-keyframe-interval", type=int, default=None,
                        help="仅 A/B：覆盖教师关键帧间隔（默认官方 Uniform320；改 1 会改变伪 GT）")
    parser.add_argument("--teacher-max-frames", type=int, default=None,
                        help="仅 A/B：覆盖教师持久帧容量（默认读 checkpoint 的 1024）")
    parser.add_argument("--known-distance", type=float, default=None,
                        help="整段已知实际行走路程（米），用于教师 shard 精确米制标定")
    parser.add_argument("--known-displacement", type=float, default=None,
                        help="整段已知起终点直线距离（米），用于教师 shard 米制标定")
    parser.add_argument("--metric-depth-model", type=str, default=None,
                        help="可选米制深度权重（如 yolo26n-depth.pt），无地面假设自动估计教师尺度 s")
    parser.add_argument("--t-base-cam", action="store_true", help="额外输出 base_link 系轨迹")
    parser.add_argument("--scale-factor", type=float, default=None,
                        help="固定尺度修正系数（默认读 camera_calib.yaml runtime.scale_factor）")
    parser.add_argument("--max-segment-frames", type=int, default=None,
                        help="incremental 模式分段重锚定上限（默认读 camera_calib.yaml；Stage-1 权重建议 24~32）")
    parser.add_argument("--keyframe-gating", action="store_true",
                        help="静止时冻结 KV（incremental，需与 video_to_odometry 保持一致）")
    parser.add_argument("--skip-teacher", action="store_true", help="已有 shard 的段直接跳过教师")
    parser.add_argument("--no-stitch", action="store_true", help="多段时不拼接")
    parser.add_argument("--allow-degraded", action="store_true",
                        help="拼接门禁失败仍继续（只用于诊断，产物不算验收通过）")
    parser.add_argument("--overwrite", action="store_true", help="重抽帧 / 重跑教师")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    args = parser.parse_args()
    args.calib = _abs(args.calib)
    args.ckpt = _abs(args.ckpt)
    if not args.dry_run:
        if not args.calib.is_file():
            raise SystemExit(f"[error] 找不到内参: {args.calib}\n        auto_odometry 的模型推理依赖 raw frames + camera_calib.yaml")
        if not args.ckpt.is_file():
            raise SystemExit(f"[error] 找不到模型权重: {args.ckpt}（提前检查，避免跑完教师才失败）")
    else:
        if not args.calib.is_file():
            print(f"[warn] 内参不存在: {args.calib}（dry-run 仍会打印命令）")
        if not args.ckpt.is_file():
            print(f"[warn] 模型权重不存在: {args.ckpt}（dry-run 仍会打印命令）")

    try:
        scale_factor, max_seg, sf_src, seg_src = resolve_runtime_options(
            args.calib, args.scale_factor, args.max_segment_frames
        )
    except ValueError as exc:
        raise SystemExit(f"[error] {exc}") from None
    args.scale_factor = scale_factor
    args.max_segment_frames = max_seg
    print(
        f"[runtime] scale_factor={scale_factor:g} (来自 {sf_src}) "
        f"max_segment_frames={max_seg} (来自 {seg_src})"
    )

    video = resolve_video(args.inputs, args.videos_dir)
    seq = video.stem
    py = sys.executable

    if args.whole:
        whole = args.frames_root / seq
        if not has_frames(whole):
            parked = args.frames_root / f"_{seq}_full"
            if has_frames(parked) and not args.dry_run:
                if whole.exists():
                    whole.rmdir()
                parked.rename(whole)
                print(f"[restore] {parked.name} -> {whole.name}")
            elif has_frames(parked):
                whole = parked
            else:
                extract = [
                    py, str(FRAMES_SCRIPTS / "extract_frames.py"),
                    "--video", str(video), "--fps", str(args.fps),
                ]
                if args.overwrite:
                    extract.append("--overwrite")
                if args.dry_run:
                    extract.append("--dry-run")
                run(extract, args.dry_run)
                if args.dry_run:
                    print("\n[dry-run] 抽帧后教师会一次跑完整段（不切分）。")
                    return 0
                whole = args.frames_root / seq
        if not has_frames(whole):
            raise SystemExit(f"[error] 整段帧目录不存在或为空: {whole}")
        units = [whole]
    else:
        units = list_parts(args.frames_root, seq)
        if not units:
            extract = [
                py, str(FRAMES_SCRIPTS / "extract_frames.py"),
                "--video", str(video), "--fps", str(args.fps),
                "--split-size", str(args.segment_frames),
                "--overlap", str(args.segment_overlap or 60),
            ]
            if args.overwrite:
                extract.append("--overwrite")
            if args.dry_run:
                extract.append("--dry-run")
            run(extract, args.dry_run)
            if args.dry_run:
                print("\n[dry-run] 抽帧后会逐段教师 -> shard -> 推理 -> 拼接。")
                return 0
            units = list_parts(args.frames_root, seq)
        if not units:
            raise SystemExit("[error] 没有生成任何分段帧目录（检查视频时长与 --segment-frames）")

    print(f"[plan] {seq}: {len(units)} 段 -> {', '.join(p.name for p in units)}")
    if args.segment_frames > 1024:
        print(
            "[warn] --segment-frames > 1024 超过教师默认持久容量；"
            "教师会退回 Uniform320 或直接报错，建议 <=1024。"
        )
    overlap = args.segment_overlap
    if len(units) > 1 and overlap is None:
        detected = [detect_overlap(a, b) for a, b in zip(units, units[1:])]
        if detected and all(k is not None for k in detected) and len(set(detected)) == 1:
            overlap = int(detected[0])
            print(f"[plan] 按帧内容检测到段间重叠 = {overlap} 帧")
        else:
            raise SystemExit(
                "[error] 无法从段尾/段头帧确认重叠；请用 --segment-overlap 显式指定实际值"
                "（旧 8 帧数据传 8，按 60 帧新切段传 60）。"
            )
    if overlap is None:
        overlap = 60
    staged: list[Path] = []

    for part in units:
        name = part.name
        shard = args.shard_dir / f"{name}.npz"
        teacher_out = args.teacher_repo / "outputs" / name
        frame_count = count_frames(part)
        # 教师默认使用官方 Uniform320（interval=ceil(N/320)）。
        # 不要为了“全帧持久”改成 interval=1：实测会改变（并可能劣化）伪 GT，
        # 导致同一条视频的 GT 线前后不一致。需要做 A/B 时显式传参。
        teacher_extra: list[str] = []
        interval = args.teacher_keyframe_interval
        if interval is None:
            interval = max(1, math.ceil(frame_count / 320))
        committed = min(frame_count, 8 + math.ceil(max(0, frame_count - 8) / interval))
        print(
            f"    [gt] {name}: {frame_count} 帧 -> {committed} persistent "
            f"(interval={interval}, policy="
            f"{'Uniform320' if args.teacher_keyframe_interval is None else 'override'})"
        )
        if args.teacher_keyframe_interval is not None:
            teacher_extra += ["--keyframe-interval", str(args.teacher_keyframe_interval)]
        if args.teacher_max_frames is not None:
            teacher_extra += ["--max-frames", str(args.teacher_max_frames)]

        if not (args.skip_teacher and shard.is_file()):
            teacher = [
                py, str(TEACHER_SCRIPTS / "run_teacher.py"), "--seq", name,
                "--teacher-repo", str(args.teacher_repo),
            ]
            if args.conda_env:
                teacher += ["--conda-env", args.conda_env]
            teacher += teacher_extra
            if args.overwrite:
                teacher += ["--overwrite"]
            elif teacher_out.exists():
                if shard.is_file():
                    print(
                        f"    [rerun] 教师输出已存在；未加 --skip-teacher，自动覆盖: {teacher_out}"
                    )
                else:
                    print(f"    [recover] 教师输出残留但 shard 未生成，自动覆盖: {teacher_out}")
                teacher += ["--overwrite"]
            run(teacher, args.dry_run)

            convert = [
                py, str(CONVERT_SCRIPTS / "convert_v2_npz.py"),
                "--npz", str(teacher_out), "--images", str(part),
                "--out", str(shard),
            ]
            if len(units) == 1 and args.known_distance is not None:
                convert += ["--known-distance", str(args.known_distance)]
            elif len(units) == 1 and args.known_displacement is not None:
                convert += ["--known-displacement", str(args.known_displacement)]
            elif args.metric_depth_model:
                convert += ["--metric-depth-model", str(args.metric_depth_model)]
            run(convert, args.dry_run)

        odom = build_odom_cmd(py, part, shard, args.out_root / name, args)
        run(odom, args.dry_run)
        staged.append(args.out_root / name / "trajectory.npz")

    final_dir = args.out_root / seq
    compared_gt: Path | None = None
    have_final = False
    if len(staged) > 1 and not args.no_stitch:
        # The first frames of each part are cold-start estimates; drop them from
        # the Sim(3) fit (the whole segment is still placed with the transform).
        align_skip = min(4, max(0, overlap - 3))
        stitch = [
            py, str(TEACHER_SCRIPTS / "stitch_trajectories.py"),
            "--inputs", *[str(path) for path in staged],
            "--overlap", str(overlap),
            "--align-skip", str(align_skip),
            "--fps", str(args.fps),
            "--out", str(final_dir), "--prefix", "trajectory",
        ]
        # Let stitch write the merged teacher GT (trajectory_gt.npz) for the single
        # final comparison figure generated at the end of this run.
        gt_paths = [args.shard_dir / f"{path.parent.name}.npz" for path in staged]
        if all(path.is_file() or args.dry_run for path in gt_paths):
            stitch += ["--gt-inputs", *[str(path) for path in gt_paths]]
            compared_gt = final_dir / "trajectory_gt.npz"
        if args.allow_degraded:
            stitch += ["--allow-degraded"]
        run(stitch, args.dry_run)
        have_final = True
    elif len(staged) == 1:
        if not args.dry_run and staged[0].parent != final_dir:
            final_dir.mkdir(parents=True, exist_ok=True)
            for name in (
                "trajectory.npz", "trajectory.csv", "trajectory.tum",
                "trajectory_base.tum", "trajectory_summary.json",
            ):
                source = staged[0].parent / name
                if source.is_file():
                    shutil.copy2(source, final_dir / name)
        compared_gt = args.shard_dir / f"{staged[0].parent.name}.npz"
        have_final = True
        if not args.dry_run:
            print(f"[out] {final_dir / 'trajectory.npz'}")

    if have_final:
        # Always (re)derive the comparison from this run's trajectory + GT; never
        # leave an older teacher_vs_model.* behind.
        run_compare_plot(
            py, final_dir, compared_gt, final_dir / "trajectory.npz", args.dry_run
        )

    if args.dry_run:
        print("\n[dry-run] 未执行；去掉 --dry-run 即真正运行。")
        return 0
    print("\n[done] 每帧位姿在 " + str(final_dir / "trajectory.npz"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
