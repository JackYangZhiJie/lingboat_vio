#!/usr/bin/env python3
"""One-command video(s) -> metric odometry artifacts.

Thin orchestrator, zero inference logic of its own: it validates paths, then calls

    scripts/dataset/frames/extract_frames.py     (mp4 -> data/frames/<seq>/)
    scripts/test/odometry/run_odometry.py       (frames -> outputs/odom/<seq>/trajectory.*)

so the results are byte-identical to running those two scripts by hand.

Usage
-----
    # 单个视频（文件路径 / 目录 / data/videos 下的名字都行）
    python scripts/test/odometry/video_to_odometry.py data/videos/seq_0001.mp4 \
        --ckpt outputs/gct_small_vo_v1/stage1/best.pt

    python scripts/test/odometry/video_to_odometry.py seq_0001 \
        --ckpt outputs/gct_small_vo_v1/stage1/best.pt

    # 整个目录（批量，一个视频一个 seq）
    python scripts/test/odometry/video_to_odometry.py data/videos \
        --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
        --out-root outputs/odom/videos --t-base-cam

    # 先看会执行什么
    python scripts/test/odometry/video_to_odometry.py data/videos --ckpt ... --dry-run

    # 只要一条线（不碰 shard）
    python scripts/test/odometry/video_to_odometry.py seq_0001 --ckpt ... --source images

Artifacts per sequence (in <out-root>/<seq>/):
    trajectory.npz / .csv / .tum, trajectory_base.tum (with --t-base-cam),
    trajectory_summary.json, model_odometry.png (--plot, default on)

Source selection (``--source``)
-------------------------------
* ``auto`` (default): if ``data/processed/<seq>.npz`` exists, the student still
  runs on **raw frames + camera_calib.yaml** (same deployment inputs as
  ``images`` mode); the shard only supplies teacher pseudo-GT so the plot has
  **two lines** (odometry + ground truth) and ATE metrics. If only a bare shard
  exists (dataset sequence without video/frames), it falls back to ``--shard``.
* ``shard``: force shard images/intrinsics as model input (training-domain eval);
  fails if it is missing.
* ``images``: force RGB frames + calibration; one line, no GT.

Notes
-----
* Needs the project venv (`source .venv/bin/activate`), NOT the teacher conda env.
* `--images` mode has no ground truth, so `se3_metric` (ATE/RPE) is absent by design.
* Calibration (`configs/camera_calib.yaml`) must match the camera that shot the video.
* Runtime defaults come from ``camera_calib.yaml`` (``runtime.scale_factor`` /
  ``runtime.max_segment_frames``); CLI ``--scale-factor`` and ``--max-segment-frames``
  override them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
FRAMES_SCRIPTS = ROOT / "scripts" / "dataset" / "frames"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibration_config import resolve_runtime_options  # noqa: E402

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def resolve_video(token: str, videos_dir: Path) -> Path | None:
    """Accept a video path, a directory, or a bare sequence name."""
    path = Path(token)
    if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
        return path.resolve()
    if path.is_dir():
        return None  # handled by discover()
    candidate = videos_dir / token
    if candidate.is_file():
        return candidate.resolve()
    for suffix in sorted(VIDEO_SUFFIXES):
        alt = videos_dir / f"{token}{suffix}"
        if alt.is_file():
            return alt.resolve()
    return None


def discover(
    inputs: Sequence[str], videos_dir: Path, shard_dir: Optional[Path] = None
) -> List[Tuple[str, Optional[Path]]]:
    """Return ``[(seq_name, video_path_or_None), ...]`` sorted, duplicates rejected.

    A bare sequence name is also accepted when only a shard exists (no mp4), so
    dataset sequences such as ``tg_*`` can be evaluated without a video file.
    """
    found: List[Tuple[str, Optional[Path]]] = []
    for token in inputs:
        path = Path(token)
        if path.is_dir():
            found.extend(
                (p.stem, p.resolve())
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
            )
            continue
        video = resolve_video(token, videos_dir)
        if video is not None:
            found.append((video.stem, video))
            continue
        if shard_dir is not None and (shard_dir / f"{token}.npz").is_file():
            found.append((token, None))
            continue
        raise SystemExit(
            f"[error] 找不到视频或 shard: {token}\n"
            f"        支持：视频文件 / 目录 / {videos_dir} 下的名字，"
            f"或 {shard_dir} 下已有 <seq>.npz 的序列名"
        )

    seen: dict[str, Optional[Path]] = {}
    for name, video in found:
        if name in seen:
            raise SystemExit(
                f"[error] 序列名重复: {name}\n"
                f"        {seen[name]}\n        {video}\n"
                f"        请改名后再跑（seq 名决定 data/frames/ 与 outputs/odom/ 的目录）"
            )
        seen[name] = video
    return sorted(found, key=lambda item: item[0])


def has_frames(frames_dir: Path) -> bool:
    return count_frames(frames_dir) > 0


def count_frames(frames_dir: Path) -> int:
    if not frames_dir.is_dir():
        return 0
    return sum(
        1
        for p in frames_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )


def build_extract_cmd(
    python: str, video: Path, frames_dir: Path, args: argparse.Namespace, overwrite: bool
) -> List[str]:
    cmd = [
        python, str(FRAMES_SCRIPTS / "extract_frames.py"),
        "--video", str(video),
        "--out", str(frames_dir),
        "--fps", str(args.fps),
    ]
    if args.max_frames:
        cmd += ["--max-frames", str(args.max_frames)]
    if overwrite:
        cmd += ["--overwrite"]
    return cmd


def build_odom_cmd(
    python: str,
    source_flag: str,
    source_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    gt_shard: Optional[Path] = None,
) -> List[str]:
    cmd = [
        python, str(SCRIPTS / "run_odometry.py"),
        "--ckpt", str(args.ckpt),
        "--model-config", str(args.model_config),
        "--train-config", str(args.train_config),
        source_flag, str(source_path),
        "--calib", str(args.calib),
        "--fps", str(args.fps),
        "--mode", args.mode,
        "--out-dir", str(out_dir),
        "--scale-factor", str(args.scale_factor),
    ]
    if source_flag == "--images" and gt_shard is not None:
        cmd += ["--gt-shard", str(gt_shard)]
    if source_flag == "--images" and args.max_frames:
        cmd += ["--max-frames", str(args.max_frames)]
    if args.t_base_cam:
        cmd += ["--t-base-cam"]
    if args.keyframe_gating and args.mode == "incremental":
        cmd += ["--keyframe-gating"]
    if getattr(args, "max_segment_frames", 0):
        cmd += ["--max-segment-frames", str(args.max_segment_frames)]
    if args.plot:
        cmd += ["--plot", "--plot-name", "model_odometry.png"]
    return cmd


def select_source(
    name: str,
    shard_dir: Path,
    frames_dir: Path,
    mode: str,
    video_available: bool = False,
) -> Tuple[str, Path, bool, Optional[Path]]:
    """Return ``(source_flag, source_path, needs_frames, gt_shard)`` for one sequence.

    ``auto`` keeps the model input consistent with teacher diagnostics: when the
    video (or extracted frames) is available, the student consumes raw frames +
    camera_calib.yaml and an existing shard is attached only as ``--gt-shard``.
    A bare shard without video/frames stays in training-domain ``--shard`` mode.
    """
    shard = shard_dir / f"{name}.npz"
    if mode == "shard":
        if not shard.is_file():
            raise FileNotFoundError(f"缺少 shard: {shard}（--source shard 需先生成）")
        return "--shard", shard, False, None
    if mode == "auto" and shard.is_file():
        frames_ready = has_frames(frames_dir)
        if video_available or frames_ready:
            return "--images", frames_dir, not frames_ready, shard
        return "--shard", shard, False, None
    return "--images", frames_dir, True, None


def run_cmd(cmd: List[str], dry_run: bool) -> None:
    print("    $ " + " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=ROOT)


def read_summary(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="视频 → 米制里程计产物（一条命令跑完抽帧 + 推理）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("inputs", nargs="+", help="视频文件、目录，或 data/videos 下的序列名")
    parser.add_argument("--ckpt", type=Path, required=True, help="训练权重（best.pt 或 latest.pt）")
    parser.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--frames-root", type=Path, default=Path("data/frames"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/processed"),
                        help="auto/shard 模式下查找 <seq>.npz 的目录")
    parser.add_argument("--source", choices=["auto", "shard", "images"], default="auto",
                        help="auto=有 shard 时模型仍用原始帧+calib、shard 仅作 GT（两线+ATE）；images=只用帧；shard=强制 shard 训练域输入")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/odom"))
    parser.add_argument("--calib", type=Path, default=Path("configs/camera_calib.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--fps", type=float, default=10.0, help="抽帧帧率（也是时间戳帧率）")
    parser.add_argument("--max-frames", type=int, default=0, help="每段最多用多少帧（0=不限制）")
    parser.add_argument("--mode", choices=["incremental", "window"], default="incremental")
    parser.add_argument("--t-base-cam", action="store_true", help="额外输出 base_link 系轨迹")
    parser.add_argument("--keyframe-gating", action="store_true", help="静止时冻结 KV（incremental）")
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=None,
        help="固定尺度修正系数（默认读 camera_calib.yaml runtime.scale_factor，默认 1.0）",
    )
    parser.add_argument(
        "--max-segment-frames",
        type=int,
        default=None,
        help="incremental 模式分段重锚定上限（默认读 camera_calib.yaml runtime.max_segment_frames；Stage-1 权重建议 24~32）",
    )
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True, help="输出俯视轨迹图（默认开）")
    parser.add_argument("--overwrite", action="store_true", help="重新抽帧（覆盖已有帧目录）")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.ckpt = args.ckpt.resolve()
    args.videos_dir = _abs(args.videos_dir)
    args.frames_root = _abs(args.frames_root)
    args.shard_dir = _abs(args.shard_dir)
    args.out_root = _abs(args.out_root)
    args.calib = _abs(args.calib)

    if not args.dry_run:
        if not args.ckpt.is_file():
            raise SystemExit(f"[error] 找不到权重: {args.ckpt}\n        确认训练已产出 best.pt 或 latest.pt")
        if not args.calib.is_file() and (args.source in ("images", "auto") or args.t_base_cam):
            raise SystemExit(f"[error] 找不到内参: {args.calib}\n        --images / --t-base-cam 依赖相机参数")
    else:
        for label, path in (("权重", args.ckpt), ("内参", args.calib)):
            if not path.is_file():
                print(f"[warn] {label}不存在: {path}（dry-run 仍会打印命令）")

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

    jobs = discover(args.inputs, args.videos_dir, args.shard_dir)
    if not jobs:
        raise SystemExit(f"[error] {args.inputs} 下没有 mp4/mov/avi/mkv 视频")

    python = sys.executable
    print(f"[plan] {len(jobs)} 个序列: {', '.join(name for name, _ in jobs)}")
    print(f"[env ] python={python}")
    print(f"[ckpt] {args.ckpt}")

    results: List[Tuple[str, Path, dict]] = []
    failed: List[Tuple[str, str]] = []

    for name, video in jobs:
        frames_dir = args.frames_root / name
        out_dir = args.out_root / name
        print(f"\n=== {name}")
        try:
            flag, source_path, needs_frames, gt_shard = select_source(
                name, args.shard_dir, frames_dir, args.source, video_available=video is not None
            )
            if flag == "--shard":
                print(f"    [src] shard（训练域输入，含 GT，图上两条线）: {source_path}")
            else:
                if video is None and (args.overwrite or not has_frames(frames_dir)):
                    raise FileNotFoundError(
                        f"{name}: 只有帧目录模式需要视频，但 data/videos 下没有 {name}.mp4；"
                        f"请用 --source shard 或直接跑 run_odometry.py --images"
                    )
                if gt_shard is not None:
                    print(
                        f"    [src] images（模型输入=原始帧+calib）: {frames_dir}\n"
                        f"    [gt ] 已有 shard 仅用于对比/指标: {gt_shard}"
                    )
                else:
                    print(f"    [src] images（模型输入=原始帧+calib，无 GT，图上一条线）: {frames_dir}")
                    if args.source == "images" and (args.shard_dir / f"{name}.npz").is_file():
                        print(
                            "    [note] 已有 shard，但 --source images 不叠加 GT/指标；"
                            "模型输入（原始帧+calib）与 auto_odometry 完全相同，"
                            "因此两条流程的模型轨迹一致；需要 GT 线/ATE 用 --source auto。"
                        )
                if args.overwrite or not has_frames(frames_dir):
                    assert video is not None  # guarded above
                    run_cmd(build_extract_cmd(python, video, frames_dir, args, args.overwrite), args.dry_run)
                else:
                    print(f"    [skip] 复用已有帧: {frames_dir} ({count_frames(frames_dir)} images)")

            run_cmd(
                build_odom_cmd(python, flag, source_path, out_dir, args, gt_shard=gt_shard),
                args.dry_run,
            )
            if not args.dry_run:
                results.append((name, out_dir, read_summary(out_dir / "trajectory_summary.json")))
        except FileNotFoundError as exc:
            failed.append((name, str(exc)))
            print(f"    [fail] {exc}")
        except subprocess.CalledProcessError as exc:
            failed.append((name, f"command failed (exit={exc.returncode})"))
            print(f"    [fail] {exc}")
        except KeyboardInterrupt:
            print("\n[abort] 用户中断")
            return 130

    if args.dry_run:
        print(f"\n[dry-run] {len(jobs)} 个序列，未执行。")
        return 0

    print("\n=== 汇总 ===")
    print(f"{'seq':28s} {'frames':>7s} {'dur(s)':>8s} {'len(m)':>9s} {'scale':>7s} {'fps':>6s} {'GT':>3s}")
    for name, out_dir, meta in results:
        has_gt = "se3_metric" in meta
        print(
            f"{name:28s} {int(meta.get('num_frames', 0)):7d} "
            f"{float(meta.get('duration_s', 0.0)):8.2f} "
            f"{float(meta.get('path_length_m', 0.0)):9.3f} "
            f"{float(meta.get('effective_scale', 0.0)):7.3f} "
            f"{float(meta.get('throughput_fps', 0.0)):6.2f} "
            f"{'yes' if has_gt else 'no':>3s}"
        )
        if has_gt:
            se3 = meta["se3_metric"]
            print(
                f"    ATE={se3.get('ate_se3_m', 0.0):.3f} m  "
                f"scale_err={se3.get('scale_error_pct', 0.0):.2f}%  "
                f"RPE_rot={se3.get('rpe_rot_deg', 0.0):.3f} deg"
            )
        print(f"    -> {out_dir}")
    if failed:
        print("\n[failed]")
        for name, why in failed:
            print(f"  - {name}: {why}")
        return 1
    print("\n[done] 全部完成。GT=yes 的序列在 model_odometry.png 里会有 odometry + ground truth 两条线。")
    return 0


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path)


if __name__ == "__main__":
    raise SystemExit(main())
