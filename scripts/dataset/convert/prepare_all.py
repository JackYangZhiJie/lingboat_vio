#!/usr/bin/env python3
"""Run the whole "video -> frames -> teacher npz -> training shard" chain for **every** video.

Zero new logic: this is a thin orchestrator that calls the existing scripts with
validated arguments, so behaviour stays identical to doing it by hand.

    for each data/videos/*.mp4:
        scripts/dataset/frames/extract_frames.py   --video <mp4> --fps 10
        scripts/dataset/teacher/run_teacher.py      --seq <stem> --conda-env lingbot-map2
        scripts/dataset/convert/convert_v2_npz.py   --npz <teacher>/outputs/<stem> --images data/frames/<stem>
                                    --out data/processed/<stem>.npz [--known-distance 10.0 | --metric-depth-model yolo26n-depth.pt]
    scripts/dataset/convert/build_manifest.py       --npz-dir data/processed --val-ratio 0.2

A failing sequence never aborts the batch: it is recorded and reported at the end.

Usage
-----
    python scripts/dataset/convert/prepare_all.py                       # 处理 data/videos 下全部视频
    python scripts/dataset/convert/prepare_all.py --dry-run             # 只打印将要执行的命令
    python scripts/dataset/convert/prepare_all.py --fps 5 --max-frames 200
    python scripts/dataset/convert/prepare_all.py --only seq_0000 seq_0002
    python scripts/dataset/convert/prepare_all.py --skip-teacher        # 已有 shard 的直接跳过
    python scripts/dataset/convert/prepare_all.py --overwrite           # 重跑，覆盖旧帧 / 旧教师输出
    python scripts/dataset/convert/prepare_all.py --split-over 300      # 超长帧目录自动切段（<seq>_p1..N）
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV", ".AVI", ".MKV"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SCRIPTS = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPTS.parent
FRAMES_SCRIPTS = DATASET_ROOT / "frames"
TEACHER_SCRIPTS = DATASET_ROOT / "teacher"


@dataclass
class Job:
    name: str
    video: Path | None
    frames: Path
    shard: Path
    teacher_out: Path
    steps: list[str] = field(default_factory=list)
    preview: bool = False


def discover(videos_dir: Path, frames_dir: Path, shard_dir: Path, teacher_repo: Path,
             only: Sequence[str] | None = None, split_enabled: bool = False) -> list[Job]:
    """Videos first, then frame folders that have no video (e.g. TUM sequences)."""
    names: dict[str, Path | None] = {}
    if videos_dir.is_dir():
        for path in sorted(videos_dir.iterdir()):
            if path.is_file() and path.suffix in VIDEO_SUFFIXES:
                names[path.stem] = path
    if frames_dir.is_dir():
        for path in sorted(frames_dir.iterdir()):
            if path.is_dir() and not path.name.startswith("_"):
                names.setdefault(path.name, None)
    if only:
        keep = set(only)
        names = {k: v for k, v in names.items() if k in keep}

    # <name>_p1.. exists means an earlier --split-over split this sequence.
    #   split_enabled=True : process the parts, skip the original video
    #   split_enabled=False: ignore the parts and fall back to the whole clip
    if frames_dir.is_dir():
        for name in list(names):
            if not (frames_dir / f"{name}_p1").is_dir():
                continue
            pattern = re.compile(rf"^{re.escape(name)}_p\d+$")
            parts = [p.name for p in sorted(frames_dir.iterdir())
                     if p.is_dir() and pattern.match(p.name)]
            if split_enabled:
                if not _has_frames(frames_dir / name):
                    print(f"[skip] {name}: 已切分为 {name}_p1..，处理各分片")
                    names.pop(name, None)
                    for part in parts:
                        names.setdefault(part, None)
            else:
                for part in parts:
                    names.pop(part, None)
        names = dict(sorted(names.items()))

    jobs: list[Job] = []
    for name, video in names.items():
        jobs.append(
            Job(
                name=name,
                video=video,
                frames=frames_dir / name,
                shard=shard_dir / f"{name}.npz",
                teacher_out=teacher_repo / "outputs" / name,
            )
        )
    return jobs


def count_frames(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _has_frames(frames_dir: Path) -> bool:
    return count_frames(frames_dir) > 0


def _rename_full(frames: Path) -> Path:
    """Park the original folder under a ``_`` prefix so discovery ignores it."""
    target = frames.with_name(f"_{frames.name}_full")
    if target.is_dir():
        if any(target.iterdir()):
            return target
        target.rmdir()
    frames.rename(target)
    print(f"    [split] 原帧目录 -> {target.name}（_ 前缀，后续自动忽略）")
    return target


def _part_jobs(name: str, frames_parent: Path, shard_dir: Path, teacher_repo: Path) -> list[Job]:
    jobs: list[Job] = []
    index = 1
    while True:
        frames = frames_parent / f"{name}_p{index}"
        if not frames.is_dir():
            break
        jobs.append(Job(name=frames.name, video=None, frames=frames,
                        shard=shard_dir / f"{frames.name}.npz",
                        teacher_out=teacher_repo / "outputs" / frames.name))
        index += 1
    return jobs


def _restore_split(job: Job, args: argparse.Namespace) -> Job:
    """Undo a previous split when --split-over is not requested."""
    if _has_frames(job.frames):
        return job
    full = job.frames.with_name(f"_{job.frames.name}_full")
    if not _has_frames(full):
        return job
    print(f"    [restore] {full.name} -> {job.frames.name}（未启用 --split-over，回到整段）")
    if args.dry_run:
        job.frames = full
        return job
    if job.frames.exists():
        job.frames.rmdir()
    full.rename(job.frames)
    return job


def _segment_extract(job: Job, args: argparse.Namespace) -> list[Job]:
    """Extract frames with ``--split-size`` so segmentation starts at step ①."""
    assert job.video is not None
    cmd = [
        sys.executable, str(FRAMES_SCRIPTS / "extract_frames.py"),
        "--video", str(job.video),
        "--fps", str(args.fps),
        "--split-size", str(args.segment_frames),
        "--overlap", str(getattr(args, "segment_overlap", 60)),
    ]
    if job.frames != args.frames_dir / job.name:
        cmd += ["--out", str(job.frames)]
    print(f"    [segment] 抽帧即分段：每段 ≤{args.segment_frames} 帧，"
          f"重叠 {getattr(args, 'segment_overlap', 60)}")
    if args.dry_run:
        cmd.append("--dry-run")
        run_cmd(cmd, True)
        return [Job(name=f"{job.name}_p*", video=job.video, frames=job.frames,
                    shard=args.shard_dir / f"{job.name}_p?.npz",
                    teacher_out=args.teacher_repo / "outputs" / f"{job.name}_p*",
                    preview=True)]
    run_cmd(cmd, False)
    parts = _part_jobs(job.name, job.frames.parent, args.shard_dir, args.teacher_repo)
    if not parts:
        print(f"    [fail] 抽帧后没找到分片目录 {job.frames.name}_p1..")
    return parts


def expand_jobs(jobs: list[Job], args: argparse.Namespace) -> list[Job]:
    """Expand sequences into the units the pipeline will actually run.

    ``--segment-frames N``  : extract frames directly into ``<name>_p1..N``.
    ``--split-over N``      : split an existing frame folder that is too long.
    Neither flag: keep the whole clip (and undo a previous split if needed).
    """
    seg = getattr(args, "segment_frames", 0)
    split_on = getattr(args, "split_over", 0)
    if not seg and not split_on:
        return [_restore_split(job, args) for job in jobs]

    expanded: list[Job] = []
    for job in jobs:
        # ① 视频还在、帧还没抽：抽帧即分段
        if seg and job.video is not None and not _has_frames(job.frames):
            expanded.extend(_segment_extract(job, args))
            continue
        if not split_on:
            expanded.append(_restore_split(job, args))
            continue

        # ② 已有帧目录，超长才切
        if job.shard.is_file():
            expanded.append(job)
            continue
        existing = _part_jobs(job.name, job.frames.parent, args.shard_dir, args.teacher_repo)
        if existing:
            print(f"    [split] 复用已有分片：{', '.join(j.name for j in existing)}")
            expanded.extend(existing)
            continue
        count = count_frames(job.frames)
        if count <= split_on:
            expanded.append(job)
            continue
        part_size = max(32, getattr(args, "split_part_size", 300))
        parts = math.ceil(count / part_size)
        print(f"    [split] {job.name}: {count} 帧 > {split_on}，"
              f"切成 {parts} 段（每段最多 {part_size} 帧）")
        source = job.frames if args.dry_run else _rename_full(job.frames)
        cmd = [
            sys.executable, str(FRAMES_SCRIPTS / "split_frames.py"),
            "--frames", str(source),
            "--prefix", job.name,
            "--out-dir", str(job.frames.parent),
            "--parts", str(parts),
            "--overlap", str(getattr(args, "segment_overlap", 60)),
            "--move",
            "--overwrite",
        ]
        run_cmd(cmd, args.dry_run)
        if args.dry_run:
            expanded.extend(
                Job(name=f"{job.name}_p{i}", video=None,
                    frames=job.frames.parent / f"{job.name}_p{i}",
                    shard=args.shard_dir / f"{job.name}_p{i}.npz",
                    teacher_out=args.teacher_repo / "outputs" / f"{job.name}_p{i}",
                    preview=True)
                for i in range(1, parts + 1)
            )
        else:
            expanded.extend(
                _part_jobs(job.name, job.frames.parent, args.shard_dir, args.teacher_repo)
            )
    return expanded


def build_steps(job: Job, args: argparse.Namespace, overwrite: bool) -> list[list[str]]:
    """Return the list of argv commands needed for one sequence (empty = nothing to do)."""
    cmds: list[list[str]] = []
    py = sys.executable

    need_frames = (overwrite and job.video is not None) or not _has_frames(job.frames)
    if need_frames:
        if job.video is None:
            raise FileNotFoundError(
                f"{job.frames} 里没有图片，且 data/videos 下找不到同名视频；请先放视频或抽帧"
            )
        cmd = [py, str(FRAMES_SCRIPTS / "extract_frames.py"), "--video", str(job.video), "--fps", str(args.fps)]
        if args.max_frames:
            cmd += ["--max-frames", str(args.max_frames)]
        if overwrite:
            cmd += ["--overwrite"]
        cmds.append(cmd)

    if not (args.skip_teacher and job.shard.is_file()):
        teacher = [py, str(TEACHER_SCRIPTS / "run_teacher.py"), "--seq", job.name,
                   "--teacher-repo", str(args.teacher_repo)]
        if args.conda_env:
            teacher += ["--conda-env", args.conda_env]
        if getattr(args, "skip_gpu_check", False):
            teacher += ["--skip-gpu-check"]
        if overwrite:
            teacher += ["--overwrite"]
        cmds.append(teacher)

        convert = [py, str(SCRIPTS / "convert_v2_npz.py"),
                   "--npz", str(job.teacher_out),
                   "--images", str(job.frames),
                   "--out", str(job.shard)]
        if getattr(args, "known_distance", None):
            convert += ["--known-distance", str(args.known_distance)]
        elif getattr(args, "metric_depth_model", None):
            convert += ["--metric-depth-model", str(args.metric_depth_model)]
        cmds.append(convert)

    return cmds


def run_cmd(cmd: list[str], dry_run: bool) -> None:
    pretty = " ".join(cmd)
    print(f"    $ {pretty}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch: every video in data/videos -> shard.")
    parser.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--teacher-repo", type=Path, default=Path.home() / "Program" / "lingbot" / "lingbot-map-v2")
    parser.add_argument("--conda-env", default="lingbot-map2", help="教师所用 conda 环境（空字符串=不用 conda）")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--known-distance", type=float, default=None,
                        help="已知行走总路程（米），用于精确米制标定；不填则跳过或使用 --metric-depth-model")
    parser.add_argument("--metric-depth-model", type=str, default=None,
                        help="可选米制深度权重（如 yolo26n-depth.pt），无地面假设自动估计全局尺度")
    parser.add_argument("--only", nargs="*", default=None, help="只处理这些序列名")
    parser.add_argument("--skip-teacher", action="store_true",
                        help="已有 <shard> 的序列直接跳过（适合中断后续跑）")
    parser.add_argument("--overwrite", action="store_true", help="重跑并覆盖旧帧 / 旧教师输出")
    parser.add_argument("--no-manifest", action="store_true", help="结束后不重建 manifest")
    parser.add_argument("--skip-gpu-check", action="store_true",
                        help="透传给 run_teacher.py：跳过教师推理前的 GPU 自检")
    parser.add_argument("--split-over", type=int, default=0,
                        help="可选：帧数超过该值才自动切段（默认 0=不切，一次跑完）")
    parser.add_argument("--split-part-size", type=int, default=300,
                        help="配合 --split-over：每段最多多少帧（默认 300，下限 32）")
    parser.add_argument("--segment-frames", type=int, default=0,
                        help="抽帧时直接分段：每段最多 N 帧（0=不分段）")
    parser.add_argument("--segment-overlap", type=int, default=60,
                        help="分段重叠帧数（--segment-frames / --split-over 共用，默认 60≈6 s@10 fps；"
                        "旧 8 帧重叠数据需显式 8）")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = discover(args.videos_dir, args.frames_dir, args.shard_dir, args.teacher_repo,
                    args.only, split_enabled=bool(args.split_over))
    if not jobs:
        print(f"[error] 在 {args.videos_dir} 与 {args.frames_dir} 下都没找到可处理的序列")
        if args.only:
            print(f"        --only 指定的名称在 {args.frames_dir}/ 下不存在：{' '.join(args.only)}")
            print("        （公开数据集/视频先用 scripts/dataset/frames/extract_dataset_frames.py 或 extract_frames.py 抽帧；"
                  "prepare_all 不会自己从 zip/tar/mp4 抽帧）")
        else:
            print("        先放视频：data/videos/<name>.mp4，或先抽帧到 data/frames/<seq>/")
        return 1

    jobs = expand_jobs(jobs, args)

    print(f"[plan] {len(jobs)} 个序列：{', '.join(j.name for j in jobs)}")
    done: list[str] = []
    skipped: list[str] = []
    failed: list[tuple[str, str]] = []

    for job in jobs:
        print(f"\n=== {job.name}")
        if job.preview:
            print("    [plan] 由上一步生成分片后继续")
            done.append(job.name)
            continue
        if args.skip_teacher and job.shard.is_file():
            print(f"    [skip] 已有 shard: {job.shard}")
            skipped.append(job.name)
            continue
        try:
            steps = build_steps(job, args, overwrite=args.overwrite)
        except FileNotFoundError as exc:
            print(f"    [skip] {exc}")
            failed.append((job.name, str(exc)))
            continue
        if not steps:
            print("    [skip] 已完成（帧 + 教师 + shard 都在）")
            skipped.append(job.name)
            continue
        try:
            for cmd in steps:
                run_cmd(cmd, args.dry_run)
            done.append(job.name)
        except subprocess.CalledProcessError as exc:
            print(f"    [fail] 退出码 {exc.returncode}：{' '.join(exc.cmd)}")
            failed.append((job.name, f"exit {exc.returncode}"))
        except KeyboardInterrupt:
            print("\n[abort] 用户中断")
            break

    if not args.no_manifest and not args.dry_run and (done or skipped):
        print("\n=== 重建 manifest")
        manifest = [sys.executable, str(SCRIPTS / "build_manifest.py"),
                    "--npz-dir", str(args.shard_dir), "--out-dir", str(args.shard_dir),
                    "--val-ratio", str(args.val_ratio)]
        try:
            run_cmd(manifest, False)
        except subprocess.CalledProcessError as exc:
            failed.append(("<manifest>", f"exit {exc.returncode}"))

    print("\n=== 汇总 ===")
    label = "将执行" if args.dry_run else "成功"
    print(f"  {label} {len(done)}: {', '.join(done) or '-'}")
    print(f"  跳过 {len(skipped)}: {', '.join(skipped) or '-'}")
    print(f"  失败 {len(failed)}: {', '.join(f'{n} ({e})' for n, e in failed) or '-'}")
    if failed:
        print("\n  失败的序列可以修好后单独重跑：")
        print(f"  python scripts/dataset/convert/prepare_all.py --only {' '.join(n for n, _ in failed if n != '<manifest>')}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
