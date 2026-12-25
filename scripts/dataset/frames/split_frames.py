#!/usr/bin/env python3
"""Split one frame folder into N contiguous parts the teacher can chew one by one.

Why this exists: LingBot-Map 2.0 has no resume. One 800-frame sequence is a
single 40-90 minute GPU job; if the card drops (Xid 79) or the box reboots,
``infer.py`` refuses to continue and you lose everything. Five 160-frame jobs
lose at most one fifth, and each part is still >= the 8-frame teacher prefix.

Convention (same as ``extract_frames.py``):

    data/frames/<seq>/000001.jpg        <- the long folder you already have
    data/frames/<seq>_p1/000001.jpg     <- what this script produces
    data/frames/<seq>_p2/000001.jpg
    ...

Each part is a **standalone seq**: ``run_teacher.py --seq <seq>_p1`` just works,
and ``convert_v2_npz.py`` gets its own ``data/processed/<seq>_p1.npz``.

Caveat worth knowing: splitting cuts the trajectory. Every part is inferred from
its own first frame, so poses and metric scale are **independent per part** --
there is no continuity across the boundary. That is fine for distillation
(each shard is trained as its own clip) but not for one continuous odometry run.

Usage:
    python scripts/dataset/frames/split_frames.py --seq seq_0001 --parts 5
    python scripts/dataset/frames/split_frames.py --seq seq_0001 --parts 5 --dry-run
    python scripts/dataset/frames/split_frames.py --frames data/frames/long_clip --per-part 200
    python scripts/dataset/frames/split_frames.py --seq seq_0001 --parts 5 --move --overwrite
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_FRAMES_TEACHER = 8  # LingBot-Map 2.0 prefix warm-up
MIN_FRAMES_USEFUL = 32  # below this a training shard is useless
PAD = 6  # same zero padding ffmpeg writes (000001.jpg)


def natural_key(path: Path) -> list[tuple[int, object]]:
    """Sort 000009.jpg before 000010.jpg (plain string sort gets this wrong)."""
    return [
        (1, int(part)) if part.isdigit() else (0, part.lower())
        for part in re.split(r"(\d+)", path.name)
    ]


def list_frames(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise SystemExit(
            f"[error] 帧目录不存在: {folder}\n"
            f"        先抽帧: python scripts/dataset/frames/extract_frames.py --video data/videos/{folder.name}.mp4"
        )
    frames = sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=natural_key,
    )
    if not frames:
        raise SystemExit(
            f"[error] {folder} 里没有图片（支持 {', '.join(sorted(IMAGE_SUFFIXES))}）"
        )
    return frames


def plan_chunks(count: int, parts: int) -> list[tuple[int, int]]:
    """Contiguous [lo, hi) ranges; the remainder goes to the earliest parts.

    Contiguous (not interleaved) is mandatory: the teacher is causal, so a part
    must stay in temporal order.
    """
    if parts < 1:
        raise ValueError("parts must be >= 1")
    if parts > count:
        raise ValueError(f"cannot split {count} frames into {parts} non-empty parts")
    base, extra = divmod(count, parts)
    spans: list[tuple[int, int]] = []
    start = 0
    for index in range(parts):
        size = base + (1 if index < extra else 0)
        spans.append((start, start + size))
        start += size
    return spans


def plan_chunks_with_overlap(count: int, parts: int, overlap: int) -> list[tuple[int, int]]:
    """Same as ``plan_chunks`` but every part (except the first) re-includes
    ``overlap`` frames from the previous part so trajectories can be stitched."""
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    spans = plan_chunks(count, parts)
    if overlap == 0:
        return spans
    if overlap >= count:
        raise ValueError(f"overlap {overlap} must be smaller than frame count {count}")
    return [(lo if index == 0 else max(0, lo - overlap), hi)
            for index, (lo, hi) in enumerate(spans)]


def _prepare_dest(dest: Path, *, overwrite: bool) -> None:
    if dest.exists() and any(dest.iterdir()):
        if not overwrite:
            raise SystemExit(
                f"[error] {dest} 已存在且非空。加 --overwrite 覆盖，或换 --prefix。"
            )
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split one frame folder into N contiguous parts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seq", default=None, help="序列名，读 data/frames/<seq>（最常用）")
    source.add_argument("--frames", type=Path, default=None, help="直接给帧目录")
    parser.add_argument(
        "--parts",
        type=int,
        default=None,
        help="切成几份（与 --per-part 二选一；默认 5）",
    )
    parser.add_argument(
        "--per-part",
        type=int,
        default=None,
        help="每份新增帧数（不含 overlap；实际每份约 N+overlap 帧，"
        "份数=ceil(总帧数/N)）",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="段间重叠帧数（默认 0；教师长序列拼接建议 60≈6 s@10 fps，"
        "旧 8 帧数据或短序列可显式 8 / 更小值）",
    )
    parser.add_argument("--prefix", default=None, help="输出名前缀（默认用源目录名）")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="输出父目录（默认与源目录同级，即 data/frames/）",
    )
    parser.add_argument(
        "--keep-names",
        action="store_true",
        help="保留原文件名（默认每份从 000001 重新编号）",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="移动而不是复制（省磁盘，但源目录会被切开）",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的分片目录")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不动文件")
    args = parser.parse_args(argv)

    frames_dir = (args.frames or Path("data/frames") / args.seq).resolve()
    frames = list_frames(frames_dir)
    count = len(frames)

    if args.per_part is not None:
        if args.per_part < 1:
            parser.error("--per-part 必须 >= 1")
        parts = math.ceil(count / args.per_part)
    else:
        parts = 5 if args.parts is None else args.parts
    if args.parts is not None and args.per_part is not None:
        parser.error("--parts 与 --per-part 只能二选一")

    try:
        spans = plan_chunks_with_overlap(count, parts, args.overlap)
    except ValueError as error:
        parser.error(str(error))

    prefix = args.prefix or frames_dir.name
    out_dir = (args.out_dir or frames_dir.parent).resolve()
    renumber = not args.keep_names

    print(f"[source] {frames_dir}")
    print(f"[frames] {count}  ({frames[0].name} … {frames[-1].name})")
    print(f"[plan]   {parts} 份 -> {out_dir}/{prefix}_p1 … {prefix}_p{parts}"
          + (f"   overlap={args.overlap}" if args.overlap else ""))
    print(f"[mode]   {'move' if args.move else 'copy'}"
          f"{' / keep names' if not renumber else ' / renumber from 000001'}"
          f"{'  (dry-run)' if args.dry_run else ''}")
    print()
    print(f"{'part':<6}{'seq':<24}{'frames':>7}  {'源文件范围':<24}{'新文件名范围'}")
    for index, (lo, hi) in enumerate(spans, start=1):
        name = f"{prefix}_p{index}"
        size = hi - lo
        src_range = f"{frames[lo].name} … {frames[hi - 1].name}"
        if renumber:
            suffix = frames[lo].suffix
            new_range = f"{1:0{PAD}d}{suffix} … {size:0{PAD}d}{suffix}"
        else:
            new_range = f"{frames[lo].name} … {frames[hi - 1].name}"
        print(f"p{index:<5}{name:<24}{size:>7}  {src_range:<24}{new_range}")

    small = [(i, hi - lo) for i, (lo, hi) in enumerate(spans, start=1) if hi - lo < MIN_FRAMES_TEACHER]
    tight = [(i, hi - lo) for i, (lo, hi) in enumerate(spans, start=1) if MIN_FRAMES_TEACHER <= hi - lo < MIN_FRAMES_USEFUL]
    for index, size in small:
        print(f"\n[error] p{index} 只有 {size} 帧，教师至少要 {MIN_FRAMES_TEACHER} 帧；减少 --parts。")
    if small:
        return 2
    for index, size in tight:
        print(f"\n[warn] p{index} 只有 {size} 帧（< {MIN_FRAMES_USEFUL}），这段 shard 基本没用。")

    if args.dry_run:
        print("\n[dry-run] 未写入任何文件。去掉 --dry-run 即真正拆分。")
        return 0

    base_spans = plan_chunks(count, parts)
    for index, (lo, hi) in enumerate(spans, start=1):
        name = f"{prefix}_p{index}"
        dest = out_dir / name
        _prepare_dest(dest, overwrite=args.overwrite)
        # With --move the first `overlap` frames of part N were already moved into
        # part N-1 (they only exist there), so copy them across instead of moving
        # a source path that no longer exists.
        carry = max(0, base_spans[index - 1][0] - lo) if args.move else 0
        if carry:
            prev_dest = out_dir / f"{prefix}_p{index - 1}"
            prev_files = sorted(
                (p for p in prev_dest.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                key=natural_key,
            )
            for offset, src in enumerate(prev_files[-carry:], start=1):
                target_name = f"{offset:0{PAD}d}{src.suffix}" if renumber else src.name
                shutil.copy2(src, dest / target_name)
        for offset, src in enumerate(frames[lo + carry:hi], start=carry + 1):
            target_name = f"{offset:0{PAD}d}{src.suffix}" if renumber else src.name
            target = dest / target_name
            if args.move:
                shutil.move(str(src), str(target))
            else:
                shutil.copy2(src, target)
        print(f"[done] p{index}: {hi - lo} frames -> {dest}")

    if args.move:
        leftovers = [p.name for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        if leftovers:
            print(f"[warn] 源目录还剩下 {len(leftovers)} 张图（可能有非图片文件干扰），未删除。")
        print(f"[note] 源目录 {frames_dir} 现在是空的，可自行 rmdir。")
    else:
        print(f"\n[note] 源目录 {frames_dir} 原样保留；确认分片没问题后可手动删除（占 {count} 帧磁盘）。")

    print("\n[next] 1) 逐段教师推理（在 $PROJ 下，主项目 venv 里执行）:")
    print("       for s in " + " ".join(f"{prefix}_p{i}" for i in range(1, parts + 1)) + "; do")
    print("         python scripts/ops/check/gpu_guard.py || break     # 0=正常 2=卡已掉 3=温度/显存异常")
    print('         python scripts/dataset/teacher/run_teacher.py --seq "$s" --conda-env lingbot-map2 || break')
    print("       done")
    print("\n[next] 2) 逐段转 shard（可选 --known-distance 或 --metric-depth-model 定米制）:")
    for index in range(1, parts + 1):
        name = f"{prefix}_p{index}"
        print(
            f"       python scripts/dataset/convert/convert_v2_npz.py --npz $TEACHER/outputs/{name} \\\n"
            f"         --images {out_dir / name} --out data/processed/{name}.npz"
        )
    print(f"\n[next] 3) 全部转完后重建清单: python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2")
    print("[note] 每段是独立轨迹，段与段之间没有连续性；用于蒸馏训练没问题，别当成一条长轨迹。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
