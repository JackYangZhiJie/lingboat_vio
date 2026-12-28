#!/usr/bin/env python3
"""Turn a raw video into an ordered frame folder that the teacher accepts.

Convention (same on every machine — see ``docs/00_simple_pipeline.md``):

    data/videos/<seq>.mp4          <- put the raw video here
    data/frames/<seq>/000001.jpg   <- what this script produces
    data/processed/<seq>.npz       <- what convert_v2_npz.py consumes

Why a script instead of a bare ``ffmpeg`` line:

* it puts files in the right place automatically (``<seq>`` taken from the video name);
* it refuses to dump thousands of frames into a folder that already has data;
* it reports how many frames came out and warns when the count is below what the
  teacher needs (LingBot-Map 2.0 only starts emitting after 8 frames);
* it prints the exact next commands, so nobody has to re-derive the paths.

Usage:
    python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0000.mp4
    python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0000.mp4 --fps 15 --max-frames 400
    python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0000.mp4 --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

try:  # bootstrap the directory skeleton so `data/videos` always exists for scp
    from lingbot_mono_vo.workspace import ensure_workspace
except Exception:  # pragma: no cover
    ensure_workspace = None  # type: ignore[assignment]

MIN_FRAMES_TEACHER = 8  # LingBot-Map 2.0 prefix warm-up
MIN_FRAMES_USEFUL = 32  # below this a training shard is useless


def plan_segments(
    duration_s: float, fps: float, split_size: int, overlap: int
) -> list[tuple[float, float]]:
    """Split a clip into ``(start_s, duration_s)`` windows of ``split_size`` frames.

    Consecutive windows share ``overlap`` frames so trajectories can be stitched.
    A tail shorter than the teacher warm-up is merged into the previous window.
    """
    if split_size < MIN_FRAMES_TEACHER:
        raise ValueError(f"split-size 至少 {MIN_FRAMES_TEACHER} 帧")
    if overlap < 0:
        raise ValueError("overlap 必须 >= 0")
    if overlap >= split_size:
        raise ValueError("overlap 必须小于 split-size，否则段不前进")
    if fps <= 0 or duration_s <= 0:
        raise ValueError("fps 与视频时长必须 > 0")

    step_s = (split_size - overlap) / fps
    seg_s = split_size / fps
    spans: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_s - 1e-9:
        spans.append((round(start, 3), round(min(seg_s, duration_s - start), 3)))
        start += step_s

    min_s = MIN_FRAMES_TEACHER / fps
    if len(spans) > 1 and spans[-1][1] < min_s:
        prev_start = spans[-2][0]
        spans = spans[:-2] + [(prev_start, round(duration_s - prev_start, 3))]
    return spans


def _ffmpeg_cmd(
    video: Path,
    out_dir: Path,
    fps: float,
    quality: int,
    *,
    max_frames: int | None = None,
    start: float | None = None,
    duration: float | None = None,
) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start:
        cmd += ["-ss", f"{start}"]
    cmd += ["-i", str(video)]
    if duration:
        cmd += ["-t", f"{duration}"]
    vf = f"fps={fps}"
    if max_frames:
        vf += f",select='lt(n\\,{max_frames})'"
    cmd += ["-vf", vf, "-q:v", str(quality), "-start_number", "1"]
    cmd += [str(out_dir / "%06d.jpg")]
    return cmd


def probe(video: Path) -> dict:
    """Best-effort metadata via ffprobe (returns {} when unavailable)."""
    if shutil.which("ffprobe") is None:
        return {}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate:format=duration",
        "-of",
        "json",
        str(video),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        data = json.loads(out.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        num, _, den = str(stream.get("r_frame_rate", "0/1")).partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        return {
            "width": stream.get("width"),
            "height": stream.get("height"),
            "fps": round(fps, 3),
            "duration_s": round(float(data.get("format", {}).get("duration", 0.0)), 3),
        }
    except Exception as exc:  # pragma: no cover - depends on the local ffmpeg build
        print(f"[warn] ffprobe failed ({type(exc).__name__}: {exc}); skipping metadata")
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract an ordered frame folder from a video.")
    parser.add_argument("--video", type=Path, required=True, help="e.g. data/videos/seq_0000.mp4")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Frame folder (default: data/frames/<video stem>).",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Sampling rate (default 10).")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap the number of frames.")
    parser.add_argument("--start", type=float, default=0.0, help="Start offset in seconds.")
    parser.add_argument("--duration", type=float, default=None, help="Clip length in seconds.")
    parser.add_argument(
        "--split-size",
        type=int,
        default=0,
        help="抽帧时直接分段：每段最多多少帧（0=不分段）",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=60,
        help="配合 --split-size：段间重叠帧数（默认 60≈6 s@10 fps，供轨迹拼接；"
        "旧 8 帧重叠数据需显式 --overlap 8）",
    )
    parser.add_argument("--quality", type=int, default=2, help="JPEG -q:v (2 = high, 5 = smaller).")
    parser.add_argument("--overwrite", action="store_true", help="Allow a non-empty output folder.")
    parser.add_argument("--dry-run", action="store_true", help="Print the ffmpeg command only.")
    args = parser.parse_args()

    if ensure_workspace is not None:
        ensure_workspace(ROOT)

    video = args.video
    if not video.is_file():
        raise SystemExit(
            f"[error] video not found: {video}\n"
            f"        put the raw clip in data/videos/ first, e.g.\n"
            f"        scp raw.mp4 miji001@<host>:~/Program/lingbot_mono_vo/data/videos/seq_0000.mp4"
        )
    if shutil.which("ffmpeg") is None:
        raise SystemExit(
            "[error] ffmpeg not found on PATH.\n"
            "        Ubuntu: sudo apt install -y ffmpeg\n"
            "        Windows: winget install Gyan.FFmpeg   (then reopen the terminal)"
        )

    seq = video.stem
    out_dir = args.out or Path("data/frames") / seq
    meta = probe(video)
    print(f"[video] {video}" + (f"  {meta}" if meta else ""))

    if args.split_size:
        duration = float(meta.get("duration_s") or 0.0)
        if duration <= 0:
            raise SystemExit(
                "[error] 读不到视频时长，无法分段。\n"
                "        改成先抽全量，再 python scripts/dataset/frames/split_frames.py --seq <seq> --per-part N --overlap 60"
            )
        try:
            spans = plan_segments(duration, args.fps, args.split_size, args.overlap)
        except ValueError as exc:
            raise SystemExit(f"[error] {exc}") from exc
        print(f"[split] {len(spans)} 段（每段 ≤{args.split_size} 帧，重叠 {args.overlap} 帧）")
        for index, (start_s, duration_s) in enumerate(spans, start=1):
            part_dir = out_dir.with_name(f"{out_dir.name}_p{index}")
            if part_dir.exists() and any(part_dir.iterdir()):
                if not args.overwrite:
                    raise SystemExit(f"[error] {part_dir} 已有文件；加 --overwrite 或换 --out")
                for old in part_dir.glob("*.jpg"):
                    old.unlink()
            cmd = _ffmpeg_cmd(video, part_dir, args.fps, args.quality,
                              start=start_s, duration=duration_s)
            print(f"[cmd p{index}] " + " ".join(cmd))
            if args.dry_run:
                continue
            part_dir.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(
                    f"[error] ffmpeg p{index} failed ({result.returncode}):\n{result.stderr.strip()}"
                )
            count = len(list(part_dir.glob("*.jpg")))
            print(f"[done p{index}] {count} frames -> {part_dir}")
            if count < MIN_FRAMES_TEACHER:
                print(f"[warn] p{index} 只有 {count} 帧（< {MIN_FRAMES_TEACHER}），教师无法处理")
        if args.dry_run:
            print("\n[dry-run] 未写入任何文件。")
            return 0
        names = " ".join(f"{seq}_p{i}" for i in range(1, len(spans) + 1))
        print(f"\n[next] python scripts/dataset/convert/prepare_all.py --only {names}")
        return 0

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"[error] {out_dir} already has files. Pass --overwrite to replace, "
                f"or use a different --out (frames from two clips must never mix)."
            )
        for old in out_dir.glob("*.jpg"):
            old.unlink()

    cmd = _ffmpeg_cmd(video, out_dir, args.fps, args.quality,
                      max_frames=args.max_frames, start=args.start, duration=args.duration)
    print("[cmd] " + " ".join(cmd))
    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"[error] ffmpeg failed ({result.returncode}):\n{result.stderr.strip()}")

    frames = sorted(out_dir.glob("*.jpg"))
    count = len(frames)
    print(f"[done] {count} frames -> {out_dir}")
    if count:
        first = frames[0]
        print(f"[name] {first.name} ... {frames[-1].name}  (natural order = time order)")

    if count < MIN_FRAMES_TEACHER:
        print(
            f"[warn] only {count} frames: the teacher needs >= {MIN_FRAMES_TEACHER} "
            f"before it emits anything, and a shard needs >= {MIN_FRAMES_USEFUL}."
        )
    elif count < MIN_FRAMES_USEFUL:
        print(f"[warn] {count} frames is a very short shard (<{MIN_FRAMES_USEFUL}); prefer 10-30 s @10 fps.")

    print("\n[next] 1) teacher inference (in the lingbot-map2 conda env):")
    print(
        f"       cd ~/Program/lingbot/lingbot-map-v2 && python infer.py "
        f"--checkpoint checkpoints/base-streaming/model_weights.pt "
        f"--config checkpoints/base-streaming/config.json "
        f"--images {out_dir.resolve()} --output outputs/{seq}"
    )
    print("[next] 2) convert to a training shard (in the mono-vo venv):")
    print(
        f"       python scripts/dataset/convert/convert_v2_npz.py --npz ~/Program/lingbot/lingbot-map-v2/outputs/{seq} "
        f"--images {out_dir.resolve()} --out data/processed/{seq}.npz"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
