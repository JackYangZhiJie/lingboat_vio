#!/usr/bin/env python3
"""Run the LingBot-Map 2.0 teacher with **paths you cannot typo**.

The raw ``infer.py`` call needs four long paths (checkpoint / config / images / output),
where `--output` must be a non-existent directory *inside the teacher repo* — that is
where most mistakes happen. This wrapper needs only the sequence name:

    python scripts/dataset/teacher/run_teacher.py --seq seq_0000

It resolves everything for you:

    frames      <mono-vo>/data/frames/<seq>/                 (must already exist)
    output      <teacher-repo>/outputs/<seq>/                (created by infer.py)
    checkpoint  <teacher-repo>/checkpoints/base-streaming/model_weights.pt
    config      <teacher-repo>/checkpoints/base-streaming/config.json

and validates each of them *before* spending GPU time. On success it prints the exact
`convert_v2_npz.py` command for the next step.

Typical use (from the mono-vo project root):

    python scripts/dataset/teacher/run_teacher.py --seq seq_0000 --conda-env lingbot-map2
    python scripts/dataset/teacher/run_teacher.py --seq seq_0000 --dry-run        # 只看将执行的命令
    python scripts/dataset/teacher/run_teacher.py --frames data/frames/lab_loop2 --overwrite
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_FRAMES = 8  # LingBot-Map 2.0 prefix warm-up


def resolve_frames(root: Path, seq: str, explicit: Path | None) -> Path:
    frames = explicit.resolve() if explicit else (root / "data" / "frames" / seq)
    if not frames.is_dir():
        raise SystemExit(
            f"[error] 帧目录不存在: {frames}\n"
            f"        - 自拍视频: python scripts/dataset/frames/extract_frames.py --video data/videos/{seq}.mp4\n"
            f"        - 数据集:   python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour "
            f"--src datasets/train/grandtour/<mission>/images/hdr_front --seq {seq} --overwrite\n"
            f"        注意：已经 split_frames 切段的序列，原帧目录已被移走，需重新抽帧或直接跑各 pN 分片。"
        )
    images = sorted(p for p in frames.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if len(images) < MIN_FRAMES:
        raise SystemExit(
            f"[error] {frames} 只有 {len(images)} 帧，教师至少需要 {MIN_FRAMES} 帧。\n"
            f"        检查 --fps 是否太低，或视频太短。"
        )
    print(f"[frames] {frames}  ({len(images)} images: {images[0].name} … {images[-1].name})")
    return frames


def preflight_gpu(skip: bool) -> None:
    """Fail fast when no usable GPU is present.

    Without this, ``infer.py`` dies deep inside CUDA init with a cryptic
    "streaming inference requires a BF16-capable CUDA GPU" after the user has
    already waited for the environment to load.
    """
    if skip:
        return
    try:
        ops_dir = str(ROOT / "scripts" / "ops" / "check")
        if ops_dir not in sys.path:
            sys.path.insert(0, ops_dir)
        import gpu_guard
    except Exception:  # missing helper must not block the run
        return
    # 教师推理（base-streaming + DPT depth head）峰值约 7–9GB；4GB 门槛太低，
    # 训练在跑时（常见 ~9GB）会先通过自检、然后在 infer.py 里 OOM。
    code, lines = gpu_guard.evaluate(
        *gpu_guard.smi_query(), min_free_gb=9.0, max_temp=88.0
    )
    for line in lines:
        print(line)
    if code == gpu_guard.EXIT_NO_DEVICE:
        raise SystemExit(
            "[error] GPU 自检失败：nvidia-smi 看不到可用显卡，教师推理无法进行。\n"
            "        修法：关机断电 30 秒冷启动 -> python scripts/ops/check/gpu_guard.py 确认退出码为 0。\n"
            "        （MIG / 无 nvidia-smi 的环境可加 --skip-gpu-check 跳过）"
        )
    if code != gpu_guard.EXIT_OK:
        busy = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        raise SystemExit(
            "[error] GPU 自检未通过（教师推理需要约 7–9GB 空闲显存）：\n"
            + "\n".join(f"        {ln}" for ln in (busy.splitlines() or ["（未列出占用进程）"]))
            + "\n        如果训练还在跑：先停训练（Ctrl+C 后输入 y 确认，会保存 latest.pt）再重试；"
            + "或加 --skip-gpu-check 跳过（风险：OOM）。"
        )


def pick_interpreter(args: argparse.Namespace) -> list[str]:
    if args.conda_env:
        if shutil.which("conda") is None:
            raise SystemExit("[error] 找不到 conda 命令；改用 --python 指定解释器")
        print(f"[env] conda run -n {args.conda_env} python")
        return ["conda", "run", "--no-capture-output", "-n", args.conda_env, "python"]
    if args.python:
        print(f"[env] {args.python}")
        return [args.python]
    try:
        import lingbot_map2  # noqa: F401

        print(f"[env] 当前解释器可用: {sys.executable}")
        return [sys.executable]
    except Exception:
        raise SystemExit(
            "[error] 当前解释器里没有 lingbot_map2。三种修法（任选其一）：\n"
            "  A) deactivate                       # 先退出主项目 .venv\n"
            "     conda activate lingbot-map2 && python scripts/dataset/teacher/run_teacher.py --seq <seq>\n"
            "  B) python scripts/dataset/teacher/run_teacher.py --seq <seq> --conda-env lingbot-map2\n"
            "  C) python scripts/dataset/teacher/run_teacher.py --seq <seq> --python ~/.conda/envs/lingbot-map2/bin/python"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run LingBot-Map 2.0 infer.py with auto-resolved, validated paths.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--seq", default=None, help="序列名，例如 seq_0000（同时决定坐标与输出名）")
    parser.add_argument("--frames", type=Path, default=None, help="覆盖帧目录（默认 data/frames/<seq>）")
    parser.add_argument("--teacher-repo", type=Path, default=None, help="默认 ../lingbot/lingbot-map-v2")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="覆盖输出目录（默认 <repo>/outputs/<seq>）")
    parser.add_argument("--conda-env", default=None, help="用 conda run -n <env> 执行教师（推荐 lingbot-map2）")
    parser.add_argument("--python", default=None, help="直接指定教师环境的 python 可执行文件")
    parser.add_argument("--keyframe-interval", type=int, default=None,
                        help="仅 A/B：持久帧间隔；默认 ceil(N/320)（官方 Uniform320），改 1 会改变伪 GT")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="仅 A/B：持久帧容量；一般不需要，默认读 checkpoint（1024）")
    parser.add_argument("--overwrite", action="store_true", help="输出目录已存在时先删除")
    parser.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    parser.add_argument("--skip-gpu-check", action="store_true",
                        help="跳过教师推理前的 GPU 自检（无法运行 nvidia-smi 时用）")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("extra", nargs="*", help="额外参数原样传给 infer.py（写在 -- 之后）")
    args = parser.parse_args()

    root = args.project_root.resolve()
    if not args.seq and not args.frames:
        raise SystemExit("[error] 至少给 --seq 或 --frames 之一")
    seq = args.seq or args.frames.name  # type: ignore[union-attr]

    teacher = (args.teacher_repo or root.parent / "lingbot" / "lingbot-map-v2").resolve()
    if not (teacher / "infer.py").is_file():
        raise SystemExit(
            f"[error] 教师仓库不对: {teacher}\n"
            f"        期望包含 infer.py；用 --teacher-repo 指定，例如 "
            f"--teacher-repo ~/Program/lingbot/lingbot-map-v2"
        )

    ckpt_dir = teacher / "checkpoints" / "base-streaming"
    checkpoint = (args.checkpoint or ckpt_dir / "model_weights.pt").resolve()
    config = (args.config or ckpt_dir / "config.json").resolve()
    for label, path in (("checkpoint", checkpoint), ("config", config)):
        if not path.is_file():
            raise SystemExit(
                f"[error] {label} 不存在: {path}\n"
                f"        先下载 2.0 权重: cd {teacher} && python download_model.py --source modelscope"
            )

    frames = resolve_frames(root, seq, args.frames)
    count = sum(1 for p in frames.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    interval = args.keyframe_interval or math.ceil(count / 320)
    committed = min(count, 8 + math.ceil(max(0, count - 8) / interval))
    print(
        f"[plan] {count} frames -> {committed} persistent "
        f"(interval={interval}, policy="
        f"{'Uniform320' if args.keyframe_interval is None else 'fixed'})"
    )
    if args.max_frames is not None and committed > args.max_frames:
        raise SystemExit(
            f"[error] --max-frames={args.max_frames} 小于需要的持久帧数 {committed}\n"
            f"        减小 --keyframe-interval 会增加持久帧；反之加大间隔或提高容量。"
        )
    output = (args.output or teacher / "outputs" / seq).resolve()
    if output.exists() and not args.overwrite:
        raise SystemExit(
            f"[error] 输出目录已存在: {output}\n"
            f"        infer.py 要求一个新目录。改用 --seq <新名字>，或加 --overwrite 清掉它。"
        )

    print("\n=== 将要执行的教师推理 ===")
    print(f"  teacher repo : {teacher}")
    print(f"  ckpt         : {checkpoint}")
    print(f"  config       : {config}")
    print(f"  images       : {frames}")
    print(f"  output       : {output}" + ("   (将先删除)" if output.exists() else ""))

    interpreter = pick_interpreter(args)
    infer_cmd = [
        *interpreter,
        "infer.py",
        "--checkpoint",
        str(checkpoint),
        "--config",
        str(config),
        "--images",
        str(frames),
        "--output",
        str(output),
        *(
            ["--keyframe-interval", str(args.keyframe_interval)]
            if args.keyframe_interval is not None
            else []
        ),
        *(
            ["--max-frames", str(args.max_frames)]
            if args.max_frames is not None
            else []
        ),
        *args.extra,
    ]
    print("\n$ (cd %s && %s)" % (teacher, " ".join(infer_cmd)))

    if args.dry_run:
        print("\n[dry-run] 未执行。去掉 --dry-run 即真正运行。")
        return 0

    preflight_gpu(args.skip_gpu_check)

    if output.exists():
        shutil.rmtree(output)
        print(f"[overwrite] removed {output}")

    result = subprocess.run(infer_cmd, cwd=str(teacher))
    if result.returncode != 0:
        raise SystemExit(
            f"[error] infer.py 退出码 {result.returncode}\n"
            f"        常见原因：\n"
            f"        1) 'CUDA unknown error' / 'requires a BF16-capable CUDA GPU'\n"
            f"           -> 显卡掉线或驱动异常：关机断电 30 秒冷启动，再跑 python scripts/ops/check/gpu_guard.py 确认\n"
            f"        2) ld: cannot find -lcuda（教师 conda 环境缺 libcuda stub）\n"
            f"        3) Python 环境里没有 lingbot_map2\n"
            f"        4) 'CUDA out of memory' / torch.OutOfMemoryError\n"
            f"           -> 显存不足（常见原因：训练还在跑）。先停训练或换空闲卡再重试；"
            f"也可试 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
            f"        详见 docs/00_simple_pipeline.md 常见卡点。"
        )

    chunks = sorted(output.glob("*.npz"))
    print(f"\n[done] {len(chunks)} npz chunk(s) -> {output}")
    if not chunks:
        print("[warn] 没有生成 npz：帧数不足 8，或 infer.py 提前退出。")

    print("\n[next] 转成训练 shard（主项目 venv 里执行）:")
    print(
        f"  cd {root} && python scripts/dataset/convert/convert_v2_npz.py \\\n"
        f"      --npz {output} --images {frames} \\\n"
        f"      --out data/processed/{seq}.npz [--known-distance <m> | --metric-depth-model yolo26n-depth.pt]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
