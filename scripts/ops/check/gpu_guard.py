#!/usr/bin/env python3
"""Pre-flight GPU health check: fail fast instead of feeding a dead card a long job.

After a Xid 79 the driver keeps "working" for a while and ``run_teacher.py`` only
fails deep inside CUDA init (or worse, 20 minutes into a teacher run). This guard
asks ``nvidia-smi`` one cheap question first.

Exit codes (usable in shell chains):
    0  healthy
    2  no usable device (card dropped off the bus / driver error)
    3  device present but unhealthy (too hot, VRAM occupied by something else)

Usage:
    python scripts/ops/check/gpu_guard.py
    python scripts/ops/check/gpu_guard.py --min-free-gb 8 --max-temp 85
    python scripts/ops/check/gpu_guard.py --quiet          # only failures are printed

    # in a loop, stop before the next part if the card is gone
    for s in seq_0001_p1 seq_0001_p2; do
      python scripts/ops/check/gpu_guard.py || break
      python scripts/dataset/teacher/run_teacher.py --seq "$s" --conda-env lingbot-map2 || break
    done
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

QUERY = (
    "name,driver_version,temperature.gpu,memory.total,memory.used,"
    "power.draw,power.limit"
)
DEVICE_GONE_MARKERS = (
    "no devices were found",
    "unable to determine the device handle",
    "unknown error",
    "fallen off the bus",
)

EXIT_OK = 0
EXIT_NO_DEVICE = 2
EXIT_UNHEALTHY = 3


def smi_query() -> tuple[int, str, str]:
    """Run the nvidia-smi query. Returns (returncode, stdout, stderr)."""
    if shutil.which("nvidia-smi") is None:
        return 127, "", "nvidia-smi not found on PATH"
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        return 1, "", f"{type(exc).__name__}: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def _number(text: str) -> float | None:
    """'60' -> 60.0, '[N/A]' -> None (consumer cards often hide power/temp)."""
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def evaluate(
    returncode: int,
    stdout: str,
    stderr: str,
    *,
    min_free_gb: float,
    max_temp: float,
) -> tuple[int, list[str]]:
    """Pure decision function (no I/O) so it can be unit tested."""
    blob = f"{stdout}\n{stderr}".lower()
    if returncode != 0:
        for marker in DEVICE_GONE_MARKERS:
            if marker in blob:
                return EXIT_NO_DEVICE, [
                    "[fail] GPU 不可用：nvidia-smi 报 " + marker,
                    "       这是 Xid 79 掉卡后的典型状态：关机断电 30 秒冷启动后再试。",
                ]
        return EXIT_NO_DEVICE, [
            f"[fail] nvidia-smi 退出码 {returncode}",
            "       " + (stderr.strip() or stdout.strip() or "(no output)").replace("\n", "\n       "),
        ]

    first = next((line for line in stdout.splitlines() if line.strip()), "")
    if not first:
        return EXIT_NO_DEVICE, ["[fail] nvidia-smi 没有返回任何 GPU（No devices were found）"]

    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 7:
        return EXIT_UNHEALTHY, [f"[warn] 无法解析 nvidia-smi 输出: {first}"]

    name, driver = parts[0], parts[1]
    temp = _number(parts[2])
    total_mib, used_mib = _number(parts[3]), _number(parts[4])
    power, limit = _number(parts[5]), _number(parts[6])

    lines = [
        f"[gpu] {name}  driver {driver}",
        f"[gpu] temp {parts[2]} C   power {parts[5]}/{parts[6]} W   "
        f"vram {parts[4]}/{parts[3]} MiB",
    ]
    problems: list[str] = []

    if total_mib and used_mib is not None:
        free_gb = (total_mib - used_mib) / 1024.0
        lines.append(f"[mem] free {free_gb:.1f} GiB (need >= {min_free_gb:.1f})")
        if free_gb < min_free_gb:
            problems.append(
                f"[fail] 可用显存只有 {free_gb:.1f} GiB < {min_free_gb:.1f} GiB；"
                f"先确认没有别的进程占着卡（nvidia-smi 看 Processes）"
            )

    if temp is not None and temp > max_temp:
        problems.append(f"[fail] GPU 温度 {temp:.0f} C > {max_temp:.0f} C")

    if power is None or limit is None:
        lines.append("[warn] 该卡不暴露功耗读数（消费级常见），跳过功耗判断")

    if problems:
        return EXIT_UNHEALTHY, lines + problems
    lines.append("[ok] GPU 自检通过")
    return EXIT_OK, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-flight GPU health check before a teacher/training run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--min-free-gb", type=float, default=8.0,
                        help="要求的最小空闲显存（默认 8 GiB）")
    parser.add_argument("--max-temp", type=float, default=85.0,
                        help="允许的最高温度（默认 85 C）")
    parser.add_argument("--quiet", action="store_true",
                        help="只在失败时打印")
    args = parser.parse_args(argv)

    code, lines = evaluate(
        *smi_query(), min_free_gb=args.min_free_gb, max_temp=args.max_temp
    )
    if not args.quiet or code != EXIT_OK:
        for line in lines:
            print(line)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
