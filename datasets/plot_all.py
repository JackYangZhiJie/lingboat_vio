#!/usr/bin/env python3
"""一条命令重画所有数据集图片（训练区 GT / 测试区 GT / 测试区模型 / 总线路图）。

薄编排器：只按顺序调用各目录下已有的脚本，不实现任何新逻辑。
只写 ``datasets/plots/train/`` 与 ``datasets/plots/test/``；
``datasets/plots/compare/`` 是手动对比区，只由 ``scripts/test/plot/plot_trajectory.py`` 生成。

    python datasets/plot_all.py --skip-model                      # 不需要 ckpt
    python datasets/plot_all.py --ckpt outputs/.../best.pt        # 含模型图
    python datasets/plot_all.py --ckpt ... --with-route           # 再画总线路图
    python datasets/plot_all.py --dry-run

失败不中断：每个任务记录退出码，最后汇总。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = HERE / "train"
TEST = HERE / "test"


def discover_tasks(skip_model: bool, with_route: bool, ckpt: str | None) -> list[list[str]]:
    tasks: list[list[str]] = []
    for script in sorted(TRAIN.glob("*/plot_odometry.py")):
        tasks.append([sys.executable, str(script)])
    for script in sorted(TEST.glob("*/plot_gt_odometry.py")):
        if script.parent.name.startswith("_"):
            continue  # _template is a template, not a real test source
        tasks.append([sys.executable, str(script)])
    if not skip_model:
        model_flag = ["--ckpt", ckpt] if ckpt else []
        for script in sorted(TEST.glob("*/plot_model_odometry.py")):
            if script.parent.name.startswith("_"):
                continue
            tasks.append([sys.executable, str(script), *model_flag])
    if with_route:
        route = TEST / "plot_route_map.py"
        if route.is_file():
            route_flag = ["--ckpt", ckpt] if ckpt else []
            tasks.append([sys.executable, str(route), "--all", *route_flag])
    return tasks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate every dataset figure.")
    parser.add_argument("--ckpt", default=None, help="best.pt for the model plots.")
    parser.add_argument("--skip-model", action="store_true", help="Only dataset GT plots.")
    parser.add_argument("--with-route", action="store_true", help="Also draw route maps.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    tasks = discover_tasks(args.skip_model, args.with_route, args.ckpt)
    if not tasks:
        print("[error] 没有发现任何绘图脚本")
        return 2

    print(f"[plan] {len(tasks)} task(s)")
    failures: list[tuple[list[str], int]] = []
    for command in tasks:
        print("\n[run] " + " ".join(command))
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=str(ROOT))
        if result.returncode != 0:
            failures.append((command, result.returncode))
            print(f"[warn] 退出码 {result.returncode}（继续执行其余任务）")

    if args.dry_run:
        print("\n[dry] 未执行任何命令")
        return 0
    if failures:
        print(f"\n[done] {len(tasks) - len(failures)}/{len(tasks)} 成功；失败：")
        for command, code in failures:
            print(f"  - ({code}) {Path(command[1]).relative_to(ROOT)}")
        if not args.skip_model and not args.ckpt:
            print("[hint] 模型图需要 ckpt：加 --ckpt <best.pt>，或先只画数据集图 --skip-model")
        return 2
    print(f"\n[done] 全部 {len(tasks)} 个任务成功；图片在 {HERE / 'plots'}（train/ + test/）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
