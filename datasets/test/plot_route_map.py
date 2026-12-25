#!/usr/bin/env python3
"""总线路图入口：对每个测试源画「数据集真值 + 教师伪 GT + 模型推理」。

用法::

    python datasets/test/plot_route_map.py tartanground_p1000 --ckpt outputs/.../best.pt
    python datasets/test/plot_route_map.py --all --ckpt outputs/.../best.pt
    python datasets/test/plot_route_map.py tartanground_p1000 --no-plot   # 只出指标

产物::

    datasets/plots/test/<name>/route_map.png
    datasets/plots/test/<name>/route_map_metrics.json
    datasets/plots/test/<name>/teacher_odometry.png   # 该源有教师时自动产出
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "test" / "plot"))

from dataset_test_tools import route_map_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(route_map_main(HERE, sys.argv[1:]))
