#!/usr/bin/env python3
"""测试源 <new_name>：大模型输出里程计 -> PNG（模板，复制到新测试源后改 docstring）。"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "scripts" / "test" / "plot"))

from dataset_test_tools import plot_model_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(plot_model_main(HERE, sys.argv[1:]))
