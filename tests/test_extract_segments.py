"""Segmented frame extraction planning (pure math, no ffmpeg)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "frames" / "extract_frames.py"


def _load():
    spec = importlib.util.spec_from_file_location("extract_frames", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_plan_segments_steps_by_size_minus_overlap() -> None:
    mod = _load()
    spans = mod.plan_segments(duration_s=10.0, fps=10.0, split_size=30, overlap=10)
    assert spans[0] == (0.0, 3.0)
    assert spans[-1] == (8.0, 2.0)
    assert len(spans) == 5


def test_plan_segments_merges_short_tail() -> None:
    mod = _load()
    spans = mod.plan_segments(duration_s=8.3, fps=10.0, split_size=30, overlap=10)
    assert spans == [(0.0, 3.0), (2.0, 3.0), (4.0, 3.0), (6.0, 2.3)]


def test_plan_segments_validates_arguments() -> None:
    mod = _load()
    with pytest.raises(ValueError):
        mod.plan_segments(10.0, 10.0, 30, 30)
    with pytest.raises(ValueError):
        mod.plan_segments(10.0, 10.0, 4, 0)
