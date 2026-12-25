"""Shared camera_calib.yaml runtime defaults used by both odometry wrappers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test" / "odometry" / "calibration_config.py"


def _load():
    spec = importlib.util.spec_from_file_location("calibration_config", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_repo_calib_provides_scale_factor_and_max_segment_frames() -> None:
    mod = _load()
    calib = Path(__file__).resolve().parents[1] / "configs" / "camera_calib.yaml"
    sf, msf, sf_src, msf_src = mod.resolve_runtime_options(calib)
    assert sf == 1.0 and sf_src == "yaml"
    assert msf == 0 and msf_src == "yaml"


def test_cli_overrides_yaml_and_reports_sources(tmp_path: Path) -> None:
    mod = _load()
    calib = tmp_path / "calib.yaml"
    calib.write_text(
        "runtime:\n  scale_factor: 1.1\n  max_segment_frames: 24\n",
        encoding="utf-8",
    )
    sf, msf, sf_src, msf_src = mod.resolve_runtime_options(
        calib, scale_factor=0.95, max_segment_frames=32
    )
    assert sf == 0.95 and sf_src == "cli"
    assert msf == 32 and msf_src == "cli"

    sf, msf, _, _ = mod.resolve_runtime_options(calib)
    assert sf == 1.1 and msf == 24


def test_missing_or_partial_yaml_falls_back_safely(tmp_path: Path) -> None:
    mod = _load()
    sf, msf, _, _ = mod.resolve_runtime_options(tmp_path / "missing.yaml")
    assert sf == mod.DEFAULT_SCALE_FACTOR and msf == mod.DEFAULT_MAX_SEGMENT_FRAMES

    partial = tmp_path / "partial.yaml"
    partial.write_text("camera:\n  fx: 500\n", encoding="utf-8")
    sf, msf, sf_src, msf_src = mod.resolve_runtime_options(partial)
    assert sf == 1.0 and sf_src == "default"
    assert msf == 0 and msf_src == "default"
