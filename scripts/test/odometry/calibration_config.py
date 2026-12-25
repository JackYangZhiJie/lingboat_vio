"""Shared camera-calibration runtime defaults for the odometry wrappers.

``video_to_odometry.py`` (pure-model delivery) and ``auto_odometry.py`` (teacher
diagnostic) must run the student with the *same* inference inputs and runtime
options, otherwise the same video + checkpoint produces two different "model"
curves in ``model_odometry.png`` and ``teacher_vs_model.png``.

The single source of truth for runtime defaults is ``configs/camera_calib.yaml``
(``runtime.scale_factor`` and ``runtime.max_segment_frames``). Explicit CLI flags
override the YAML values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

DEFAULT_SCALE_FACTOR = 1.0
DEFAULT_MAX_SEGMENT_FRAMES = 0


def read_calibration_yaml(calib_path: Optional[Path]) -> Dict[str, Any]:
    """Read ``camera_calib.yaml``; return ``{}`` when absent/unreadable."""
    if calib_path is None:
        return {}
    try:
        data = yaml.safe_load(Path(calib_path).read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_runtime_options(
    calib_path: Optional[Path],
    scale_factor: Optional[float] = None,
    max_segment_frames: Optional[int] = None,
) -> Tuple[float, int, str, str]:
    """Resolve ``(scale_factor, max_segment_frames, scale_source, seg_source)``.

    ``scale_factor`` / ``max_segment_frames`` are the raw CLI values: ``None``
    means "not specified -> read YAML", anything else is an explicit override.
    """
    data = read_calibration_yaml(calib_path)
    runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}

    yaml_scale = runtime.get("scale_factor", DEFAULT_SCALE_FACTOR)
    try:
        yaml_scale = float(yaml_scale)
    except (TypeError, ValueError):
        yaml_scale = DEFAULT_SCALE_FACTOR

    yaml_seg = runtime.get("max_segment_frames", DEFAULT_MAX_SEGMENT_FRAMES)
    try:
        yaml_seg = int(yaml_seg)
    except (TypeError, ValueError):
        yaml_seg = DEFAULT_MAX_SEGMENT_FRAMES

    if scale_factor is None:
        sf = yaml_scale
        sf_source = "yaml" if "scale_factor" in runtime else "default"
    else:
        sf = float(scale_factor)
        sf_source = "cli"
    if sf <= 0:
        raise ValueError(f"scale_factor must be > 0, got {sf}")

    if max_segment_frames is None:
        msf = yaml_seg
        msf_source = "yaml" if "max_segment_frames" in runtime else "default"
    else:
        msf = int(max_segment_frames)
        msf_source = "cli"
    if msf < 0:
        raise ValueError(f"max_segment_frames must be >= 0, got {msf}")

    return sf, msf, sf_source, msf_source
