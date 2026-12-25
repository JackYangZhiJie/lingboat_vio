"""Safe camera calibration YAML reader and writer (with ``.yaml.bak`` backup)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

try:
    from .common import choice, safe_num
except ImportError:
    from common import choice, safe_num


def read_calib(root: Path) -> dict[str, Any]:
    path = root / "configs" / "camera_calib.yaml"
    if not path.is_file():
        return {"exists": False}
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cam, rt = cfg.get("camera") or {}, cfg.get("runtime") or {}
    fx, fy = float(cam.get("fx", 0) or 0), float(cam.get("fy", 0) or 0)
    return {
        "exists": True,
        "width": int(cam.get("width", 1280)),
        "height": int(cam.get("height", 720)),
        "fx": fx,
        "fy": fy,
        "cx": float(cam.get("cx", 0) or 0),
        "cy": float(cam.get("cy", 0) or 0),
        "profile": str(rt.get("profile", "balanced")),
        "scale_factor": float(rt.get("scale_factor", 1.0) or 1.0),
        "max_segment_frames": int(rt.get("max_segment_frames", 0) or 0),
        "is_placeholder": abs(fx - 615.0) < 1e-3 and abs(fy - 615.0) < 1e-3,
    }


def update_calib_yaml(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path = root / "configs" / "camera_calib.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cam, rt = cfg.setdefault("camera", {}), cfg.setdefault("runtime", {})
    cam["width"] = safe_num(payload.get("width"), cam.get("width", 1280), lo=64, hi=8192, as_int=True)
    cam["height"] = safe_num(payload.get("height"), cam.get("height", 720), lo=64, hi=8192, as_int=True)
    for key, dft, lo, hi in (
        ("fx", 615.0, 10, 20000),
        ("fy", 615.0, 10, 20000),
        ("cx", 640.0, 0, 8192),
        ("cy", 360.0, 0, 8192),
    ):
        cam[key] = safe_num(payload.get(key), cam.get(key, dft), lo=lo, hi=hi)
    cam.pop("nominal_height_m", None)
    rt["profile"] = choice(
        payload.get("profile"),
        {"fast", "balanced", "high", "ultra"},
        "profile",
        rt.get("profile", "balanced"),
    )
    rt["scale_factor"] = safe_num(payload.get("scale_factor"), rt.get("scale_factor", 1.0), lo=0.05, hi=20.0)
    rt["max_segment_frames"] = safe_num(
        payload.get("max_segment_frames"), rt.get("max_segment_frames", 0), lo=0, hi=1024, as_int=True
    )
    rt.pop("ground_scale_lock", None)
    shutil.copy2(path, path.with_suffix(".yaml.bak"))
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return read_calib(root)
