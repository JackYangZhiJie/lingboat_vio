"""Workspace scanning and read-only inspection adapters for the WebUI backend."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

try:
    from .common import ROOT as REPO_ROOT, SCRIPTS_DIR, count_manifest
    from .config_io import read_calib
except ImportError:
    from common import ROOT as REPO_ROOT, SCRIPTS_DIR, count_manifest
    from config_io import read_calib

SLICE_RE = re.compile(r"^(?P<base>.+)_p(?P<idx>\d{1,3})$")


def _discover_teacher_output_groups(root: Path) -> list[dict[str, Any]]:
    """Collapse sliced teacher output dirs (``<base>_pN``) into selectable base entries."""
    for tr in (root / "lingbot-map-v2" / "outputs", root.parent / "lingbot" / "lingbot-map-v2" / "outputs"):
        if not tr.is_dir():
            continue
        grouped: dict[str, dict[str, Any]] = {}
        for p in sorted(tr.iterdir()):
            if not p.is_dir() or p.name.startswith((".", "_")) or not any(p.glob("*.npz")):
                continue
            m = SLICE_RE.match(p.name)
            if m:
                entry = grouped.setdefault(m.group("base"), {"parts": 0, "has_full": False})
                entry["parts"] += 1
            else:
                entry = grouped.setdefault(p.name, {"parts": 0, "has_full": False})
                entry["has_full"] = True
        if grouped:
            return [
                {"name": name, "parts": grouped[name]["parts"], "has_full": grouped[name]["has_full"]}
                for name in sorted(grouped)
            ]
    return []


def _ensure_sys_path(path: Path) -> None:
    s = str(path)
    if s not in sys.path:
        sys.path.insert(0, s)


def scan_workspace(root: Path) -> dict[str, Any]:
    """Return a lightweight snapshot of datasets, shards, checkpoints, reports, and plots."""
    root = root.resolve()
    processed, out_dir = root / "data" / "processed", root / "outputs"
    shards = sorted(p.relative_to(root).as_posix() for p in processed.rglob("*.npz")) if processed.is_dir() else []
    ckpts = [
        {
            "path": p.relative_to(root).as_posix(),
            "size_mb": round(p.stat().st_size / 1048576, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
        }
        for p in (sorted(out_dir.rglob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)[:40] if out_dir.is_dir() else [])
    ]
    vid_dir, test_dir = root / "data" / "videos", root / "datasets" / "test"
    dl_dir = root.parent / "datasets" if (root.parent / "datasets").is_dir() else root / "datasets" / "download"
    videos = (
        sorted(p.relative_to(root).as_posix() for p in vid_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
        if vid_dir.is_dir()
        else []
    )
    test_sources = sorted(p.parent.name for p in test_dir.glob("*/dataset.yaml")) if test_dir.is_dir() else []
    test_source_gt = {name: (test_dir / name / "gt" / "trajectory.npz").is_file() for name in test_sources}
    raw_archives = (
        sum(1 for p in dl_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".zip", ".tar", ".tgz", ".gz"})
        if dl_dir.is_dir()
        else 0
    )

    tg_seqs: list[str] = []
    for base in (root / "datasets" / "train" / "tartanground", dl_dir / "tartanground"):
        if base.is_dir():
            for p in sorted(base.glob("*/*/*")):
                if p.is_dir() and ((p / "metadata.zip").is_file() or any(p.glob("pose_*.txt"))):
                    rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
                    if rel not in tg_seqs:
                        tg_seqs.append(rel)

    teacher_output_groups = _discover_teacher_output_groups(root)
    teacher_outputs = [g["name"] for g in teacher_output_groups]

    frame_sources: list[dict[str, str]] = []
    tg_train = root / "datasets" / "train" / "tartanground"
    if tg_train.is_dir():
        for p in sorted(tg_train.glob("*/*/*")):
            if not p.is_dir():
                continue
            img_src = p / "image_lcam_front"
            if not img_src.is_dir():
                img_src = p / "image_lcam_front.zip"
            if not img_src.exists():
                continue
            rel_key = p.relative_to(tg_train).as_posix()
            base = "tg_" + re.sub(r"_data_", "_", rel_key.lower().replace("/", "_"))
            ts = next((t for t in test_sources if t == base), "")
            gt_p = root / "datasets" / "test" / ts / "gt" / "trajectory.npz" if ts else None
            frame_sources.append({
                "dataset": "tartanground",
                "label": rel_key,
                "src": img_src.relative_to(root).as_posix(),
                "seq": f"{base}_teacher",
                "test_source": ts,
                "gt_ref": gt_p.relative_to(root).as_posix() if gt_p and gt_p.is_file() else "",
            })
    gt_train = root / "datasets" / "train" / "grandtour"
    if gt_train.is_dir():
        for p in sorted(gt_train.iterdir()):
            img_src = p / "images" / "hdr_front"
            if p.is_dir() and img_src.is_dir():
                ts = next((t for t in test_sources if p.name.replace("-", "") in t.replace("_", "")), "")
                gt_p = root / "datasets" / "test" / ts / "gt" / "trajectory.npz" if ts else None
                frame_sources.append({
                    "dataset": "grandtour",
                    "label": p.name,
                    "src": img_src.relative_to(root).as_posix(),
                    "seq": "gt_" + p.name.replace("-", ""),
                    "test_source": ts,
                    "gt_ref": gt_p.relative_to(root).as_posix() if gt_p and gt_p.is_file() else "",
                })

    reports: list[dict[str, Any]] = []
    html_dirs: set[Path] = set()
    for rb in (root / "scripts" / "reports", root / "reports"):
        if not rb.is_dir():
            continue
        for hp in sorted(rb.rglob("index.html")):
            html_dirs.add(hp.parent.resolve())
            reports.append({"title": hp.parent.relative_to(root).as_posix(), "html": hp.relative_to(root).as_posix()})
        for jp in sorted(rb.rglob("*.json")):
            if jp.parent.name == "data" and jp.parent.parent.resolve() in html_dirs:
                continue
            if jp.name == "report.json" or "teacher_vs_gt" in jp.name:
                rel = jp.relative_to(root).as_posix()
                reports.append({"title": rel, "json": rel})

    plots = [
        img.relative_to(root).as_posix()
        for pb in (root / "datasets" / "plots", out_dir)
        if pb.is_dir()
        for img in sorted(pb.rglob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True)[:25]
    ][:40]

    train_defaults: dict[str, Any] = {}
    tcfg_p = root / "configs" / "train_distill.yaml"
    if tcfg_p.is_file():
        tc = yaml.safe_load(tcfg_p.read_text(encoding="utf-8")) or {}
        cur = tc.get("curriculum") or {}
        train_defaults = {
            "stage1_steps": int((cur.get("stage1") or {}).get("steps", 150000)),
            "stage2_steps": int((cur.get("stage2") or {}).get("steps", 60000)),
            "max_vram_gb": float((tc.get("hardware") or {}).get("max_vram_gb", 14)),
        }

    latest_log: dict[str, Any] = {}
    log_dir = root / "logs"
    if log_dir.is_dir():
        logs = sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if logs:
            try:
                latest_log = {
                    "file": logs[0].relative_to(root).as_posix(),
                    "tail": logs[0].read_text(encoding="utf-8", errors="replace").splitlines()[-15:],
                }
            except OSError:
                pass

    return {
        "root": str(root),
        "counts": {
            "raw_archives": raw_archives,
            "tg_seqs": len(tg_seqs),
            "shards": len(shards),
            "train_manifest": count_manifest(processed / "train_manifest.json"),
            "val_manifest": count_manifest(processed / "val_manifest.json"),
            "ckpts": len(ckpts),
            "videos": len(videos),
            "test_sources": len(test_sources),
            "reports": len(reports),
        },
        "shards": shards[:120],
        "tg_seqs": tg_seqs[:120],
        "teacher_outputs": teacher_outputs[:120],
        "teacher_output_groups": teacher_output_groups[:120],
        "frame_sources": frame_sources[:120],
        "ckpts": ckpts,
        "videos": videos,
        "test_sources": test_sources,
        "test_source_gt": test_source_gt,
        "reports": reports[:40],
        "plots": plots,
        "calib": read_calib(root),
        "train_defaults": train_defaults,
        "latest_log": latest_log,
    }


def list_stage_items(root: Path, dataset: str = "all") -> list[dict[str, Any]]:
    """Reuse ``datasets/train/stage.py`` to list raw archives and extraction state."""
    root = root.resolve()
    mod_dir = root / "datasets" / "train"
    _ensure_sys_path(mod_dir if mod_dir.is_dir() else REPO_ROOT / "datasets" / "train")
    try:
        import stage as stage_mod  # type: ignore[import-not-found]
    except Exception:
        return []
    datasets = ("tartanground", "grandtour", "tum_rgbd") if dataset == "all" else (dataset,)
    src = root / "datasets" / "download"
    if not src.is_dir() and (root / "data" / "raw").is_dir():
        src = root / "data" / "raw"
    dst = root / "datasets" / "train"
    out: list[dict[str, Any]] = []
    for ds in datasets:
        if ds not in {"tartanground", "grandtour", "tum_rgbd"}:
            continue
        for item in stage_mod.discover_stage_items(ds, src, dst):
            out.append({"dataset": item.dataset, "key": item.key, "extracted": bool(item.extracted)})
    return out


def list_shard_rows(root: Path, dataset: str = "all") -> list[dict[str, Any]]:
    """Reuse ``scripts/dataset/convert/manage_shards.py`` to list sequence shard status."""
    root = root.resolve()
    mod_dir = root / "scripts" / "dataset" / "convert"
    _ensure_sys_path(mod_dir if mod_dir.is_dir() else SCRIPTS_DIR / "dataset" / "convert")
    try:
        import manage_shards as ms_mod  # type: ignore[import-not-found]
    except Exception:
        return []
    datasets = ("tartanground", "tum_rgbd", "grandtour") if dataset == "all" else (dataset,)
    rows = ms_mod.build_rows(
        datasets,
        root / "datasets" / "train",
        root / "datasets" / "download",
        root / "data" / "processed",
    )
    out: list[dict[str, Any]] = []
    for r in ms_mod.printable(rows):
        rel_src = ""
        if r.source is not None:
            try:
                rel_src = r.source.resolve().relative_to(root).as_posix()
            except ValueError:
                rel_src = str(r.source)
        out.append({
            "dataset": r.dataset,
            "key": r.key,
            "source": rel_src,
            "state": r.state,
            "shard_name": r.shard_name,
            "n_parts": int(r.n_parts),
        })
    return out


def get_train_acceptance(root: Path, stage: str = "stage1") -> dict[str, Any]:
    """Reuse ``scripts/train/monitor/check_train_status.py`` for the inline WebUI acceptance card."""
    root = root.resolve()
    mod_dir = root / "scripts" / "train" / "monitor"
    _ensure_sys_path(mod_dir if mod_dir.is_dir() else SCRIPTS_DIR / "train" / "monitor")
    import check_train_status as cts_mod  # type: ignore[import-not-found]

    return cts_mod.evaluate_training_status(root, stage=stage)


def get_train_diagnosis(root: Path, stage: str = "stage1") -> dict[str, Any]:
    """Reuse ``scripts/train/monitor/diagnose_vo_bottleneck.py`` for the inline WebUI diagnosis card."""
    root = root.resolve()
    mod_dir = root / "scripts" / "train" / "monitor"
    _ensure_sys_path(mod_dir if mod_dir.is_dir() else SCRIPTS_DIR / "train" / "monitor")
    import diagnose_vo_bottleneck as diag_mod  # type: ignore[import-not-found]

    return diag_mod.diagnose(root, stage=stage)
