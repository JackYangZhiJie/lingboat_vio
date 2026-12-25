#!/usr/bin/env python3
"""Check whether downloaded raw datasets are complete enough to be used.

Why this exists
---------------
The GrandTour / TartanGround downloads can silently end up with only the small
files (metadata, empty ``tf.tar``) while the heavy image/GT archives are missing —
``2024-10-01-11-47-44`` on this machine is exactly that case. Running this before
uploading a dataset saves hours of transferring something unusable.

What it checks
--------------
TartanGround ``<scene>/<Data_*>/<P####>/``:
  * image count  (``image_<cam>.zip`` or extracted ``image_<cam>/``)
  * depth count  (``depth_<cam>.zip`` or ``depth_<cam>/``)
  * pose rows    (``metadata.zip``: ``pose_<cam>.txt``, or the extracted file)
  * verdict: all three must exist and be equal (10 Hz, one pose per frame)

GrandTour ``<mission>/``:
  * image count  (``images/hdr_front.tar`` or extracted ``images/hdr_front/``)
  * GT odometry  (``data/cpt7_ie_tc_odometry.tar`` or extracted zarr shape)
  * metadata     (number of ``metadata/*.yaml``)
  * verdict: images are required; missing odometry is only a warning (the teacher
    path only needs images, GT is for evaluation)

TUM RGB-D ``<seq>/``:
  * rgb count    (``rgb/``)
  * depth count  (``depth/``)
  * GT rows      (``groundtruth.txt``)
  * verdict: all three must exist; rgb/depth counts may differ because pairing is
    timestamp-based (``convert_tum.py`` associates them)

Usage
-----
  python scripts/dataset/download/check_raw_datasets.py                       # datasets/download/* -> data/raw/* 回退
  python scripts/dataset/download/check_raw_datasets.py --tartanground ../tartanground --grandtour ../grandtour
  python scripts/dataset/download/check_raw_datasets.py --skip-tum

Exit code: 0 = everything usable, 2 = at least one incomplete sequence/mission.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import zipfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
TG_CAMERA = "lcam_front"

ROOT = Path(__file__).resolve().parents[3]


def _default_root(name: str) -> Path:
    """Prefer sibling ../datasets, fall back to in-repo datasets/download and data/raw."""
    for candidate in (
        ROOT.parent / "datasets" / name,
        ROOT / "datasets" / "download" / name,
        ROOT / "data" / "raw" / name,
    ):
        if candidate.is_dir():
            return candidate
    return ROOT.parent / "datasets" / name


def _count_in_zip(path: Path, suffixes: Sequence[str]) -> int:
    try:
        with zipfile.ZipFile(path) as zf:
            return sum(1 for n in zf.namelist() if n.lower().endswith(tuple(suffixes)))
    except (OSError, zipfile.BadZipFile):
        return -1


def _count_in_dir(path: Path, suffixes: Sequence[str]) -> int:
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def _count_images(base: Path, kind: str, camera: str) -> int:
    """Count files from ``<kind>_<camera>/`` or ``<kind>_<camera>.zip`` (-1 = missing)."""
    folder = base / f"{kind}_{camera}"
    archive = base / f"{kind}_{camera}.zip"
    if folder.is_dir():
        return _count_in_dir(folder, IMAGE_SUFFIXES)
    if archive.is_file():
        return _count_in_zip(archive, IMAGE_SUFFIXES)
    return -1


def _count_pose_rows(base: Path, camera: str) -> int:
    pose_file = base / f"pose_{camera}.txt"
    if pose_file.is_file():
        return len(pose_file.read_text(encoding="utf-8").splitlines())
    meta = base / "metadata.zip"
    if meta.is_file():
        try:
            with zipfile.ZipFile(meta) as zf:
                member = f"pose_{camera}.txt"
                if member in zf.namelist():
                    return len(zf.read(member).decode("utf-8").splitlines())
        except (OSError, zipfile.BadZipFile):
            return -1
    return -1


def check_tartanground(root: Path, camera: str = TG_CAMERA) -> List[Tuple[str, int, int, int, str]]:
    rows = []
    if not root.is_dir():
        return rows
    seen = set()
    for base in sorted(root.glob("*/*/*")):
        if not base.is_dir() or base in seen:
            continue
        if not (any(base.glob(f"image_{camera}*")) or any(base.glob(f"depth_{camera}*"))):
            continue
        seen.add(base)
        images = _count_images(base, "image", camera)
        depth = _count_images(base, "depth", camera)
        poses = _count_pose_rows(base, camera)
        problems = []
        if images <= 0:
            problems.append(f"缺 image_{camera}")
        if depth <= 0:
            problems.append(f"缺 depth_{camera}")
        if poses <= 0:
            problems.append("缺 pose（metadata.zip）")
        if images > 0 and depth > 0 and depth != images:
            problems.append(f"depth({depth}) != image({images})")
        if images > 0 and poses > 0 and poses != images:
            problems.append(f"pose({poses}) != image({images})")
        verdict = "OK" if not problems else "INCOMPLETE: " + ", ".join(problems)
        rows.append((str(base.relative_to(root)), images, depth, poses, verdict))
    return rows


def _count_tar_files(path: Path) -> int:
    try:
        with tarfile.open(path) as tf:
            return sum(1 for m in tf.getmembers() if m.isfile())
    except (OSError, tarfile.TarError):
        return -1


def _zarr_len(path: Path) -> int:
    """Read ``shape[0]`` from an extracted zarr array directory."""
    meta = path / ".zarray"
    if not meta.is_file():
        return -1
    try:
        return int(json.loads(meta.read_text(encoding="utf-8"))["shape"][0])
    except (OSError, ValueError, KeyError, IndexError):
        return -1


def check_grandtour(root: Path) -> List[Tuple[str, int, int, int, str]]:
    rows = []
    if not root.is_dir():
        return rows
    for mission in sorted(p for p in root.iterdir() if p.is_dir()):
        if not any((mission / d).exists() for d in ("images", "data", "metadata")):
            continue

        img_tar = mission / "images" / "hdr_front.tar"
        img_dir = mission / "images" / "hdr_front"
        if img_dir.is_dir():
            images = _count_in_dir(img_dir, IMAGE_SUFFIXES)
        elif img_tar.is_file():
            images = _count_tar_files(img_tar)
        else:
            images = -1

        odom_dir = mission / "data" / "cpt7_ie_tc_odometry"
        odom_tar = mission / "data" / "cpt7_ie_tc_odometry.tar"
        if odom_dir.is_dir():
            odom = _zarr_len(odom_dir / "pose_pos")
        elif odom_tar.is_file() and odom_tar.stat().st_size > 0:
            odom = 0  # present; sample count stays unknown without a zarr reader
        else:
            odom = -1

        meta_dir = mission / "metadata"
        metadata = len(list(meta_dir.glob("*.yaml"))) if meta_dir.is_dir() else 0

        if images <= 0:
            verdict = "INCOMPLETE: 缺 images/hdr_front.tar（无法训练）"
        elif odom < 0:
            verdict = "OK (warn: 缺 cpt7 里程计，只能训练不能评测)"
        else:
            verdict = "OK"
        rows.append((mission.name, images, odom, metadata, verdict))
    return rows


def check_tum(root: Path) -> List[Tuple[str, int, int, int, str]]:
    """TUM RGB-D: require ``rgb/`` + ``depth/`` + ``groundtruth.txt``."""
    rows = []
    if not root.is_dir():
        return rows
    for seq in sorted(p for p in root.iterdir() if p.is_dir()):
        gt_file = seq / "groundtruth.txt"
        if not gt_file.is_file():
            continue
        rgb = _count_in_dir(seq / "rgb", IMAGE_SUFFIXES) if (seq / "rgb").is_dir() else -1
        depth = _count_in_dir(seq / "depth", IMAGE_SUFFIXES) if (seq / "depth").is_dir() else -1
        poses = sum(
            1 for line in gt_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        )
        problems = []
        if rgb <= 0:
            problems.append("缺 rgb/")
        if depth <= 0:
            problems.append("缺 depth/")
        if poses <= 0:
            problems.append("缺 groundtruth.txt 位姿")
        verdict = "OK" if not problems else "INCOMPLETE: " + ", ".join(problems)
        rows.append((seq.name, rgb, depth, poses, verdict))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check raw TartanGround / GrandTour completeness.")
    parser.add_argument("--tartanground", type=Path, default=None,
                        help="Default: datasets/download/tartanground, else data/raw/tartanground.")
    parser.add_argument("--grandtour", type=Path, default=None,
                        help="Default: datasets/download/grandtour, else data/raw/grandtour.")
    parser.add_argument("--tum", type=Path, default=None,
                        help="Default: datasets/download/tum_rgbd, else data/raw/tum_rgbd.")
    parser.add_argument("--camera", default=TG_CAMERA, help="TartanGround camera (default lcam_front)")
    parser.add_argument(
        "--skip-tartanground", action="store_true", help="Do not scan TartanGround"
    )
    parser.add_argument("--skip-grandtour", action="store_true", help="Do not scan GrandTour")
    parser.add_argument("--skip-tum", action="store_true", help="Do not scan TUM RGB-D")
    args = parser.parse_args(argv)

    tg_root = args.tartanground or _default_root("tartanground")
    gt_root = args.grandtour or _default_root("grandtour")
    tum_root = args.tum or _default_root("tum_rgbd")
    incomplete = 0

    if not args.skip_tartanground:
        tg = check_tartanground(tg_root, args.camera)
        print(f"=== TartanGround ({tg_root}) ===")
        if not tg:
            print("  (没有找到序列)")
        else:
            print(f"  {'sequence':52s} {'images':>7} {'depth':>7} {'poses':>7}  verdict")
            for seq, images, depth, poses, verdict in tg:
                print(f"  {seq:52s} {images:7d} {depth:7d} {poses:7d}  {verdict}")
                if verdict != "OK":
                    incomplete += 1

    if not args.skip_grandtour:
        gt = check_grandtour(gt_root)
        print(f"\n=== GrandTour ({gt_root}) ===")
        if not gt:
            print("  (没有找到 mission)")
        else:
            print(f"  {'mission':28s} {'images':>7} {'odom':>7} {'yaml':>5}  verdict")
            for mission, images, odom, metadata, verdict in gt:
                odom_text = "?" if odom == 0 else str(odom)
                print(f"  {mission:28s} {images:7d} {odom_text:>7} {metadata:5d}  {verdict}")
                if verdict.startswith("INCOMPLETE"):
                    incomplete += 1

    if not args.skip_tum:
        tum = check_tum(tum_root)
        print(f"\n=== TUM RGB-D ({tum_root}) ===")
        if not tum:
            print("  (没有找到序列)")
        else:
            print(f"  {'sequence':42s} {'rgb':>7} {'depth':>7} {'poses':>7}  verdict")
            for seq, rgb, depth, poses, verdict in tum:
                print(f"  {seq:42s} {rgb:7d} {depth:7d} {poses:7d}  {verdict}")
                if verdict != "OK":
                    incomplete += 1

    print("\n=== summary ===")
    if incomplete:
        print(f"{incomplete} 个序列/mission 不完整 —— 先补齐再训练/上传。")
        return 2
    print("全部可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
