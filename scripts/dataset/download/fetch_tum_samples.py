#!/usr/bin/env python3
"""Fetch two ready-to-use ground-robot test sequences from the public TUM RGB-D set.

Why TUM RGB-D
-------------
* **Millimetre-level motion-capture ground truth** (not teacher pseudo-GT), so the
  resulting shard is a genuinely independent evaluation set.
* ``freiburg2_pioneer_slam`` was recorded on a **Pioneer ground robot** at low
  camera height -- the closest public match to a quadruped / low-viewpoint rig.
* Licence: CC BY 4.0 (free for commercial use, cite the TUM RGB-D paper).

What this script produces
-------------------------
    data/raw/tum_rgbd/rgbd_dataset_freiburg2_pioneer_slam/   原始下载
    data/frames/tum_pioneer_slam/frame_000000.png ...        10 fps 有序帧（喂教师用）
    data/processed/tum_pioneer_slam.npz                      --to-shard：直接可训练的 shard
    data/videos/tum_pioneer_slam.mp4                         --make-videos：真 mp4（需要 ffmpeg）

The ``--to-shard`` path needs **no teacher, no GPU**: TUM ships aligned depth and
metric GT poses, so the shard is built straight from the archive.

Usage
-----
    python datasets/download/download.py --dataset tum_rgbd --to-shard   # 推荐的统一入口
    python scripts/dataset/download/fetch_tum_samples.py                       # 下载 + 出帧（两个序列）
    python scripts/dataset/download/fetch_tum_samples.py --to-shard            # 再直接生成 data/processed/*.npz
    python scripts/dataset/download/fetch_tum_samples.py --make-videos         # 再合成 mp4
    python scripts/dataset/download/fetch_tum_samples.py --only tum_pioneer_slam
    python scripts/dataset/download/fetch_tum_samples.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TUM_RAW_DIR = REPO_ROOT.parent / "datasets" / "tum_rgbd"

import numpy as np

# Official TUM RGB-D intrinsics (fx, fy, cx, cy) in pixels.
TUM_INTRINSICS: Dict[str, Tuple[float, float, float, float]] = {
    "freiburg1": (517.306408, 516.469215, 318.643040, 255.313989),
    "freiburg2": (520.908620, 521.007327, 325.141442, 249.701764),
    "freiburg3": (535.4, 539.2, 320.1, 247.6),
}

SEQUENCES: Dict[str, Dict[str, str]] = {
    "tum_pioneer_slam": {
        "camera": "freiburg2",
        "folder": "rgbd_dataset_freiburg2_pioneer_slam",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam.tgz",
        "note": "Pioneer 地面机器人，低视角，米级室内长序列（最贴近四足）",
    },
    "tum_desk": {
        "camera": "freiburg1",
        "folder": "rgbd_dataset_freiburg1_desk",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        "note": "手持 Kinect 桌面环绕，近景弱纹理与遮挡（补室内近距离样本）",
    },
}

# TUM depth PNGs store millimetres / 5000.
DEPTH_SCALE = 5000.0


# --------------------------------------------------------------------------- IO
def download(url: str, dest: Path, timeout: int = 60) -> Path:
    """Resumable download (skips when the file is already complete)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    resume_at = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={resume_at}-"} if resume_at else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        total = response.headers.get("Content-Length")
        total = int(total) + resume_at if total else None
        mode = "ab" if resume_at and response.status == 206 else "wb"
        if mode == "wb":
            resume_at = 0
        with open(dest, mode) as handle:
            done = resume_at
            while True:
                chunk = response.read(4 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  [get] {dest.name}: {done / total * 100:5.1f}%", end="", flush=True)
    print()
    return dest


def extract(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(path=dest)
    return dest


# ---------------------------------------------------------------- TUM parsing
def read_associations(seq_dir: Path, max_dt: float = 0.02) -> List[Tuple[float, str, str]]:
    """Return ``[(rgb_timestamp, rgb_rel, depth_rel), ...]`` sorted by time."""
    assoc = seq_dir / "associated.txt"
    if assoc.is_file():
        rows: List[Tuple[float, str, str]] = []
        for line in assoc.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                rows.append((float(parts[0]), parts[1], parts[3]))
        return rows

    # Fallback: nearest-timestamp pairing between rgb.txt and depth.txt.
    def read_list(name: str) -> List[Tuple[float, str]]:
        path = seq_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing; is this really a TUM RGB-D sequence?")
        out: List[Tuple[float, str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            ts, rel = line.split()[:2]
            out.append((float(ts), rel))
        return out

    rgb, depth = read_list("rgb.txt"), read_list("depth.txt")
    depth_ts = np.array([t for t, _ in depth])
    rows = []
    for ts, rel in rgb:
        idx = int(np.argmin(np.abs(depth_ts - ts)))
        if abs(depth_ts[idx] - ts) <= max_dt:
            rows.append((ts, rel, depth[idx][1]))
    return rows


def read_groundtruth(seq_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """``groundtruth.txt``: timestamp tx ty tz qx qy qz qw (cam -> world, metres)."""
    path = seq_dir / "groundtruth.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing")
    stamps: List[float] = []
    poses: List[np.ndarray] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [float(v) for v in line.split()]
        if len(parts) != 8:
            continue
        stamps.append(parts[0])
        poses.append(_tum_pose_to_matrix(parts[1:]))
    return np.asarray(stamps, dtype=np.float64), np.stack(poses, axis=0)


def _tum_pose_to_matrix(values: List[float]) -> np.ndarray:
    tx, ty, tz, qx, qy, qz, qw = values
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 2.0 / n if n > 0 else 0.0
    rot = np.array(
        [
            [1 - s * (qy * qy + qz * qz), s * (qx * qy - qz * qw), s * (qx * qz + qy * qw)],
            [s * (qx * qy + qz * qw), 1 - s * (qx * qx + qz * qz), s * (qy * qz - qx * qw)],
            [s * (qx * qz - qy * qw), s * (qy * qz + qx * qw), 1 - s * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = [tx, ty, tz]
    return pose


def read_rgb_timestamps(seq_dir: Path) -> List[float]:
    path = seq_dir / "rgb.txt"
    if not path.is_file():
        return []
    out: List[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        out.append(float(line.split()[0]))
    return out


# ------------------------------------------------------------------ exporters
def _import_cv2():
    import cv2  # noqa: PLC0415 - optional dependency, imported lazily for clearer errors

    return cv2


def export_frames(seq_dir: Path, out_dir: Path, fps: float = 10.0, max_frames: int = 0) -> int:
    """Copy RGB frames at a uniform ``fps`` into ``out_dir`` as frame_%06d.png."""
    cv2 = _import_cv2()
    rows = read_associations(seq_dir)
    if not rows:
        raise ValueError(f"no rgb/depth pairs found in {seq_dir}")

    # Uniform resampling on the (associated) timestamp axis.
    t = np.asarray([r[0] for r in rows], dtype=np.float64)
    if t.max() == t.min():
        t = np.arange(len(rows), dtype=np.float64)
    keep = np.unique(np.searchsorted(t, np.arange(t.min(), t.max(), 1.0 / fps)))
    keep = keep[keep < len(rows)]
    if max_frames:
        keep = keep[:max_frames]

    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already has files; pass a new name or delete it first")
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, idx in enumerate(keep):
        rel = rows[int(idx)][1]
        image = cv2.imread(str(seq_dir / rel), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read {seq_dir / rel}")
        cv2.imwrite(str(out_dir / f"frame_{i:06d}.png"), image)
    return len(keep)


def export_shard(
    seq_dir: Path,
    out_npz: Path,
    fps: float = 10.0,
    max_frames: int = 0,
    max_dt: float = 0.02,
    depth_stride: int = 4,
    camera: Optional[str] = None,
) -> Dict[str, float]:
    """Build a training shard straight from TUM (metric GT + aligned depth, no teacher)."""
    cv2 = _import_cv2()
    rows = read_associations(seq_dir, max_dt=max_dt)
    gt_stamps, gt_poses = read_groundtruth(seq_dir)
    if not rows:
        raise ValueError(f"no usable frames in {seq_dir}")

    t = np.asarray([r[0] for r in rows], dtype=np.float64)
    keep = np.unique(np.searchsorted(t, np.arange(t.min(), t.max(), 1.0 / fps)))
    keep = keep[keep < len(rows)]
    if max_frames:
        keep = keep[:max_frames]

    images: List[np.ndarray] = []
    depths: List[np.ndarray] = []
    poses: List[np.ndarray] = []
    used_stamps: List[float] = []
    for idx in keep:
        ts = float(t[int(idx)])
        _, rel_rgb, rel_depth = rows[int(idx)]
        image = cv2.imread(str(seq_dir / rel_rgb), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(seq_dir / rel_depth), cv2.IMREAD_UNCHANGED)
        if image is None or depth is None:
            continue
        nearest = int(np.argmin(np.abs(gt_stamps - ts)))
        if abs(gt_stamps[nearest] - ts) > max_dt:
            continue  # no GT at this instant (start/end of the Vicon coverage)
        h, w = image.shape[:2]
        depth_m = depth.astype(np.float32) / DEPTH_SCALE
        small = cv2.resize(depth_m, (max(1, w // depth_stride), max(1, h // depth_stride)), cv2.INTER_NEAREST)
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        depths.append(small.astype(np.float16))
        poses.append(gt_poses[nearest].astype(np.float32))
        used_stamps.append(ts)

    if len(images) < 8:
        raise ValueError(
            f"only {len(images)} frames survived GT/association filtering; need >= 8. "
            f"Check that groundtruth.txt overlaps rgb.txt in {seq_dir}"
        )

    fx, fy, cx, cy = _tum_intrinsics(seq_dir, camera)
    n = len(images)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        images=np.stack(images, axis=0),
        intrinsics=np.tile(np.array([fx, fy, cx, cy], np.float32), (n, 1)),
        pose_c2w_metric=np.stack(poses, axis=0),
        depth_metric=np.stack(depths, axis=0),
        depth_conf=np.ones(np.stack(depths, axis=0).shape, np.float16),
        scale_valid=np.array(True),
        timestamps=np.asarray(used_stamps, dtype=np.float64),
    )
    path_len = float(np.linalg.norm(np.diff(np.stack(poses)[:, :3, 3], axis=0), axis=1).sum())
    return {"frames": n, "length_m": path_len}


def make_video(frames_dir: Path, out_mp4: Path, fps: float = 10.0) -> None:
    import subprocess

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH (apt install -y ffmpeg)")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%06d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        check=True,
    )


SEQUENCES_BY_FOLDER = {v["folder"]: v["camera"] for v in SEQUENCES.values()}


def _tum_intrinsics(seq_dir: Path, camera: Optional[str] = None) -> Tuple[float, float, float, float]:
    """Resolve ``(fx, fy, cx, cy)`` from ``--camera`` or the known sequence folder."""
    name = camera or SEQUENCES_BY_FOLDER.get(seq_dir.name)
    if name is None:
        raise ValueError(
            f"未知的 TUM 序列目录 {seq_dir.name!r}：请用 camera= 指定 "
            f"freiburg1 / freiburg2 / freiburg3"
        )
    if name not in TUM_INTRINSICS:
        raise ValueError(f"未知 TUM 相机 {name!r}；可选：{sorted(TUM_INTRINSICS)}")
    return TUM_INTRINSICS[name]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch two ground-robot test sequences from TUM RGB-D.")
    parser.add_argument("--only", nargs="*", default=None, help="Subset of sequence names (default: both).")
    parser.add_argument("--fps", type=float, default=10.0, help="Resampled frame rate (default 10).")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap frames per sequence (0 = all).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_TUM_RAW_DIR)
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--shard-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--to-shard", action="store_true", help="Also build data/processed/<name>.npz (no teacher needed).")
    parser.add_argument("--make-videos", action="store_true", help="Also encode data/videos/<name>.mp4 (needs ffmpeg).")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass HTTP(S)/ALL proxy env vars for direct download.")
    parser.add_argument("--list", action="store_true", help="List sequences and exit.")
    args = parser.parse_args()

    if args.no_proxy:
        for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            os.environ.pop(k, None)
        os.environ["no_proxy"] = "*"
        os.environ["NO_PROXY"] = "*"
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    names = args.only or list(SEQUENCES)
    if args.list:
        for name, meta in SEQUENCES.items():
            print(f"{name:20s} {meta['note']}\n{'':20s} {meta['url']}")
        return 0

    for name in names:
        if name not in SEQUENCES:
            raise SystemExit(f"unknown sequence {name!r}; choose from {list(SEQUENCES)}")
        meta = SEQUENCES[name]
        seq_dir = args.raw_dir / meta["folder"]
        print(f"\n=== {name} :: {meta['note']}")

        if not seq_dir.is_dir():
            archive = args.raw_dir / f"{meta['folder']}.tgz"
            if not archive.is_file():
                print(f"[download] {meta['url']}")
                download(meta["url"], archive)
            print(f"[extract] {archive.name}")
            extract(archive, args.raw_dir)
        else:
            print(f"[skip] 已有 {seq_dir}")

        frames_dir = args.frames_dir / name
        if frames_dir.is_dir() and any(frames_dir.iterdir()):
            count = len(list(frames_dir.glob("frame_*.png")))
            print(f"[skip] 帧目录已存在（{count} frames）: {frames_dir}")
        else:
            count = export_frames(seq_dir, frames_dir, fps=args.fps, max_frames=args.max_frames)
            print(f"[frames] {count} frames @ {args.fps:g} fps -> {frames_dir}")

        if args.to_shard:
            shard = args.shard_dir / f"{name}.npz"
            stats = export_shard(seq_dir, shard, fps=args.fps, max_frames=args.max_frames)
            print(
                f"[shard] {stats['frames']} frames, GT 轨迹长度 {stats['length_m']:.2f} m -> {shard}"
            )

        if args.make_videos:
            video = args.videos_dir / f"{name}.mp4"
            make_video(frames_dir, video, fps=args.fps)
            print(f"[video] {video}")

    print("\n下一步：")
    print("  # 若只想要帧（用教师补深度）:")
    print("  conda activate lingbot-map2")
    print("  python scripts/dataset/teacher/run_teacher.py --seq tum_pioneer_slam --conda-env lingbot-map2")
    print("\n  # 若用了 --to-shard（自带米制真值，无需教师）:")
    print("  python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.5")
    print("  python scripts/test/odometry/batch_odometry.py --ckpt <best.pt> \\")
    print("      --manifest data/processed/val_manifest.json --mode incremental --t-base-cam \\")
    print("      --out-root outputs/odom/tum_test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
