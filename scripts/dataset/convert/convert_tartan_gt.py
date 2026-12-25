#!/usr/bin/env python3
"""Build a training shard directly from TartanGround ground truth (no teacher).

Why this exists
---------------
The old route-A notes used to assume TartanGround only ships RGB, so depth and poses had to
come from the LingBot-Map 2.0 teacher. That is wrong: every TartanGround sequence
also ships **exact metric depth** and **exact 6-DoF poses** for all 12 cameras.
Using them means:

* no teacher inference at all (no GPU, no CC BY-NC pseudo-labels),
* every frame can be used (the teacher path had to subsample to stay affordable),
* ``scale_valid=True`` -> the absolute metric pose loss is active,
* supervision is exact instead of distilled noise.

File layout of one extracted sequence (``<seq-dir>``)::

    image_<cam>/000000_<cam>.png             RGB, 640x640
    depth_<cam>/000000_<cam>_depth.png       float32 packed into a 4-channel PNG
    pose_<cam>.txt                           one line per frame: tx ty tz qx qy qz qw
    metadata.zip                             same pose files + collection_config.yaml
    collection_config.yaml                   camera id -> name map
    P####_metadata.json                      trajectory generation parameters

The zips may stay zipped: if ``image_<cam>/`` (or ``depth_<cam>/``) is missing the
matching ``image_<cam>.zip`` / ``depth_<cam>.zip`` is read in place, and
``pose_<cam>.txt`` is taken from ``metadata.zip`` when not extracted.

Verified conventions (castacks/tartanairpy, examples/accumulate_pointcloud.py)
-----------------------------------------------------------------------------
* intrinsics: ``fx = fy = (W / 2) / tan(fov / 2)`` (AirSim horizontal FOV,
  default 90 deg -> 320 px for the 640x640 release), principal point at centre;
* depth: planar depth along the optical axis, in **metres**;
* pose: 7 numbers = (tx, ty, tz, qx, qy, qz, qw), **camera-to-world**, in the
  AirSim NED camera frame (x forward, y right, z down);
* this script rotates the rotation into the project's OpenCV camera frame
  (x right, y down, z forward), which is what the student and the runtime use.

Usage
-----
# inspect only
python scripts/dataset/convert/convert_tartan_gt.py --seq-dir ../tartanground/AbandonedCable/Data_diff/P1000 --dry-run

# build one shard (all frames)
python scripts/dataset/convert/convert_tartan_gt.py \
    --seq-dir ../tartanground/AbandonedCable/Data_diff/P1000 \
    --seq tg_abandonedcable_p1000

# long sequences: split into parts of 400 frames (still no frame dropped)
python scripts/dataset/convert/convert_tartan_gt.py --seq-dir ... --seq tg_x --frames-per-shard 400
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# OpenCV camera axes expressed in AirSim NED camera axes.
#   opencv x (right)   = ned y
#   opencv y (down)    = ned z
#   opencv z (forward) = ned x
NED_TO_OPENCV = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(qx, qy, qz, qw) -> 3x3 rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm([x, y, z, w])
    if n < 1e-12:
        raise ValueError("zero quaternion in pose file")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose7_to_c2w(pose: np.ndarray) -> np.ndarray:
    """(tx, ty, tz, qx, qy, qz, qw) in NED camera axes -> OpenCV c2w 4x4."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_to_rot(pose[3:7]) @ NED_TO_OPENCV
    T[:3, 3] = pose[:3]
    return T


def decode_depth_png(buf: bytes) -> np.ndarray:
    """TartanAir/TartanGround depth: float32 little-endian packed into BGRA.

    ``cv2`` decodes the 4-channel PNG as BGRA, whose byte order *is* the
    little-endian float32 order, so ``view('<f4')`` recovers metres.
    """
    raw = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("cannot decode depth png")
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(f"unexpected depth png shape/dtype: {raw.shape} {raw.dtype}")
    depth = raw.view("<f4")[..., 0].copy()
    return depth


def decode_rgb(buf: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode rgb image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class SequenceSource:
    """Read frames/depth/poses from extracted folders or from the shipped zips."""

    def __init__(self, seq_dir: Path, camera: str) -> None:
        self.seq_dir = seq_dir
        self.camera = camera
        self._img_zip: Optional[zipfile.ZipFile] = None
        self._depth_zip: Optional[zipfile.ZipFile] = None
        self._meta_zip: Optional[zipfile.ZipFile] = None
        self._img_names: List[str] = []
        self._depth_names: Dict[str, str] = {}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _image_names_in_zip(zf: zipfile.ZipFile) -> List[str]:
        return sorted(n for n in zf.namelist() if n.lower().endswith(IMAGE_SUFFIXES))

    @staticmethod
    def _open_zip(path: Path) -> zipfile.ZipFile:
        zf = zipfile.ZipFile(path)
        zf._lingbot_name = path.name  # type: ignore[attr-defined]
        return zf

    # ---------------------------------------------------------------- context
    def __enter__(self) -> "SequenceSource":
        img_dir = self.seq_dir / f"image_{self.camera}"
        img_zip = self.seq_dir / f"image_{self.camera}.zip"
        depth_dir = self.seq_dir / f"depth_{self.camera}"
        depth_zip = self.seq_dir / f"depth_{self.camera}.zip"
        meta_zip = self.seq_dir / "metadata.zip"

        if img_dir.is_dir():
            self._img_names = [str(p) for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]
        elif img_zip.is_file():
            self._img_zip = self._open_zip(img_zip)
            self._img_names = self._image_names_in_zip(self._img_zip)
        else:
            raise SystemExit(f"[error] 找不到 {img_dir} 或 {img_zip}")

        if depth_dir.is_dir():
            names = sorted(p.name for p in depth_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            self._depth_names = {self._frame_key(n): str(depth_dir / n) for n in names}
        elif depth_zip.is_file():
            self._depth_zip = self._open_zip(depth_zip)
            for n in self._image_names_in_zip(self._depth_zip):
                self._depth_names[self._frame_key(n)] = n
        else:
            raise SystemExit(f"[error] 找不到 {depth_dir} 或 {depth_zip}（GT 路线必须有深度）")

        pose_path = self.seq_dir / f"pose_{self.camera}.txt"
        if pose_path.is_file():
            self._pose_buf: Optional[bytes] = pose_path.read_bytes()
            self._pose_origin = str(pose_path)
        elif meta_zip.is_file():
            self._meta_zip = self._open_zip(meta_zip)
            member = f"pose_{self.camera}.txt"
            if member not in self._meta_zip.namelist():
                raise SystemExit(f"[error] metadata.zip 里没有 {member}")
            self._pose_buf = self._meta_zip.read(member)
            self._pose_origin = f"{meta_zip}:{member}"
        else:
            raise SystemExit(f"[error] 找不到 {pose_path} 或 {meta_zip}")

        self._meta_json = None
        if self._meta_zip is not None:
            for n in self._meta_zip.namelist():
                if n.endswith("_metadata.json"):
                    self._meta_json = json.loads(self._meta_zip.read(n).decode("utf-8"))
                    break
        else:
            for p in self.seq_dir.glob("*_metadata.json"):
                self._meta_json = json.loads(p.read_text(encoding="utf-8"))
                break
        return self

    def __exit__(self, *exc: object) -> None:
        for zf in (self._img_zip, self._depth_zip, self._meta_zip):
            if zf is not None:
                zf.close()

    # ---------------------------------------------------------------- access
    @staticmethod
    def _frame_key(name: str) -> str:
        """``000123_lcam_front_depth.png`` -> ``000123``."""
        m = re.match(r"(\d+)", Path(name).name)
        if not m:
            raise ValueError(f"cannot parse frame index from {name}")
        return m.group(1)

    def frame_count(self) -> int:
        return len(self._img_names)

    @property
    def metadata(self) -> Optional[dict]:
        return self._meta_json

    def read_image(self, i: int) -> np.ndarray:
        name = self._img_names[i]
        if self._img_zip is not None:
            return decode_rgb(self._img_zip.read(name))
        return decode_rgb(Path(name).read_bytes())

    def read_depth(self, i: int) -> np.ndarray:
        key = self._frame_key(self._img_names[i])
        target = self._depth_names.get(key)
        if target is None:
            raise SystemExit(f"[error] 第 {i} 帧（{key}）没有对应深度图")
        if self._depth_zip is not None:
            return decode_depth_png(self._depth_zip.read(target))
        return decode_depth_png(Path(target).read_bytes())

    def read_poses(self) -> np.ndarray:
        assert self._pose_buf is not None
        poses = np.loadtxt(io.BytesIO(self._pose_buf))
        poses = np.atleast_2d(poses)
        if poses.shape[1] < 7:
            raise SystemExit(f"[error] {self._pose_origin} 列数 {poses.shape[1]} < 7")
        return poses[:, :7]


def intrinsics_from_size(h: int, w: int, fov_deg: float) -> Tuple[float, float, float, float]:
    """AirSim FOV is horizontal -> fx = fy = (w/2) / tan(fov/2); principal point centred."""
    f = (w / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    return float(f), float(f), w / 2.0, h / 2.0


def stale_parts(out_dir: Path, seq: str, targets: Sequence[Path]) -> List[Path]:
    """Older ``<seq>_pN`` files this run will not rewrite.

    Re-running with a different ``--frames-per-shard`` (or after a crash) can leave
    parts from the previous run behind; they would duplicate frames in training.
    Only files that strictly belong to ``seq`` are considered (so ``..._p1000``
    sequence names are never touched by a ``..._p1`` run).
    """
    keep = {t.name for t in targets}
    pattern = re.compile(rf"^{re.escape(seq)}_p\d{{1,3}}\.npz$")
    return [
        p
        for p in sorted(out_dir.glob(f"{seq}_p*.npz"))
        if p.name not in keep and pattern.match(p.name)
    ]


def depth_to_conf(depth: np.ndarray, min_depth: float = 0.05, max_depth: float = 200.0) -> np.ndarray:
    """1.0 = ignore (sky / invalid), 3.0 = valid GT depth (w = conf-1 = 2 in the loss)."""
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    conf = np.ones(depth.shape, dtype=np.float32)
    conf[valid] = 3.0
    return conf


def build_shard(
    source: SequenceSource,
    seq: str,
    out_path: Path,
    fov_deg: float,
    max_frames: int = 0,
    start: int = 0,
) -> Dict[str, object]:
    total = source.frame_count()
    poses_all = source.read_poses()
    if total != len(poses_all):
        raise SystemExit(
            f"[error] {seq}: {total} 张图像 vs {len(poses_all)} 行位姿，"
            "图像与位姿不是同一条序列（或下载不完整）"
        )
    if max_frames and max_frames > 0:
        total = min(total, max_frames)
    indices = list(range(start, min(start + total, source.frame_count())))
    if not indices:
        raise SystemExit("[error] 空序列")

    first = source.read_image(indices[0])
    h, w = first.shape[:2]
    fx, fy, cx, cy = intrinsics_from_size(h, w, fov_deg)

    images = np.empty((len(indices), h, w, 3), dtype=np.uint8)
    depth_full = np.empty((len(indices), h, w), dtype=np.float32)
    poses = np.empty((len(indices), 4, 4), dtype=np.float64)

    for k, i in enumerate(indices):
        img = first if k == 0 else source.read_image(i)
        if img.shape[:2] != (h, w):
            raise SystemExit(f"[error] 图像尺寸不一致：第 {i} 帧 {img.shape[:2]} vs {h, w}")
        d = source.read_depth(i)
        if d.shape[:2] != (h, w):
            raise SystemExit(f"[error] 深度尺寸 {d.shape[:2]} 与图像 {h, w} 不一致（第 {i} 帧）")
        images[k] = img
        depth_full[k] = d
        poses[k] = pose7_to_c2w(poses_all[i])

    conf_full = depth_to_conf(depth_full)
    # Zero out sky / invalid pixels so nothing downstream can pick up 2000 m values.
    depth_full[conf_full <= 1.0] = 0.0
    d_h, d_w = h // 4, w // 4
    depth_small = np.stack(
        [cv2.resize(d, (d_w, d_h), interpolation=cv2.INTER_NEAREST) for d in depth_full]
    ).astype(np.float16)
    conf_small = np.stack(
        [cv2.resize(c, (d_w, d_h), interpolation=cv2.INTER_NEAREST) for c in conf_full]
    ).astype(np.float16)

    intr = np.tile(np.array([fx, fy, cx, cy], dtype=np.float32), (len(indices), 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        images=images,
        intrinsics=intr,
        pose_c2w_metric=poses.astype(np.float32),
        depth_metric=depth_small,
        depth_conf=conf_small,
        scale_valid=np.array(True),
    )

    path_len = float(
        np.sum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1))
    ) if len(poses) > 1 else 0.0
    return {
        "frames": len(indices),
        "size_mb": round(out_path.stat().st_size / 1e6, 1),
        "path_len_m": round(path_len, 2),
        "intrinsics": (round(fx, 2), round(fy, 2), round(cx, 2), round(cy, 2)),
        "valid_depth_ratio": round(float(np.mean(conf_small > 1.0)), 3),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="TartanGround GT (RGB + depth + pose) -> LingBot-Mono-VO training shard."
    )
    parser.add_argument("--seq-dir", type=Path, required=True, help="解压后的序列目录（也可以只有 zip）")
    parser.add_argument("--seq", default=None, help="输出序列名（默认取目录名，小写）")
    parser.add_argument("--camera", default="lcam_front", help="使用哪个相机（默认 lcam_front）")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="shard 输出目录")
    parser.add_argument("--fov-deg", type=float, default=90.0, help="AirSim 水平 FOV（默认 90）")
    parser.add_argument("--max-frames", type=int, default=0, help="最多用多少帧（0 = 全部）")
    parser.add_argument("--start", type=int, default=0, help="从第几帧开始（默认 0）")
    parser.add_argument(
        "--frames-per-shard",
        type=int,
        default=0,
        help="长序列拆成多段（每段 N 帧，0 = 不拆）；帧不会丢，只是分文件",
    )
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 shard")
    parser.add_argument("--dry-run", action="store_true", help="只打印将生成什么，不写盘")
    args = parser.parse_args(argv)

    seq_dir = args.seq_dir.resolve()
    if not seq_dir.is_dir():
        raise SystemExit(f"[error] {seq_dir} 不存在")
    seq = args.seq or seq_dir.name.lower()

    with SequenceSource(seq_dir, args.camera) as source:
        total = source.frame_count()
        poses = source.read_poses()
        sample = source.read_image(0)
        h, w = sample.shape[:2]
        fx, fy, cx, cy = intrinsics_from_size(h, w, args.fov_deg)
        meta = source.metadata or {}

        print(f"[seq ] {seq}  ({seq_dir})")
        print(f"[cam ] {args.camera}: {total} frames, {len(poses)} pose rows, {w}x{h}")
        if meta:
            print(
                "[meta] type={} path_length={}m num_poses={} time_step={}s robot_height={}m".format(
                    meta.get("type"), meta.get("path_length"), meta.get("num_poses"),
                    meta.get("time_step"), meta.get("robot_height"),
                )
            )
        print(f"[intr] fov={args.fov_deg:g}deg -> fx=fy={fx:.2f} cx={cx:.1f} cy={cy:.1f}")
        if total != len(poses):
            raise SystemExit(f"[error] 图像 {total} 帧 vs 位姿 {len(poses)} 行不一致")

        use = total if args.max_frames <= 0 else min(total, args.max_frames)
        n_parts = 1
        if args.frames_per_shard and args.frames_per_shard > 0:
            n_parts = (use + args.frames_per_shard - 1) // args.frames_per_shard
        names = [seq] if n_parts == 1 else [f"{seq}_p{k + 1}" for k in range(n_parts)]

        targets = [args.out_dir / f"{n}.npz" for n in names]
        print(f"[plan] {use} frames -> {len(targets)} shard(s):")
        for t in targets:
            print(f"       {t}")

        if args.dry_run:
            est = use * h * w * 3 / 1e6
            print(f"[dry ] 未写盘；RGB 约 {est:.0f} MB 原始、压缩后视场景而定")
            return 0

        existing = [t for t in targets if t.exists()]
        if existing and not args.overwrite:
            raise SystemExit(
                "[error] 已存在: " + ", ".join(str(p) for p in existing) + "（加 --overwrite 覆盖）"
            )

        if args.overwrite:
            for stale in stale_parts(args.out_dir, seq, targets):
                stale.unlink()
                print(f"[clean] 删除过期分片 {stale.name}（本次未生成，避免重复帧）")

        if n_parts == 1:
            stats = build_shard(source, seq, targets[0], args.fov_deg, args.max_frames, args.start)
            print(f"[done] {targets[0]} frames={stats['frames']} {stats['size_mb']} MB "
                  f"valid_depth={stats['valid_depth_ratio']:.0%} path_len={stats['path_len_m']}m")
        else:
            per = int(args.frames_per_shard)
            for k, t in enumerate(targets):
                limit = min(per, use - k * per) if args.max_frames else per
                stats = build_shard(
                    source,
                    names[k],
                    t,
                    args.fov_deg,
                    max_frames=limit,
                    start=args.start + k * per,
                )
                print(f"[done] {t} frames={stats['frames']} {stats['size_mb']} MB "
                      f"valid_depth={stats['valid_depth_ratio']:.0%} path_len={stats['path_len_m']}m")
            print(
                "[note] 分段只切文件：位姿仍是原始世界系、不重新锚定，绝对米制与段内连续性不变；"
                "唯一代价是跨片边界的滑动窗（≤ seq_len 帧）取不到"
            )

    print(f"[next] python scripts/dataset/convert/build_manifest.py --npz-dir {args.out_dir} --val-ratio 0.2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
