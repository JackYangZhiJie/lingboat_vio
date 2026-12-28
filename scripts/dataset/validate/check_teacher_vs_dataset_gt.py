#!/usr/bin/env python3
"""Simple check: dataset ground-truth odometry vs teacher pseudo-GT (slices supported).

比较的是**原始数据集真值**和**教师输出**，不是训练 shard：

    TartanGround 原始真值 (pose_<cam>.txt / metadata.zip)
        vs
    <teacher>/outputs/<seq>/*.npz 里的 poses_c2w

标准里程计字段（与 trajectory.csv 一致）
------------------------------------------
原始 GT：`metadata.zip` / 序列目录里的 `pose_<cam>.txt`（每行 7 列
`tx ty tz qx qy qz qw`，AirSim NED 相机轴）→ `pose7_to_c2w` 转成项目统一
OpenCV 相机轴的 c2w 位姿；`t` 用 `P####_metadata.json` 的 `time_step`
（缺失时按 10 Hz）；`speed_mps` 由相邻帧位移 / 时间差得到。

教师伪 GT：`<teacher>/outputs/<seq>/*.npz` 里的 `poses_c2w`（4x4 / 3x4 矩阵，
`manifest.pose_convention=W2C` 时先取逆）；教师不直接写 CSV，本脚本把它同样
换算成标准字段 `frame,t,x,y,z,qx,qy,qz,qw,speed_mps`（教师原始尺度任意，
对齐后才是米制 / m/s）。

比较内容包括：
  * frame：教师帧 → 原始 GT 帧的映射（按图片哈希，支持切片/抽样/重叠）；
  * t：时间轴与时长；
  * x/y/z：全局 Sim(3) 对齐后的坐标误差（分量 RMSE / 偏差 / 关键帧对照）；
  * qx/qy/qz/qw：全局旋转对齐后的四元数分量对比（处理 q 与 -q 同号）；
  * speed_mps：对齐后教师速度 vs GT 真实速度（平均/最大/误差/相关系数）；
  * 朝向：对齐后的测地角误差与帧间相对旋转误差（RPE）。

为什么要做 Sim(3) 对齐
----------------------
教师 2.0 的 `poses_c2w` 在它自己的世界坐标系里，且尺度任意；数据集真值是
米制、自己的世界系（例如 TartanGround 为 NED 世界 + OpenCV 相机轴）。
所以不能逐元素硬比，而是：

  1. 用相机中心拟合一个全局 Sim(3)（旋转 + 平移 + 各向同性尺度）；
  2. 对齐后统计相机中心误差 ATE（RMSE / 最大 / 占 GT 路径长度百分比）；
  3. 用旋转块拟合一个全局旋转后统计朝向误差 / 四元数分量误差；
  4. 把教师位移按同一尺度换算成米制后统计 speed_mps 误差；
  5. 同时检查帧对应关系（同帧数、严格递增、切片编号连续）。

切片处理
--------
教师输出可能是整段 `outputs/<base>/`，也可能是逐片 `outputs/<base>_p1..pK/`。
每个教师输出按 manifest.json 里的 `image_paths`（没有则用 data/frames/<seq>）
找到它实际输入的帧文件，再用图片内容哈希映射到原始数据集帧序号，因此：

  * 切片可以直接对到原始 GT 的对应区间（重叠帧/重编号都不怕）；
  * `extract_dataset_frames.py --stride` 抽样过的帧也能对回正确的 GT 行。

用法（项目根目录执行，默认 teacher 在 ../lingbot/lingbot-map-v2）：
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_abandonedcable_p1000
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --sample 200
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --gt-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --out reports/teacher_vs_gt.json
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --csv reports/teacher_vs_gt_per_frame.csv
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --export-dir reports/standard_csv
    python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --brief   # 旧的一行式紧凑输出

--seq 填教师输出目录名（去掉路径），例如 outputs/tg_abandonedcable_p1000/ 就写
tg_abandonedcable_p1000；切片组写 base（如 tg_x，对应 outputs/tg_x_p1..pK/）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
for _p in (SCRIPTS, ROOT / "scripts" / "dataset" / "convert", ROOT / "scripts" / "dataset" / "teacher", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from convert_tartan_gt import pose7_to_c2w  # noqa: E402
from report_teacher_vs_gt import export_stem, generate_report_bundle  # noqa: E402
from stitch_trajectories import umeyama_sim3  # noqa: E402

SLICE_RE = re.compile(r"^(?P<base>.+)_p(?P<idx>\d{1,3})$")
TEACHER_POSE_KEYS = ("poses_c2w", "pose_c2w", "poses_c2w_metric", "c2w")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_MAX_ATE_RATIO = 0.05   # ATE RMSE / GT 路径长度
DEFAULT_MAX_ROT_DEG = 5.0      # 全局旋转对齐后的平均朝向误差
DEFAULT_FPS = 10.0             # metadata.time_step 缺失时的默认帧率（TartanGround）
STANDARD_TRAJECTORY_HEADER = [
    "frame", "t", "x", "y", "z", "qx", "qy", "qz", "qw", "speed_mps",
]


# --------------------------------------------------------------------- utils
def _sample_indices(n: int, sample: str) -> np.ndarray:
    spec = str(sample).strip().lower()
    if spec in {"", "0", "all", "full", "none"}:
        return np.arange(n, dtype=np.int64)
    v = float(spec)
    if v <= 0:
        return np.arange(n, dtype=np.int64)
    k = max(1, math.ceil(n * v)) if v < 1 else max(1, round(v))
    k = min(n, k)
    if n >= 3:
        k = max(3, k)
    return np.arange(n) if k >= n else np.unique(np.linspace(0, n - 1, k).round().astype(int))


def _natural_key(path: Path) -> list[tuple[int, object]]:
    return [
        (1, int(part)) if part.isdigit() else (0, part.lower())
        for part in re.split(r"(\d+)", path.name)
    ]


def _as_4x4(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses)
    if poses.ndim == 2:
        poses = poses[None]
    if poses.shape[-2:] == (3, 4):
        bottom = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (poses.shape[0], 1, 4))
        poses = np.concatenate([poses, bottom], axis=1)
    if poses.shape[-2:] != (4, 4):
        raise ValueError(f"unsupported pose shape {poses.shape}")
    return poses.astype(np.float64)


def _rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle between batches of rotation matrices (degrees)."""
    Rd = np.einsum("nji,njk->nik", Ra, Rb)
    tr = np.einsum("nii->n", Rd)
    skew = 0.5 * np.stack(
        [
            Rd[:, 2, 1] - Rd[:, 1, 2],
            Rd[:, 0, 2] - Rd[:, 2, 0],
            Rd[:, 1, 0] - Rd[:, 0, 1],
        ],
        axis=-1,
    )
    return np.degrees(np.arctan2(np.linalg.norm(skew, axis=-1), 0.5 * (tr - 1.0)))


def _path_length(poses: np.ndarray) -> float:
    if len(poses) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum())


def _best_global_rotation(src_rots: np.ndarray, dst_rots: np.ndarray) -> np.ndarray:
    """SO(3) mean R minimizing sum_i angle(R @ src_i, dst_i)."""
    accum = np.einsum("nij,nkj->ik", dst_rots, src_rots)
    u, _, vt = np.linalg.svd(accum)
    fix = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        fix[2, 2] = -1.0
    return u @ fix @ vt


def _rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion ``(qx, qy, qz, qw)`` (stable branch)."""
    R = np.asarray(R, dtype=np.float64)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])


def _rotations_to_quats(rots: np.ndarray) -> np.ndarray:
    rots = np.asarray(rots, dtype=np.float64)
    if len(rots) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return np.stack([_rot_to_quat_xyzw(R) for R in rots], axis=0)


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    """Unit quaternion ``(qx, qy, qz, qw)`` -> 3x3 rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm([x, y, z, w]))
    if n < 1e-12:
        raise ValueError("zero quaternion in trajectory CSV")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _speeds_from_positions(positions: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Per-frame speed (same convention as ``save_trajectory``): ``0, |dp|/dt, ...``."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    n = len(pos)
    out = np.zeros(n, dtype=np.float64)
    if n < 2 or len(t) != n:
        return out
    dt = np.diff(t)
    dist = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
    safe_dt = np.where(dt > 0, dt, 1.0)
    step = np.where(dt > 0, dist / safe_dt, 0.0)
    out[1:] = step
    return out


def _read_tg_time_step(seq_dir: Path) -> float | None:
    """Read ``time_step`` (s/frame) from ``*_metadata.json`` or ``metadata.zip``."""
    payload: Any = None
    for candidate in sorted(seq_dir.glob("*_metadata.json")):
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            break
        except (OSError, ValueError):
            payload = None
    if payload is None:
        meta_zip = seq_dir / "metadata.zip"
        if meta_zip.is_file():
            try:
                with zipfile.ZipFile(meta_zip) as zf:
                    for name in zf.namelist():
                        if name.endswith("_metadata.json"):
                            payload = json.loads(zf.read(name).decode("utf-8"))
                            break
            except (OSError, ValueError, zipfile.BadZipFile):
                payload = None
    if isinstance(payload, dict):
        try:
            step = float(payload.get("time_step", 0.0))
        except (TypeError, ValueError):
            step = 0.0
        if math.isfinite(step) and step > 0:
            return step
    return None


def _times_from_poses(poses: np.ndarray, fps: float = 0.0, time_step: float | None = None) -> tuple[np.ndarray, float]:
    """Return (times, fps) for a pose batch; fps/time_step optional overrides."""
    n = len(poses)
    if fps and fps > 0:
        used_fps = float(fps)
    elif time_step and time_step > 0:
        used_fps = 1.0 / float(time_step)
    else:
        used_fps = DEFAULT_FPS
    return np.arange(n, dtype=np.float64) / used_fps, used_fps


# ----------------------------------------------------------- teacher loading
def _has_teacher_npz(seq_dir: Path) -> bool:
    return seq_dir.is_dir() and any(seq_dir.glob("*.npz"))


def _load_teacher_run(run_dir: Path) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"teacher output dir not found: {run_dir}")
    manifest: dict[str, Any] = {}
    mf = run_dir / "manifest.json"
    if mf.is_file():
        try:
            loaded = json.loads(mf.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError):
            manifest = {}
    files = sorted(
        (p for p in run_dir.glob("*.npz") if not p.name.startswith(".")),
        key=_natural_key,
    )
    if not files:
        raise FileNotFoundError(f"no teacher npz under {run_dir}")
    parts: list[np.ndarray] = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            key = next((k for k in TEACHER_POSE_KEYS if k in data.files), None)
            if key is None:
                raise ValueError(f"{path.name}: no pose key in {list(data.files)}")
            parts.append(_as_4x4(np.asarray(data[key])))
    poses = np.concatenate(parts, axis=0)

    status = str(manifest.get("status", "") or "").strip().lower()
    if status and status != "complete":
        raise ValueError(f"teacher manifest status={status!r} (not complete)")
    input_count = manifest.get("input_count")
    if input_count is not None and int(input_count) != len(poses):
        raise ValueError(
            f"teacher manifest input_count={input_count} != pose frames={len(poses)}"
        )
    if str(manifest.get("pose_convention", "C2W")).strip().upper() == "W2C":
        poses = np.linalg.inv(poses)

    return {
        "dir": str(run_dir),
        "poses": poses,
        "manifest": manifest,
        "chunks": len(files),
        "pose_convention": manifest.get("pose_convention", "C2W (assumed)"),
        "keyframe_policy": manifest.get("keyframe_policy"),
        "keyframe_interval": manifest.get("keyframe_interval"),
        "input_count": input_count,
    }


def _resolve_frame_files(
    run_dir: Path,
    manifest: dict[str, Any],
    n_poses: int,
    project_root: Path,
) -> tuple[list[Path] | None, str | None]:
    """Find the exact frame files the teacher consumed for this run."""
    raw_paths = manifest.get("image_paths")
    if isinstance(raw_paths, list) and len(raw_paths) == n_poses:
        resolved: list[Path] = []
        run_frames = project_root / "data" / "frames" / run_dir.name
        ok = True
        for item in raw_paths:
            p = Path(str(item))
            if p.is_file():
                resolved.append(p)
                continue
            q = run_frames / p.name
            if q.is_file():
                resolved.append(q)
                continue
            ok = False
            break
        if ok:
            return resolved, "manifest.image_paths"

    frames_dir = project_root / "data" / "frames" / run_dir.name
    if frames_dir.is_dir():
        files = sorted(
            (
                p
                for p in frames_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=_natural_key,
        )
        if len(files) == n_poses:
            return files, str(frames_dir)
    return None, None


# ----------------------------------------------------------- raw GT loading
def _is_tg_sequence(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / "metadata.zip").is_file():
        return True
    return any(path.glob("pose_*.txt"))


def _read_tg_pose7(seq_dir: Path, camera: str) -> tuple[np.ndarray, str]:
    pose_path = seq_dir / f"pose_{camera}.txt"
    origin = str(pose_path)
    if pose_path.is_file():
        buf = pose_path.read_bytes()
    else:
        meta_zip = seq_dir / "metadata.zip"
        if not meta_zip.is_file():
            raise FileNotFoundError(
                f"{seq_dir} 下没有 {pose_path.name}，也没有 metadata.zip"
            )
        member = f"pose_{camera}.txt"
        with zipfile.ZipFile(meta_zip) as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"{meta_zip} 里没有 {member}（camera={camera!r}）")
            buf = zf.read(member)
        origin = f"{meta_zip}:{member}"
    rows = np.loadtxt(io.BytesIO(buf))
    rows = np.atleast_2d(rows)
    if rows.ndim != 2 or rows.shape[1] < 7:
        raise ValueError(f"{origin} 不是每行 7 列的位姿文件（实际 {rows.shape}）")
    return rows[:, :7], origin


class _TartanGroundGT:
    """Raw TartanGround sequence: pose_<cam>.txt + raw images (dir or zip)."""

    def __init__(self, seq_dir: Path, camera: str = "lcam_front", fps: float = 0.0) -> None:
        self.seq_dir = Path(seq_dir)
        self.camera = camera
        pose7, self.pose_origin = _read_tg_pose7(self.seq_dir, camera)
        self.poses = np.stack([pose7_to_c2w(row) for row in pose7], axis=0)
        time_step = _read_tg_time_step(self.seq_dir)
        self.times, self.fps = _times_from_poses(self.poses, fps=fps, time_step=time_step)
        self.time_step = 1.0 / self.fps
        if fps and fps > 0:
            self.time_source = "fps"
        elif time_step:
            self.time_source = "metadata"
        else:
            self.time_source = "default"
        self.speeds = _speeds_from_positions(self.poses[:, :3, 3], self.times)

        self._image_kind: str | None = None
        self._image_dir: Path | None = None
        self._image_zip: Path | None = None
        self._image_entries: list[tuple[object, int]] = []
        img_dir = self.seq_dir / f"image_{camera}"
        img_zip = self.seq_dir / f"image_{camera}.zip"
        if img_dir.is_dir():
            files = sorted(
                (
                    p
                    for p in img_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                ),
                key=lambda p: str(p),
            )
            self._image_kind = "dir"
            self._image_dir = img_dir
            self._image_entries = [(p, p.stat().st_size) for p in files]
        elif img_zip.is_file():
            self._image_kind = "zip"
            self._image_zip = img_zip
            with zipfile.ZipFile(img_zip) as zf:
                infos = sorted(
                    (
                        i
                        for i in zf.infolist()
                        if not i.is_dir()
                        and Path(i.filename).suffix.lower() in IMAGE_SUFFIXES
                    ),
                    key=lambda i: i.filename,
                )
                self._image_entries = [(i.filename, int(i.file_size)) for i in infos]

        if self._image_entries and len(self._image_entries) != len(self.poses):
            raise ValueError(
                f"{self.seq_dir}: 原始图片 {len(self._image_entries)} 张 vs "
                f"pose 行数 {len(self.poses)} 不一致（数据集不完整？）"
            )

        self.description = (
            f"tartanground:{self.seq_dir} ({len(self.poses)} frames, camera={camera}, "
            f"fps={self.fps:.4g}, pose={self.pose_origin}, images={self._image_kind or 'none'})"
        )

    def _raw_md5_lookup(self, needed_sizes: set[int]) -> dict[tuple[int, str], list[int]]:
        lookup: dict[tuple[int, str], list[int]] = {}
        if self._image_kind == "dir" and self._image_dir is not None:
            for idx, (path, size) in enumerate(self._image_entries):
                if size not in needed_sizes:
                    continue
                digest = hashlib.md5(Path(path).read_bytes()).hexdigest()  # type: ignore[arg-type]
                lookup.setdefault((size, digest), []).append(idx)
        elif self._image_kind == "zip" and self._image_zip is not None:
            with zipfile.ZipFile(self._image_zip) as zf:
                for idx, (member, size) in enumerate(self._image_entries):
                    if size not in needed_sizes:
                        continue
                    digest = hashlib.md5(zf.read(str(member))).hexdigest()
                    lookup.setdefault((size, digest), []).append(idx)
        return lookup

    def map_frames(self, frame_files: list[Path]) -> tuple[np.ndarray, dict[str, Any]]:
        """Map teacher input frame files to raw GT frame indices by content hash."""
        n = len(frame_files)
        if n == 0:
            raise ValueError("empty frame list")
        if not self._image_entries:
            if n == len(self.poses):
                return np.arange(n, dtype=np.int64), {
                    "method": "index_1to1_no_raw_images",
                    "frames": n,
                }
            raise ValueError(
                f"{self.seq_dir} 没有 image_{self.camera} 目录/zip 可供匹配，"
                f"且教师帧数 {n} != GT 帧数 {len(self.poses)}"
            )

        signatures: list[tuple[int, str]] = []
        needed_sizes: set[int] = set()
        for path in frame_files:
            p = Path(path)
            if not p.is_file():
                raise FileNotFoundError(f"teacher frame file not found: {p}")
            data = p.read_bytes()
            sig = (len(data), hashlib.md5(data).hexdigest())
            signatures.append(sig)
            needed_sizes.add(sig[0])

        lookup = self._raw_md5_lookup(needed_sizes)
        missing: list[str] = []
        indices: list[int] = []
        prev = -1
        for path, sig in zip(frame_files, signatures):
            candidates = lookup.get(sig, [])
            if not candidates:
                missing.append(Path(path).name)
                indices.append(-1)
                continue
            nxt = next((c for c in candidates if c > prev), candidates[0])
            indices.append(nxt)
            prev = nxt
        if missing:
            raise ValueError(
                "无法把教师帧按内容匹配回原始数据集图片（帧被重新编码/不是同一条序列？）: "
                + ", ".join(missing[:5])
                + (f" ... ({len(missing)} total)" if len(missing) > 5 else "")
            )
        idx = np.asarray(indices, dtype=np.int64)
        if len(idx) > 1 and np.any(np.diff(idx) <= 0):
            raise ValueError(
                "教师帧映射回原始 GT 的帧序号不是严格递增的（帧顺序/重复帧异常）"
            )
        return idx, {
            "method": "image_md5",
            "frames": int(n),
            "first_raw_index": int(idx[0]),
            "last_raw_index": int(idx[-1]),
        }


class _NpzGT:
    """Generic dataset GT trajectory npz (pose_c2w_metric / pose_c2w / poses_c2w)."""

    def __init__(self, path: Path, fps: float = 0.0) -> None:
        path = Path(path)
        timestamps: np.ndarray | None = None
        with np.load(path, allow_pickle=False) as data:
            key = next(
                (
                    k
                    for k in ("pose_c2w_metric", "pose_c2w", "poses_c2w", "c2w", "poses")
                    if k in data.files
                ),
                None,
            )
            if key is None:
                raise ValueError(f"{path}: 没有找到位姿数组，keys={data.files[:10]}")
            self.poses = _as_4x4(np.asarray(data[key]))
            if "timestamps" in data.files:
                ts = np.asarray(data["timestamps"], dtype=np.float64).reshape(-1)
                if len(ts) == len(self.poses):
                    timestamps = ts
            speed_key = next(
                (k for k in ("speed_mps", "speeds_mps", "speed") if k in data.files),
                None,
            )
            speeds = (
                np.asarray(data[speed_key], dtype=np.float64).reshape(-1)
                if speed_key is not None
                else None
            )
        self.path = path
        if timestamps is not None:
            self.times = timestamps - timestamps[0] if len(timestamps) else timestamps
            diffs = np.diff(self.times)
            diffs = diffs[diffs > 0]
            self.time_step = float(np.median(diffs)) if len(diffs) else 1.0 / (fps if fps > 0 else DEFAULT_FPS)
            self.fps = 1.0 / self.time_step
            self.time_source = "timestamps"
        else:
            self.times, self.fps = _times_from_poses(self.poses, fps=fps)
            self.time_step = 1.0 / self.fps
            self.time_source = "fps"
        if speeds is not None and len(speeds) == len(self.poses):
            self.speeds = speeds
        else:
            self.speeds = _speeds_from_positions(self.poses[:, :3, 3], self.times)
        self.description = (
            f"npz:{path} ({len(self.poses)} frames, fps={self.fps:.4g}, "
            f"timestamps={'yes' if timestamps is not None else 'derived'})"
        )

    def map_frames(self, frame_files: list[Path]) -> tuple[np.ndarray, dict[str, Any]]:
        if len(frame_files) == len(self.poses):
            return np.arange(len(frame_files), dtype=np.int64), {
                "method": "index_1to1_gt_npz",
                "frames": len(frame_files),
            }
        raise ValueError(
            f"--gt-npz 有 {len(self.poses)} 帧，但教师用了 {len(frame_files)} 帧；"
            "切片请改用 --gt-dir 指向原始 TartanGround 序列目录，让脚本按帧映射到 GT"
        )


class _CsvGT:
    """Standard trajectory CSV: ``frame,t,x,y,z,qx,qy,qz,qw,speed_mps``.

    Extra columns are ignored. ``t``/``speed_mps`` are optional and fall back to
    ``frame / fps`` and finite-difference speeds. Frames map 1:1 by row order
    (use ``--gt-dir`` with the raw TartanGround sequence for slice mapping).
    """

    def __init__(self, path: Path, fps: float = 0.0) -> None:
        path = Path(path)
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = [str(name).strip() for name in (reader.fieldnames or [])]
            required = ("x", "y", "z", "qx", "qy", "qz", "qw")
            missing = [name for name in required if name not in fields]
            if missing:
                raise ValueError(
                    f"{path}: 不是标准轨迹 CSV，缺少列 {missing}（需要 frame,t,x,y,z,qx,qy,qz,qw,speed_mps）"
                )
            rows = list(reader)
        if not rows:
            raise ValueError(f"{path}: 标准轨迹 CSV 没有数据行")
        n = len(rows)
        poses = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
        for i, row in enumerate(rows):
            x, y, z = (float(row[name]) for name in ("x", "y", "z"))
            quat = [float(row[name]) for name in ("qx", "qy", "qz", "qw")]
            poses[i, :3, :3] = _quat_xyzw_to_rot(np.asarray(quat, dtype=np.float64))
            poses[i, :3, 3] = (x, y, z)
        self.poses = poses
        self.path = path

        frames: np.ndarray | None = None
        if "frame" in fields:
            try:
                values = [float(str(row.get("frame", "")).strip()) for row in rows]
                if all(math.isfinite(v) for v in values):
                    frames = np.asarray(values, dtype=np.float64)
            except ValueError:
                frames = None

        if "t" in fields:
            try:
                ts = np.asarray([float(str(row.get("t", "")).strip()) for row in rows], dtype=np.float64)
                if len(ts) == n and np.all(np.isfinite(ts)):
                    self.times = ts - ts[0]
                else:
                    self.times = None
            except ValueError:
                self.times = None
        else:
            self.times = None
        has_csv_t = self.times is not None
        if self.times is None:
            if frames is not None and len(frames) == n and n > 1:
                # ``frame`` is a frame index; convert to seconds with fps.
                default_fps = fps if fps > 0 else DEFAULT_FPS
                self.times = (frames - frames[0]) / default_fps
                self.fps = default_fps
            else:
                self.times, self.fps = _times_from_poses(self.poses, fps=fps)
        else:
            diffs = np.diff(self.times)
            diffs = diffs[diffs > 0]
            if len(diffs):
                self.time_step = float(np.median(diffs))
                self.fps = 1.0 / self.time_step
            else:
                self.fps = fps if fps > 0 else DEFAULT_FPS
                self.time_step = 1.0 / self.fps
        self.time_source = "csv_t" if has_csv_t else "fps"

        if "speed_mps" in fields:
            try:
                speeds = np.asarray(
                    [float(str(row.get("speed_mps", "")).strip()) for row in rows],
                    dtype=np.float64,
                )
                self.speeds = speeds if len(speeds) == n and np.all(np.isfinite(speeds)) else None
            except ValueError:
                self.speeds = None
        else:
            self.speeds = None
        if self.speeds is None:
            self.speeds = _speeds_from_positions(self.poses[:, :3, 3], self.times)
        self.time_step = 1.0 / self.fps
        self.description = f"csv:{path} ({n} frames, fps={self.fps:.4g})"

    def map_frames(self, frame_files: list[Path]) -> tuple[np.ndarray, dict[str, Any]]:
        if len(frame_files) == len(self.poses):
            return np.arange(len(frame_files), dtype=np.int64), {
                "method": "index_1to1_gt_csv",
                "frames": len(frame_files),
            }
        raise ValueError(
            f"--gt-csv 有 {len(self.poses)} 帧，但教师用了 {len(frame_files)} 帧；"
            "切片/抽样请改用 --gt-dir 指向原始 TartanGround 序列目录，让脚本按帧映射到 GT"
        )


def _tg_aliases(rel: Path) -> set[str]:
    """Alias names for one TartanGround sequence dir, matching manage_shards naming."""
    parts = rel.parts
    if not parts:
        return set()
    last = parts[-1].lower()
    canonical = "tg_" + "_".join(parts).lower()
    aliases = {canonical, last, f"tartanground_{last}"}
    if len(parts) >= 2:
        aliases.add(f"tg_{parts[0].lower()}_{last}")
    if len(parts) >= 3:
        route = parts[1].lower().removeprefix("data_")
        aliases.add(f"tg_{parts[0].lower()}_{route}_{last}")
    return aliases


def _gt_lookup_keys(base: str) -> list[str]:
    key = base.strip().lower()
    keys = [key]
    if key.endswith("_teacher"):
        keys.append(key[: -len("_teacher")])
    return list(dict.fromkeys(keys))


def _iter_tg_sequences(root: Path) -> list[tuple[Path, Path]]:
    """Return [(relative path, sequence dir)] under ``root``."""
    if _is_tg_sequence(root):
        return [(Path(""), root)]
    found: list[tuple[Path, Path]] = []
    for sub in (root, root / "tartanground"):
        if not sub.is_dir():
            continue
        for seq in sorted(sub.glob("*/*/*")):
            if _is_tg_sequence(seq):
                found.append((seq.relative_to(sub), seq))
        if found:
            break
    return found


def _search_roots(args: argparse.Namespace, project_root: Path) -> list[Path]:
    if args.gt_root:
        p = Path(args.gt_root).expanduser()
        if not p.is_absolute():
            candidates = [project_root / p, Path.cwd() / p]
            p = next((c for c in candidates if c.exists()), candidates[0])
        return [p.resolve()]
    return [
        project_root / "datasets" / "train",
        project_root / "datasets" / "download",
        project_root / "data" / "raw",
    ]


def _resolve_gt_source(
    base: str,
    args: argparse.Namespace,
    project_root: Path,
) -> tuple[Any | None, str]:
    """Return (GT source object, description) or (None, skip reason)."""
    fps = float(getattr(args, "fps", 0.0) or 0.0)
    gt_csv = getattr(args, "gt_csv", None)
    if gt_csv:
        p = Path(gt_csv).expanduser()
        if not p.is_absolute():
            candidates = [project_root / p, Path.cwd() / p]
            p = next((c for c in candidates if c.exists()), candidates[0])
        gt = _CsvGT(p.resolve(), fps=fps)
        return gt, gt.description

    if args.gt_dir:
        p = Path(args.gt_dir).expanduser()
        if not p.is_absolute():
            candidates = [project_root / p, Path.cwd() / p]
            p = next((c for c in candidates if c.exists()), candidates[0])
        p = p.resolve()
        if p.is_file() and p.suffix.lower() == ".npz":
            gt = _NpzGT(p, fps=fps)
            return gt, gt.description
        if p.is_file() and p.suffix.lower() == ".csv":
            gt = _CsvGT(p, fps=fps)
            return gt, gt.description
        if not p.is_dir():
            raise FileNotFoundError(f"--gt-dir 不存在: {p}")
        if _is_tg_sequence(p):
            gt = _TartanGroundGT(p, camera=args.camera, fps=fps)
            return gt, gt.description
        raise ValueError(
            f"--gt-dir={p} 不是 TartanGround 序列目录（需要 pose_<cam>.txt 或 metadata.zip）"
        )

    if args.gt_npz:
        p = Path(args.gt_npz).expanduser()
        if not p.is_absolute():
            candidates = [project_root / p, Path.cwd() / p]
            p = next((c for c in candidates if c.exists()), candidates[0])
        gt = _NpzGT(p.resolve(), fps=fps)
        return gt, gt.description

    roots = _search_roots(args, project_root)
    by_rel: dict[str, tuple[Path, Path]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for rel, seq in _iter_tg_sequences(root):
            key = rel.as_posix().lower()
            by_rel.setdefault(key, (rel, seq))
    if not by_rel:
        return None, (
            "找不到原始 TartanGround 数据（datasets/train/tartanground 或 "
            "datasets/download/tartanground）；用 --gt-dir 指定原始序列目录"
        )
    alias_map: dict[str, list[tuple[Path, Path]]] = {}
    for rel, seq in by_rel.values():
        for alias in _tg_aliases(rel):
            alias_map.setdefault(alias, []).append((rel, seq))

    for key in _gt_lookup_keys(base):
        hits = alias_map.get(key, [])
        if len(hits) == 1:
            rel, seq = hits[0]
            gt = _TartanGroundGT(seq, camera=args.camera, fps=fps)
            return gt, gt.description
        if len(hits) > 1:
            names = ", ".join(rel.as_posix() for rel, _ in hits[:5])
            raise ValueError(
                f"--seq {base!r} 匹配到多个原始 TartanGround 序列: {names}；"
                "请用 --gt-dir 指定其中一个"
            )
    last = base.lower().split("_")[-1]
    suggestions = sorted(
        rel.as_posix()
        for rel, _ in by_rel.values()
        if rel.parts and rel.parts[-1].lower() == last
    )
    hint = f"；同 P#### 的候选: {suggestions[:5]}" if suggestions else ""
    return None, (
        f"没有找到与 {base!r} 对应的原始 TartanGround 序列"
        f"（可用 --seq 写数据集别名，或用 --gt-dir 指定原始序列目录）{hint}"
    )


# ---------------------------------------------------------------- comparison
def _compare_pair(
    teacher_poses: np.ndarray,
    gt_poses: np.ndarray,
    sample: str,
    *,
    max_ate_ratio: float,
    max_rot_deg: float,
    gt_times: np.ndarray | None = None,
    teacher_times: np.ndarray | None = None,
) -> dict[str, Any]:
    n = min(len(teacher_poses), len(gt_poses))
    out: dict[str, Any] = {
        "pass": False,
        "frames": int(len(teacher_poses)),
        "gt_frames": int(len(gt_poses)),
    }
    if len(teacher_poses) != len(gt_poses):
        out["reason"] = (
            f"frame count mismatch: teacher={len(teacher_poses)} gt={len(gt_poses)}"
        )
        return out
    if n == 0:
        out["reason"] = "empty pose sequence"
        return out

    if gt_times is None:
        gt_times = np.arange(len(gt_poses), dtype=np.float64)
    if teacher_times is None:
        teacher_times = gt_times
    gt_times_arr = np.asarray(gt_times, dtype=np.float64).reshape(-1)
    teacher_times_arr = np.asarray(teacher_times, dtype=np.float64).reshape(-1)
    if len(gt_times_arr) != len(gt_poses) or len(teacher_times_arr) != len(teacher_poses):
        raise ValueError(
            f"time arrays length mismatch: gt={len(gt_times_arr)}/{len(gt_poses)} "
            f"teacher={len(teacher_times_arr)}/{len(teacher_poses)}"
        )
    t_gt_all = gt_times_arr - gt_times_arr[0]
    t_teacher_all = teacher_times_arr - teacher_times_arr[0]

    idx = _sample_indices(n, sample)
    T = teacher_poses[idx]
    G = gt_poses[idx]
    t_gt = t_gt_all[idx]
    t_teacher = t_teacher_all[idx]
    T_pos = T[:, :3, 3]
    G_pos = G[:, :3, 3]
    gt_len = _path_length(G)
    teacher_len = _path_length(T)

    scale, rot_align, trans = umeyama_sim3(T_pos, G_pos)
    aligned_pos = scale * (T_pos @ rot_align.T) + trans
    resid = aligned_pos - G_pos
    err = np.linalg.norm(resid, axis=-1)
    ate_rmse = float(np.sqrt(np.mean(err * err)))
    ate_max = float(err.max())
    ate_mean = float(err.mean())
    ate_p95 = float(np.percentile(err, 95))
    ate_rel = ate_rmse / max(gt_len, 1e-9)
    ate_worst_frame = int(idx[int(np.argmax(err))])

    # Orientation: remove the arbitrary teacher world rotation with the SO(3)
    # mean of R_gt_i @ R_teacher_i^T, then compare per-frame rotations.
    # Also compare R_ori against Umeyama's position-fit rotation R_pos so
    # drift/frame-mismatch between position and rotation alignment is visible.
    R_ori = _best_global_rotation(T[:, :3, :3], G[:, :3, :3])
    aligned_rots = np.einsum("ij,njk->nik", R_ori, T[:, :3, :3])
    rot_err = _rotation_angle_deg(aligned_rots, G[:, :3, :3])
    rot_mean = float(rot_err.mean())
    rot_max = float(rot_err.max())
    rot_worst_frame = int(idx[int(np.argmax(rot_err))])

    rot_sim3_vs_ori_deg = float(_rotation_angle_deg(rot_align[None], R_ori[None])[0])
    aligned_rots_sim3 = np.einsum("ij,njk->nik", rot_align, T[:, :3, :3])
    rot_err_sim3 = _rotation_angle_deg(aligned_rots_sim3, G[:, :3, :3])
    rot_sim3_mean_deg = float(rot_err_sim3.mean())
    rot_sim3_max_deg = float(rot_err_sim3.max())

    # Frame-to-frame relative rotation error (world-frame invariant diagnostic).
    G_rel = np.einsum("nji,njk->nik", G[:-1, :3, :3], G[1:, :3, :3])
    T_rel = np.einsum("nji,njk->nik", T[:-1, :3, :3], T[1:, :3, :3])
    if len(G_rel):
        rpe_rot_arr = _rotation_angle_deg(G_rel, T_rel)
        rpe_rot_mean = float(rpe_rot_arr.mean())
        rpe_rot_max = float(rpe_rot_arr.max())
    else:
        rpe_rot_mean = 0.0
        rpe_rot_max = 0.0

    if len(aligned_pos) > 1:
        rpe_trans_arr = np.linalg.norm(
            np.diff(aligned_pos, axis=0) - np.diff(G_pos, axis=0), axis=-1
        )
        rpe_trans_rmse = float(np.sqrt(np.mean(rpe_trans_arr**2)))
        rpe_trans_max = float(rpe_trans_arr.max())
    else:
        rpe_trans_rmse = 0.0
        rpe_trans_max = 0.0

    # ---- standard trajectory fields: t / qx qy qz qw / speed_mps ----
    # Quaternions: global-rotation-aligned teacher rotations vs GT rotations.
    # q and -q represent the same rotation, so flip teacher signs per frame.
    gt_quats = _rotations_to_quats(G[:, :3, :3])
    teacher_raw_quats = _rotations_to_quats(T[:, :3, :3])
    teacher_aligned_quats_raw = _rotations_to_quats(aligned_rots)
    dots = np.einsum("ij,ij->i", teacher_aligned_quats_raw, gt_quats)
    teacher_aligned_quats = teacher_aligned_quats_raw * np.where(dots < 0, -1.0, 1.0)[:, None]
    quat_resid = teacher_aligned_quats - gt_quats
    quat_rmse_arr = np.sqrt(np.mean(quat_resid * quat_resid, axis=0))
    quat_mae_arr = np.mean(np.abs(quat_resid), axis=0)
    quat_max_arr = np.max(np.abs(quat_resid), axis=0)

    n_s = int(len(idx))
    gt_speed = _speeds_from_positions(G_pos, t_gt)
    teacher_speed_raw = _speeds_from_positions(T_pos, t_teacher)
    teacher_speed_aligned = _speeds_from_positions(aligned_pos, t_teacher)
    dspeed = teacher_speed_aligned - gt_speed

    duration_gt = float(t_gt[-1] - t_gt[0]) if len(t_gt) > 1 else 0.0
    duration_teacher = float(t_teacher[-1] - t_teacher[0]) if len(t_teacher) > 1 else 0.0
    time_max_diff = float(np.max(np.abs(t_gt - t_teacher))) if len(t_gt) else 0.0
    gt_dt_arr = np.diff(t_gt) if len(t_gt) > 1 else np.zeros(0, dtype=np.float64)
    teacher_dt_arr = np.diff(t_teacher) if len(t_teacher) > 1 else np.zeros(0, dtype=np.float64)
    gt_dt_valid = gt_dt_arr[gt_dt_arr > 0]
    teacher_dt_valid = teacher_dt_arr[teacher_dt_arr > 0]
    gt_mean_dt = float(gt_dt_valid.mean()) if len(gt_dt_valid) else 0.0
    teacher_mean_dt = float(teacher_dt_valid.mean()) if len(teacher_dt_valid) else 0.0

    speed_mask = np.zeros(n_s, dtype=bool)
    if n_s > 1:
        speed_mask[1:] = (gt_dt_arr > 0) & (teacher_dt_arr > 0)
    speed_worst_j: int | None = None
    speed_stats: dict[str, Any] = {
        "speed_rmse_mps": 0.0,
        "speed_mae_mps": 0.0,
        "speed_max_abs_mps": 0.0,
        "speed_bias_mps": 0.0,
        "speed_rmse_ratio": 0.0,
        "speed_corr": None,
        "gt_mean_speed_mps": 0.0,
        "gt_max_speed_mps": 0.0,
        "teacher_aligned_mean_speed_mps": 0.0,
        "teacher_aligned_max_speed_mps": 0.0,
        "teacher_raw_mean_speed": 0.0,
        "teacher_raw_max_speed": 0.0,
        "speed_frames": 0,
    }
    if speed_mask.any():
        g_v = gt_speed[speed_mask]
        ta_v = teacher_speed_aligned[speed_mask]
        tr_v = teacher_speed_raw[speed_mask]
        d_v = ta_v - g_v
        speed_rmse = float(np.sqrt(np.mean(d_v * d_v)))
        speed_mae = float(np.mean(np.abs(d_v)))
        speed_max_abs = float(np.max(np.abs(d_v)))
        speed_bias = float(np.mean(d_v))
        gt_mean_speed = float(g_v.mean())
        gt_max_speed = float(g_v.max())
        ta_mean_speed = float(ta_v.mean())
        ta_max_speed = float(ta_v.max())
        corr: float | None = None
        if float(g_v.std()) > 1e-12 and float(ta_v.std()) > 1e-12:
            corr = float(np.corrcoef(g_v, ta_v)[0, 1])
        local_positions = np.flatnonzero(speed_mask)
        speed_worst_j = int(local_positions[int(np.argmax(np.abs(d_v)))])
        speed_stats = {
            "speed_rmse_mps": speed_rmse,
            "speed_mae_mps": speed_mae,
            "speed_max_abs_mps": speed_max_abs,
            "speed_bias_mps": speed_bias,
            "speed_rmse_ratio": float(speed_rmse / max(gt_mean_speed, 1e-9)),
            "speed_corr": corr,
            "gt_mean_speed_mps": gt_mean_speed,
            "gt_max_speed_mps": gt_max_speed,
            "teacher_aligned_mean_speed_mps": ta_mean_speed,
            "teacher_aligned_max_speed_mps": ta_max_speed,
            "teacher_raw_mean_speed": float(tr_v.mean()),
            "teacher_raw_max_speed": float(tr_v.max()),
            "speed_frames": int(speed_mask.sum()),
        }

    # Per-axis coordinate diagnostics (all in GT world frame after Sim(3)).
    axis_rmse = np.sqrt(np.mean(resid * resid, axis=0))
    axis_mean_abs = np.mean(np.abs(resid), axis=0)
    axis_p95_abs = np.percentile(np.abs(resid), 95, axis=0)
    axis_max_abs = np.max(np.abs(resid), axis=0)
    axis_bias = np.mean(resid, axis=0)  # aligned teacher - GT, signed (0 by Umeyama construction)

    def _xyz(values: np.ndarray) -> dict[str, float]:
        return {"x": float(values[0]), "y": float(values[1]), "z": float(values[2])}

    def _quat_dict(values: np.ndarray) -> dict[str, float]:
        return {
            "qx": float(values[0]),
            "qy": float(values[1]),
            "qz": float(values[2]),
            "qw": float(values[3]),
        }

    def _point_payload(j: int) -> dict[str, Any]:
        return {
            "local_frame": int(idx[j]),
            "gt_frame": int(idx[j]),  # remapped to raw/GT index by caller
            "gt_t_s": float(t_gt[j]),
            "teacher_t_s": float(t_teacher[j]),
            "gt_xyz_m": [float(v) for v in G_pos[j]],
            "gt_quat_xyzw": [float(v) for v in gt_quats[j]],
            "gt_speed_mps": float(gt_speed[j]),
            "teacher_raw_xyz": [float(v) for v in T_pos[j]],
            "teacher_raw_quat_xyzw": [float(v) for v in teacher_raw_quats[j]],
            "teacher_raw_speed": float(teacher_speed_raw[j]),
            "teacher_aligned_xyz_m": [float(v) for v in aligned_pos[j]],
            "teacher_aligned_quat_xyzw": [float(v) for v in teacher_aligned_quats[j]],
            "teacher_aligned_speed_mps": float(teacher_speed_aligned[j]),
            "dx_m": float(resid[j, 0]),
            "dy_m": float(resid[j, 1]),
            "dz_m": float(resid[j, 2]),
            "dspeed_mps": float(dspeed[j]),
            "dqx": float(quat_resid[j, 0]),
            "dqy": float(quat_resid[j, 1]),
            "dqz": float(quat_resid[j, 2]),
            "dqw": float(quat_resid[j, 3]),
            "distance_error_m": float(err[j]),
            "rotation_error_deg": float(rot_err[j]),
            "rotation_error_sim3_deg": float(rot_err_sim3[j]),
        }

    key_tag_map: dict[int, list[str]] = {}
    for pos, tag in (
        (0, "起点"),
        (n_s // 4, "25%"),
        (n_s // 2, "中点"),
        ((3 * n_s) // 4, "75%"),
        (n_s - 1, "终点"),
        (int(np.argmax(err)), "位置最差"),
        (int(np.argmax(rot_err)), "朝向最差"),
        *([(speed_worst_j, "速度最差")] if speed_worst_j is not None else []),
    ):
        key_tag_map.setdefault(pos, []).append(tag)
    sample_points = []
    for j in sorted(key_tag_map):
        pt = _point_payload(j)
        pt["tags"] = " / ".join(key_tag_map[j])
        sample_points.append(pt)
    per_frame = [_point_payload(j) for j in range(n_s)]

    gt_steps_s = np.linalg.norm(np.diff(G_pos, axis=0), axis=-1) if n_s > 1 else np.zeros(0)
    stat_mask = np.zeros(n_s, dtype=bool)
    if n_s > 1:
        stat_mask[1:] = gt_steps_s < 0.01
    stat_count = int(stat_mask.sum())
    stat_teacher_mean_sp = float(teacher_speed_aligned[stat_mask].mean()) if stat_count > 0 else 0.0
    rot_over_count = int(np.sum(rot_err > max_rot_deg))

    out.update(
        {
            "n_sampled": n_s,
            "scale": float(scale),
            "global_rotation_deg": float(
                _rotation_angle_deg(rot_align[None], np.eye(3)[None])[0]
            ),
            "gt_length_m": float(gt_len),
            "teacher_length_m": float(teacher_len),
            "length_ratio_teacher_gt": float(teacher_len / max(gt_len, 1e-9)),
            "scaled_length_ratio": float(scale * teacher_len / max(gt_len, 1e-9)),
            "gt_displacement_m": float(np.linalg.norm(G_pos[-1] - G_pos[0]))
            if len(G_pos) > 1
            else 0.0,
            "teacher_aligned_displacement_m": float(
                np.linalg.norm(aligned_pos[-1] - aligned_pos[0])
            )
            if len(aligned_pos) > 1
            else 0.0,
            "gt_start_xyz_m": [float(v) for v in G_pos[0]],
            "gt_end_xyz_m": [float(v) for v in G_pos[-1]],
            "teacher_aligned_start_xyz_m": [float(v) for v in aligned_pos[0]],
            "teacher_aligned_end_xyz_m": [float(v) for v in aligned_pos[-1]],
            "axis_rmse_m": _xyz(axis_rmse),
            "axis_mean_abs_m": _xyz(axis_mean_abs),
            "axis_p95_abs_m": _xyz(axis_p95_abs),
            "axis_max_abs_m": _xyz(axis_max_abs),
            "axis_bias_m": _xyz(axis_bias),
            "gt_duration_s": float(duration_gt),
            "teacher_duration_s": float(duration_teacher),
            "time_max_diff_s": float(time_max_diff),
            "time_axis_mode": "shared_from_gt_mapping",
            "gt_mean_dt_s": float(gt_mean_dt),
            "teacher_mean_dt_s": float(teacher_mean_dt),
            "quat_rmse": _quat_dict(quat_rmse_arr),
            "quat_mean_abs": _quat_dict(quat_mae_arr),
            "quat_max_abs": _quat_dict(quat_max_arr),
            "ate_sim3_rmse_m": ate_rmse,
            "ate_sim3_max_m": ate_max,
            "ate_sim3_mean_m": ate_mean,
            "ate_sim3_p95_m": ate_p95,
            "ate_ratio": float(ate_rel),
            "ate_worst_frame": ate_worst_frame,
            "rot_mean_deg": rot_mean,
            "rot_max_deg": rot_max,
            "rot_worst_frame": rot_worst_frame,
            "rot_over_threshold_count": rot_over_count,
            "rot_over_threshold_pct": float(rot_over_count * 100.0 / max(n_s, 1)),
            "rot_sim3_vs_ori_deg": rot_sim3_vs_ori_deg,
            "rot_sim3_mean_deg": rot_sim3_mean_deg,
            "rot_sim3_max_deg": rot_sim3_max_deg,
            "stationary_frame_count": stat_count,
            "stationary_teacher_mean_speed_mps": stat_teacher_mean_sp,
            "rot_rpe_mean_deg": rpe_rot_mean,
            "rot_rpe_max_deg": rpe_rot_max,
            "rpe_trans_rmse_m": rpe_trans_rmse,
            "rpe_trans_max_m": rpe_trans_max,
            "sample_points": sample_points,
            "_per_frame": per_frame,
            "thresholds": {
                "max_ate_ratio": float(max_ate_ratio),
                "max_rot_deg": float(max_rot_deg),
            },
            **speed_stats,
        }
    )
    if speed_worst_j is not None:
        out["speed_worst_frame"] = int(idx[speed_worst_j])
    scale_ok = bool(np.isfinite(scale) and scale > 0)
    motion_ok = bool(gt_len >= 1e-9)
    pos_ok = bool(scale_ok and motion_ok and ate_rel <= max_ate_ratio)
    rot_ok = bool(motion_ok and rot_mean <= max_rot_deg)
    out["position_ok"] = pos_ok
    out["rotation_ok"] = rot_ok
    reasons: list[str] = []
    if not scale_ok:
        reasons.append("拟合尺度无效")
    if not motion_ok:
        reasons.append("GT 轨迹没有位移，无法做 Sim(3) 对齐")
    if motion_ok and ate_rel > max_ate_ratio:
        reasons.append(
            f"位置误差超限：ATE RMSE / GT 路径 = {ate_rel * 100:.2f}% > "
            f"{max_ate_ratio * 100:.2f}%（RMSE={ate_rmse:.3f}m，最大={ate_max:.3f}m）"
        )
    if motion_ok and rot_mean > max_rot_deg:
        reasons.append(
            f"朝向误差超限：平均 {rot_mean:.2f}° > {max_rot_deg:.2f}°"
            f"（最大 {rot_max:.2f}°）"
        )
    out["pass"] = bool(pos_ok and rot_ok)
    if reasons:
        out["reason"] = "；".join(reasons)
    return out


# ------------------------------------------------------------------- discovery
def _teacher_part_dirs(teacher_outputs: Path, base: str) -> list[tuple[int, Path]]:
    exact = re.compile(rf"^{re.escape(base)}_p(\d{{1,3}})$")
    hits: list[tuple[int, Path]] = []
    if teacher_outputs.is_dir():
        for p in teacher_outputs.iterdir():
            if not p.is_dir() or not _has_teacher_npz(p):
                continue
            m = exact.match(p.name)
            if m:
                hits.append((int(m.group(1)), p))
    return sorted(hits, key=lambda x: x[0])


def _discover_bases(teacher_outputs: Path) -> list[str]:
    bases: set[str] = set()
    if not teacher_outputs.is_dir():
        return []
    for p in teacher_outputs.iterdir():
        if not p.is_dir() or p.name.startswith((".", "_")):
            continue
        if not _has_teacher_npz(p):
            continue
        m = SLICE_RE.match(p.name)
        bases.add(m.group("base") if m else p.name)
    return sorted(bases)


def _fmt_line(seq_id: str, res: dict[str, Any], extra: str = "") -> str:
    """Compact one-line result (used by --brief)."""
    status = res.get("status", "FAIL")
    if status == "SKIP":
        return f"[SKIP] {seq_id:30s} {res.get('reason', '')}"
    if res.get("error") or res.get("frames") is None:
        return f"[{status}] {seq_id:30s} {extra}{res.get('reason', '')}"
    if res.get("gt_first_index") is not None:
        span = f"gt[{res['gt_first_index']}..{res['gt_last_index']}]"
    else:
        span = f"gt={res.get('gt_frames')}"
    if not res.get("pass"):
        return (
            f"[FAIL] {seq_id:30s} {extra}{res.get('frames')}f  {span}  "
            f"scale={res.get('scale', 1):.4g}  "
            f"ate={res.get('ate_sim3_rmse_m', 0):.3f}m ({res.get('ate_ratio', 0) * 100:.2f}%)  "
            f"rot={res.get('rot_mean_deg', 0):.2f}deg | {res.get('reason', '')}"
        )
    return (
        f"[PASS] {seq_id:30s} {extra}{res.get('frames')}f  {span}  "
        f"scale={res.get('scale', 1):.4g}  "
        f"ate={res.get('ate_sim3_rmse_m', 0):.3f}m ({res.get('ate_ratio', 0) * 100:.2f}%)  "
        f"rot={res.get('rot_mean_deg', 0):.2f}deg"
    )


def _mapping_label(mapping: dict[str, Any] | None) -> str:
    method = str((mapping or {}).get("method") or "")
    return {
        "image_md5": "按图片内容哈希匹配",
        "index_1to1_fallback": "无帧文件，按同帧数 1:1 假定",
        "index_1to1_gt_npz": "按索引 1:1 对应（GT npz）",
        "index_1to1_gt_csv": "按索引 1:1 对应（GT CSV）",
        "index_1to1_no_raw_images": "原始图片不可用，按索引 1:1 对应",
    }.get(method, method or "未知方式")


def _short_source(text: str | None) -> str:
    raw = str(text or "")
    raw = raw.split(" (", 1)[0]
    for prefix in ("tartanground:", "npz:", "csv:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
    return raw


def _ok_text(value: Any) -> str:
    return "通过" if bool(value) else "未通过"


def _triple(values: Any) -> tuple[float, float, float]:
    try:
        vals = [float(v) for v in values]
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0
    return (vals + [0.0, 0.0, 0.0])[:3]  # type: ignore[return-value]


def _quad(values: Any) -> tuple[float, float, float, float]:
    try:
        vals = [float(v) for v in values]
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0, 1.0
    return (vals + [0.0, 0.0, 0.0, 1.0])[:4]  # type: ignore[return-value]


def _trajectory_field_lines(res: dict[str, Any], indent: str = "  ") -> list[str]:
    """Standard odometry schema summary: t / qx qy qz qw / speed_mps."""
    duration = res.get("gt_duration_s")
    quat_rmse = res.get("quat_rmse")
    speed_rmse = res.get("speed_rmse_mps")
    if duration is None and not isinstance(quat_rmse, dict) and speed_rmse is None:
        return []
    lines = [f"{indent}标准轨迹字段对比（frame,t,x,y,z,qx,qy,qz,qw,speed_mps）:"]
    if duration is not None:
        gt_dt = res.get("gt_mean_dt_s", 0.0) or 0.0
        tr_dt = res.get("teacher_mean_dt_s", 0.0) or 0.0
        t_diff = res.get("time_max_diff_s", 0.0) or 0.0
        fps_txt = f"，{1.0 / gt_dt:.4g} Hz" if gt_dt > 0 else ""
        src_txt = {
            "metadata": "metadata.time_step",
            "fps": "--fps",
            "default": "默认 10 Hz",
            "timestamps": "GT npz timestamps",
            "csv_t": "GT CSV 的 t 列",
        }.get(str(res.get("gt_time_step_source", "")), "")
        src_suffix = f"，来自 {src_txt}" if src_txt else ""
        time_mode_txt = (
            "（教师无独立时间戳，按图片哈希复用 GT 时间轴）"
            if res.get("time_axis_mode") == "shared_from_gt_mapping"
            else f"；逐帧时间差最大 {t_diff:.3f} s"
        )
        lines.append(
            f"{indent}  t        : GT 时长 {float(duration):.2f} s"
            f"（dt≈{gt_dt:.3f} s{fps_txt}{src_suffix}）；教师时长 "
            f"{float(res.get('teacher_duration_s', 0.0)):.2f} s{time_mode_txt}"
        )
    if isinstance(quat_rmse, dict):
        lines.append(
            f"{indent}  四元数   : 全局旋转对齐后分量 RMSE "
            f"qx={quat_rmse.get('qx', 0):.3f}，qy={quat_rmse.get('qy', 0):.3f}，"
            f"qz={quat_rmse.get('qz', 0):.3f}，qw={quat_rmse.get('qw', 0):.3f}"
            "（q/-q 已同号；姿态夹角误差见上）"
        )
        quat_max = res.get("quat_max_abs")
        if isinstance(quat_max, dict):
            lines.append(
                f"{indent}              最大分量差 "
                f"qx={quat_max.get('qx', 0):.3f}，qy={quat_max.get('qy', 0):.3f}，"
                f"qz={quat_max.get('qz', 0):.3f}，qw={quat_max.get('qw', 0):.3f}"
            )
    if speed_rmse is not None:
        gt_mean = float(res.get("gt_mean_speed_mps", 0.0) or 0.0)
        gt_max = float(res.get("gt_max_speed_mps", 0.0) or 0.0)
        ta_mean = float(res.get("teacher_aligned_mean_speed_mps", 0.0) or 0.0)
        ta_max = float(res.get("teacher_aligned_max_speed_mps", 0.0) or 0.0)
        rel = float(res.get("speed_rmse_ratio", 0.0) or 0.0)
        corr = res.get("speed_corr")
        lines.append(
            f"{indent}  速度      : GT 平均 {gt_mean:.3f} m/s（最大 {gt_max:.3f}）；"
            f"教师对齐后平均 {ta_mean:.3f} m/s（最大 {ta_max:.3f}）"
        )
        corr_txt = f"，相关系数 {corr:.3f}" if corr is not None else ""
        lines.append(
            f"{indent}              速度误差 RMSE {float(speed_rmse):.3f} m/s"
            f"（占 GT 平均速度 {rel * 100:.1f}%），平均绝对差 "
            f"{float(res.get('speed_mae_mps', 0.0)):.3f}，最大 "
            f"{float(res.get('speed_max_abs_mps', 0.0)):.3f}，平均偏差 "
            f"{float(res.get('speed_bias_mps', 0.0)):+.3f}{corr_txt}（诊断项，不参与 PASS/FAIL）"
        )
        lines.append(
            f"{indent}              教师原始速度平均 "
            f"{float(res.get('teacher_raw_mean_speed', 0.0)):.4g}（任意单位/s）；"
            "对齐速度 = 原始速度 × 尺度换算系数"
        )
    return lines


def _coordinate_lines(res: dict[str, Any], indent: str = "  ") -> list[str]:
    """Per-axis XYZ error summary + key-frame GT/teacher coordinate table."""
    axis_rmse = res.get("axis_rmse_m")
    if not isinstance(axis_rmse, dict):
        return []
    axis_mean = res.get("axis_mean_abs_m") or {}
    axis_p95 = res.get("axis_p95_abs_m") or {}
    axis_max = res.get("axis_max_abs_m") or {}
    lines = [
        f"{indent}  坐标分量误差（GT 坐标系；单位 m；Umeyama 对齐后各轴均值偏差恒为 0）:",
        f"{indent}    RMSE      : x={axis_rmse.get('x', 0):.3f}，"
        f"y={axis_rmse.get('y', 0):.3f}，z={axis_rmse.get('z', 0):.3f}",
        f"{indent}    平均绝对差: x={axis_mean.get('x', 0):.3f}，"
        f"y={axis_mean.get('y', 0):.3f}，z={axis_mean.get('z', 0):.3f}",
        *(
            [
                f"{indent}    P95 绝对差: x={axis_p95.get('x', 0):.3f}，"
                f"y={axis_p95.get('y', 0):.3f}，z={axis_p95.get('z', 0):.3f}"
            ]
            if isinstance(axis_p95, dict) and axis_p95
            else []
        ),
        f"{indent}    最大绝对差: x={axis_max.get('x', 0):.3f}，"
        f"y={axis_max.get('y', 0):.3f}，z={axis_max.get('z', 0):.3f}",
    ]
    gt_start = res.get("gt_start_xyz_m")
    gt_end = res.get("gt_end_xyz_m")
    ta_start = res.get("teacher_aligned_start_xyz_m")
    ta_end = res.get("teacher_aligned_end_xyz_m")
    if gt_start and ta_start and gt_end and ta_end:
        gs = _triple(gt_start)
        ts = _triple(ta_start)
        ge = _triple(gt_end)
        te = _triple(ta_end)
        lines.append(
            f"{indent}    起点坐标  : GT ({gs[0]:.3f}, {gs[1]:.3f}, {gs[2]:.3f}) <-> "
            f"教师对齐 ({ts[0]:.3f}, {ts[1]:.3f}, {ts[2]:.3f})"
        )
        lines.append(
            f"{indent}    终点坐标  : GT ({ge[0]:.3f}, {ge[1]:.3f}, {ge[2]:.3f}) <-> "
            f"教师对齐 ({te[0]:.3f}, {te[1]:.3f}, {te[2]:.3f})"
        )
    points = res.get("sample_points") or []
    if points:
        lines.append(
            f"{indent}  关键帧坐标对照（单位 m；速度 m/s；教师为 Sim(3) 对齐后坐标；格式：帧( GT帧)）:"
        )
        lines.append(
            f"{indent}    帧(GT帧)      GT x / y / z         教师对齐 x / y / z"
            f"      Δx / Δy / Δz           距离误差   朝向误差   GT速度   教师速度"
        )
        for p in points:
            gt = _triple(p.get("gt_xyz_m"))
            ta = _triple(p.get("teacher_aligned_xyz_m"))
            d = _triple([p.get("dx_m", 0.0), p.get("dy_m", 0.0), p.get("dz_m", 0.0)])
            lines.append(
                f"{indent}    {int(p.get('local_frame', -1)):>4d}({int(p.get('gt_frame', -1)):>4d})  "
                f"{gt[0]:8.3f} {gt[1]:8.3f} {gt[2]:8.3f}  |  "
                f"{ta[0]:8.3f} {ta[1]:8.3f} {ta[2]:8.3f}  |  "
                f"{d[0]:+7.3f} {d[1]:+7.3f} {d[2]:+7.3f}  |  "
                f"{p.get('distance_error_m', 0.0):7.3f} m   "
                f"{p.get('rotation_error_deg', 0.0):5.2f}°   "
                f"{p.get('gt_speed_mps', 0.0):7.3f} {p.get('teacher_aligned_speed_mps', 0.0):8.3f}"
            )
    return lines


def _result_block_lines(
    seq_id: str,
    res: dict[str, Any],
    *,
    show_sources: bool = True,
    is_slice: bool = False,
) -> list[str]:
    """Human-readable block for one teacher run (Chinese labels + explicit verdicts)."""
    status = str(res.get("status", "FAIL"))
    lines = [f"=== {seq_id} ===", f"  结果      : {status}"]
    if status == "SKIP":
        lines.append(f"  原因      : {res.get('reason', '')}")
        return lines
    if res.get("error") or res.get("frames") is None:
        lines.append(f"  原因      : {res.get('reason', '')}")
        return lines

    if show_sources:
        gt_path = _short_source(res.get("gt_source"))
        if gt_path:
            lines.append(
                f"  GT 来源   : {gt_path}（原始 GT 共 {res.get('gt_total_frames')} 帧）"
            )
        teacher = res.get("teacher") or {}
        if teacher:
            lines.append(
                f"  教师输出  : {teacher.get('dir', '')}"
                f"（{teacher.get('chunks', '?')} 个 npz，"
                f"pose_convention={teacher.get('pose_convention', '?')}）"
            )
        lines.append("  对比对象  : 原始数据集 GT（里程计真值） vs 教师伪 GT（poses_c2w）")

    frames = res.get("frames")
    first = res.get("gt_first_index")
    last = res.get("gt_last_index")
    covered = res.get("gt_covered_frames")
    total = res.get("gt_total_frames")
    if first is not None and last is not None:
        span = f"GT 帧 {first}..{last}"
        if is_slice:
            extra = f"（{frames} 帧；占 GT 全序列 {covered}/{total}）" if total else f"（{frames} 帧）"
        elif covered is not None and total and covered == total:
            extra = f"（覆盖 {covered}/{total} = 100.0%）"
        elif covered is not None and total:
            extra = f"（覆盖 {covered}/{total} = {covered * 100.0 / max(total, 1):.1f}%）"
        else:
            extra = f"（{frames} 帧）"
        lines.append(
            f"  帧对应    : 教师 {frames} 帧 <-> {span}{extra}；映射方式: {_mapping_label(res.get('mapping'))}"
        )
    else:
        lines.append(f"  帧对应    : 教师 {frames} 帧 <-> GT {res.get('gt_frames')} 帧")

    gt_len = res.get("gt_length_m", 0.0) or 0.0
    teacher_len = res.get("teacher_length_m", 0.0) or 0.0
    scale = res.get("scale", 1.0) or 1.0
    aligned_len = scale * teacher_len
    scaled_ratio = res.get("scaled_length_ratio")
    ratio_txt = (
        f"（对齐后/GT = {scaled_ratio * 100:.1f}%）" if scaled_ratio is not None else ""
    )
    lines.append(
        f"  轨迹长度  : GT {gt_len:.2f} m；教师 {teacher_len:.3g}（教师自己的任意单位）"
    )
    lines.append(
        f"  尺度换算  : ×{scale:.4g}（把教师单位换算到 GT 米制的拟合比例，不是误差）"
        f"；对齐后教师 {aligned_len:.2f} m{ratio_txt}"
    )

    thresholds = res.get("thresholds") or {}
    max_ate_ratio = float(thresholds.get("max_ate_ratio", DEFAULT_MAX_ATE_RATIO))
    max_rot_deg = float(thresholds.get("max_rot_deg", DEFAULT_MAX_ROT_DEG))
    pos_ok = res.get("position_ok", res.get("pass"))
    rot_ok = res.get("rotation_ok", res.get("pass"))
    ate_rmse = res.get("ate_sim3_rmse_m")
    ate_ratio = res.get("ate_ratio")
    if ate_rmse is not None and ate_ratio is not None:
        lines.append(
            f"  位置误差  : Sim(3) 对齐后 RMSE {ate_rmse:.3f} m = GT 路径的 "
            f"{ate_ratio * 100:.2f}%（门槛 ≤{max_ate_ratio * 100:.2f}% → {_ok_text(pos_ok)}）"
        )
        details = []
        if res.get("ate_sim3_mean_m") is not None:
            details.append(f"平均 {res['ate_sim3_mean_m']:.3f} m")
        if res.get("ate_sim3_p95_m") is not None:
            details.append(f"95%分位 {res['ate_sim3_p95_m']:.3f} m")
        if res.get("ate_sim3_max_m") is not None:
            worst = res.get("ate_worst_gt_index")
            max_txt = f"最大 {res['ate_sim3_max_m']:.3f} m"
            if worst is not None:
                max_txt += f"（最差在 GT 帧 {worst}）"
            details.append(max_txt)
        if details:
            lines.append("              " + "，".join(details))
        if res.get("rpe_trans_rmse_m") is not None:
            lines.append(
                "              帧间平移误差（RPE）: RMSE "
                f"{res['rpe_trans_rmse_m']:.3f} m / 最大 "
                f"{res.get('rpe_trans_max_m', 0.0):.3f} m"
            )

    rot_mean = res.get("rot_mean_deg")
    if rot_mean is not None:
        lines.append(
            f"  朝向误差  : 全局旋转对齐后平均 {rot_mean:.2f}°"
            f"（门槛 ≤{max_rot_deg:.2f}° → {_ok_text(rot_ok)}），最大 "
            f"{res.get('rot_max_deg', 0.0):.2f}°"
            + (
                f"（最差在 GT 帧 {res['rot_worst_gt_index']}）"
                if res.get("rot_worst_gt_index") is not None
                else ""
            )
        )
        if res.get("rot_rpe_mean_deg") is not None:
            lines.append(
                "              帧间相对旋转误差（RPE）: 平均 "
                f"{res['rot_rpe_mean_deg']:.2f}° / 最大 "
                f"{res.get('rot_rpe_max_deg', 0.0):.2f}°"
            )
        if res.get("rot_sim3_vs_ori_deg") is not None and float(res["rot_sim3_vs_ori_deg"]) > 0.2:
            lines.append(
                "              一致性诊断（R_pos vs R_ori）: 两者夹角 "
                f"{float(res['rot_sim3_vs_ori_deg']):.2f}°；若统一用 Sim(3) 的 R_pos，"
                f"平均朝向误差为 {float(res.get('rot_sim3_mean_deg', 0.0)):.2f}°"
                f"（最大 {float(res.get('rot_sim3_max_deg', 0.0)):.2f}°）"
            )
        if res.get("rot_over_threshold_count"):
            lines.append(
                f"              超门槛帧数: {int(res['rot_over_threshold_count'])}/{res.get('n_sampled', frames)} "
                f"帧（{float(res.get('rot_over_threshold_pct', 0.0)):.1f}%）"
            )

    lines.extend(_trajectory_field_lines(res))
    lines.extend(_coordinate_lines(res))

    if res.get("warning"):
        lines.append(f"  注意      : {res['warning']}")
    if res.get("pass"):
        lines.append("  结论      : PASS — 位置与朝向均通过")
    else:
        detail = res.get("reason") or "未通过"
        lines.append(
            f"  结论      : FAIL — {detail}"
            f"（位置项：{_ok_text(pos_ok)}；朝向项：{_ok_text(rot_ok)}）"
        )
    return lines


def _slice_group_lines(base: str, rep: dict[str, Any]) -> list[str]:
    parts = rep.get("parts") or []
    n_ok = sum(1 for p in parts if p.get("status") == "PASS")
    total = rep.get("gt_total_frames")
    covered = rep.get("covered_raw_frames")
    coverage = rep.get("coverage")
    lines = [f"=== 切片组 {base}（{len(parts)} 片）==="]
    lines.append("  对比对象  : 原始数据集 GT（里程计真值） vs 教师伪 GT（poses_c2w）")
    gt_path = _short_source(rep.get("gt_source_description"))
    if gt_path:
        lines.append(f"  GT 来源   : {gt_path}（原始 GT 共 {total} 帧）")
    first_teacher_dir = str((parts[0].get("teacher") or {}).get("dir", "")) if parts else ""
    if first_teacher_dir:
        teacher_root = Path(first_teacher_dir).parent
        lines.append(
            f"  教师输出  : {teacher_root / (base + '_p1..pK')}"
            "（逐片独立教师输出；每片各自做 Sim(3) 对齐）"
        )
    if coverage is not None and total:
        overlap_txt = ""
        overlaps = rep.get("slice_overlaps") or []
        if overlaps:
            bits = []
            for ov in overlaps:
                p_name = str(ov.get("prev", "")).split("_")[-1]
                n_name = str(ov.get("next", "")).split("_")[-1]
                bits.append(f"{p_name}<->{n_name} {ov.get('overlap_frames', 0)} 帧")
            overlap_txt = "；段间重叠: " + "，".join(bits)
        lines.append(
            f"  帧覆盖    : {covered}/{total} 帧 = {coverage * 100:.1f}%{overlap_txt}"
        )
    if rep.get("warning"):
        lines.append(f"  注意      : {rep['warning']}")
    if rep.get("reason"):
        lines.append(f"  组原因    : {rep['reason']}")
    lines.append(
        f"  组结论    : {rep.get('status', 'FAIL')}（{n_ok}/{len(parts)} 片通过）"
    )
    for row in parts:
        lines.append("")
        lines.extend(_result_block_lines(row["seq_id"], row, show_sources=False, is_slice=True))
    return lines


CSV_HEADER = [
    "group_id",
    "seq_id",
    "status",
    "teacher_frame",
    "gt_frame",
    "gt_t_s",
    "gt_x_m",
    "gt_y_m",
    "gt_z_m",
    "gt_qx",
    "gt_qy",
    "gt_qz",
    "gt_qw",
    "gt_speed_mps",
    "teacher_t_s",
    "teacher_raw_x",
    "teacher_raw_y",
    "teacher_raw_z",
    "teacher_raw_qx",
    "teacher_raw_qy",
    "teacher_raw_qz",
    "teacher_raw_qw",
    "teacher_raw_speed",
    "teacher_aligned_x_m",
    "teacher_aligned_y_m",
    "teacher_aligned_z_m",
    "teacher_aligned_qx",
    "teacher_aligned_qy",
    "teacher_aligned_qz",
    "teacher_aligned_qw",
    "teacher_aligned_speed_mps",
    "dx_m",
    "dy_m",
    "dz_m",
    "dspeed_mps",
    "dqx",
    "dqy",
    "dqz",
    "dqw",
    "distance_error_m",
    "rotation_error_deg",
]


def _iter_report_runs(reports: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Flatten reports into (group_id, run) for CSV exports."""
    runs: list[tuple[str, dict[str, Any]]] = []
    for rep in reports:
        group_id = str(rep.get("seq_id") or "")
        if rep.get("mode") == "slices" and rep.get("parts"):
            for part in rep["parts"]:
                runs.append((group_id, part))
        else:
            runs.append((group_id, rep))
    return runs


def _write_csv(path: Path, reports: list[dict[str, Any]]) -> int:
    """Write every sampled/checked frame's GT vs teacher odometry fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for group_id, run in _iter_report_runs(reports):
            for entry in run.get("_per_frame") or []:
                gt = _triple(entry.get("gt_xyz_m"))
                gtq = _quad(entry.get("gt_quat_xyzw"))
                raw = _triple(entry.get("teacher_raw_xyz"))
                rawq = _quad(entry.get("teacher_raw_quat_xyzw"))
                aligned = _triple(entry.get("teacher_aligned_xyz_m"))
                alignedq = _quad(entry.get("teacher_aligned_quat_xyzw"))
                writer.writerow(
                    [
                        group_id,
                        run.get("seq_id"),
                        run.get("status"),
                        entry.get("local_frame"),
                        entry.get("gt_frame"),
                        entry.get("gt_t_s"),
                        *gt,
                        *gtq,
                        entry.get("gt_speed_mps"),
                        entry.get("teacher_t_s"),
                        *raw,
                        *rawq,
                        entry.get("teacher_raw_speed"),
                        *aligned,
                        *alignedq,
                        entry.get("teacher_aligned_speed_mps"),
                        entry.get("dx_m"),
                        entry.get("dy_m"),
                        entry.get("dz_m"),
                        entry.get("dspeed_mps"),
                        entry.get("dqx"),
                        entry.get("dqy"),
                        entry.get("dqz"),
                        entry.get("dqw"),
                        entry.get("distance_error_m"),
                        entry.get("rotation_error_deg"),
                    ]
                )
                n_rows += 1
    return n_rows


def _std_trajectory_row(
    frame: Any,
    t: Any,
    xyz: Any,
    quat: Any,
    speed: Any,
) -> list[Any]:
    x, y, z = _triple(xyz)
    qx, qy, qz, qw = _quad(quat)
    try:
        frame_int = int(frame)
    except (TypeError, ValueError):
        frame_int = -1
    try:
        t_val = float(t)
    except (TypeError, ValueError):
        t_val = 0.0
    try:
        speed_val = float(speed)
    except (TypeError, ValueError):
        speed_val = 0.0
    return [
        frame_int,
        f"{t_val:.6f}",
        f"{x:.6f}",
        f"{y:.6f}",
        f"{z:.6f}",
        f"{qx:.8f}",
        f"{qy:.8f}",
        f"{qz:.8f}",
        f"{qw:.8f}",
        f"{speed_val:.6f}",
    ]


def _write_standard_csv(path: Path, rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(STANDARD_TRAJECTORY_HEADER)
        writer.writerows(rows)


def _write_standard_exports(
    export_dir: Path,
    reports: list[dict[str, Any]],
) -> tuple[int, int]:
    """Write standard ``frame,t,x,y,z,qx,qy,qz,qw,speed_mps`` CSVs.

    Per run/part, three files are written:
      * ``<seq>_gt.csv``             raw dataset GT subset (GT world, metres)
      * ``<seq>_teacher_raw.csv``    teacher pseudo-GT in its own units/frame
      * ``<seq>_teacher_aligned.csv`` teacher aligned to GT frame, metres/m/s
    The aligned and GT files share the same ``frame`` (raw GT index) and ``t``.
    """
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    flat_runs = _iter_report_runs(reports)
    all_seq_ids = {str(run.get("seq_id") or gid or "run") for gid, run in flat_runs}
    n_runs = 0
    n_rows = 0
    for group_id, run in flat_runs:
        entries = run.get("_per_frame") or []
        if not entries:
            continue
        seq_id = str(run.get("seq_id") or group_id or "run")
        safe = export_stem(seq_id, all_seq_ids)
        gt_rows: list[list[Any]] = []
        raw_rows: list[list[Any]] = []
        aligned_rows: list[list[Any]] = []
        for entry in entries:
            gt_rows.append(
                _std_trajectory_row(
                    entry.get("gt_frame"),
                    entry.get("gt_t_s", 0.0),
                    entry.get("gt_xyz_m"),
                    entry.get("gt_quat_xyzw"),
                    entry.get("gt_speed_mps", 0.0),
                )
            )
            raw_rows.append(
                _std_trajectory_row(
                    entry.get("local_frame"),
                    entry.get("teacher_t_s", 0.0),
                    entry.get("teacher_raw_xyz"),
                    entry.get("teacher_raw_quat_xyzw"),
                    entry.get("teacher_raw_speed", 0.0),
                )
            )
            aligned_rows.append(
                _std_trajectory_row(
                    entry.get("gt_frame"),
                    entry.get("gt_t_s", 0.0),
                    entry.get("teacher_aligned_xyz_m"),
                    entry.get("teacher_aligned_quat_xyzw"),
                    entry.get("teacher_aligned_speed_mps", 0.0),
                )
            )
        _write_standard_csv(export_dir / f"{safe}_gt.csv", gt_rows)
        _write_standard_csv(export_dir / f"{safe}_teacher_raw.csv", raw_rows)
        _write_standard_csv(export_dir / f"{safe}_teacher_aligned.csv", aligned_rows)
        n_runs += 1
        n_rows += len(entries)
    return n_runs, n_rows


def _check_teacher_run(
    run_dir: Path,
    seq_id: str,
    gt_source: Any,
    layout: dict[str, Path],
    args: argparse.Namespace,
) -> dict[str, Any]:
    row: dict[str, Any] = {"seq_id": seq_id, "teacher_dir": str(run_dir)}
    try:
        run = _load_teacher_run(run_dir)
        poses = run["poses"]
        frame_files, frame_source = _resolve_frame_files(
            run_dir, run["manifest"], len(poses), layout["project_root"]
        )
        if frame_files is None:
            if len(poses) == len(gt_source.poses):
                idx = np.arange(len(poses), dtype=np.int64)
                mapping = {
                    "method": "index_1to1_fallback",
                    "frames": len(poses),
                    "frame_source": None,
                    "warning": "找不到教师帧文件，按同帧数假定 1:1 顺序",
                }
            else:
                raise FileNotFoundError(
                    "找不到教师输入帧文件（manifest.image_paths 不存在且 "
                    f"data/frames/{run_dir.name}/ 不存在或帧数不符），无法把 "
                    f"{len(poses)} 帧映射到原始 GT 的 {len(gt_source.poses)} 帧；"
                    "请保留 data/frames 目录或用 --gt-dir 指定原始序列"
                )
        else:
            idx, mapping = gt_source.map_frames(frame_files)
            mapping["frame_source"] = frame_source
        if len(idx) != len(poses):
            raise ValueError(f"frame mapping returned {len(idx)} != teacher poses {len(poses)}")

        gt_subset = gt_source.poses[idx]
        source_times = getattr(gt_source, "times", None)
        if source_times is not None and len(source_times) == len(gt_source.poses):
            gt_times_subset = np.asarray(source_times, dtype=np.float64)[idx]
        else:
            fps_val = float(getattr(gt_source, "fps", DEFAULT_FPS) or DEFAULT_FPS)
            gt_times_subset = idx.astype(np.float64) / fps_val
        gt_times_rel = gt_times_subset - gt_times_subset[0]
        # Teacher frames are the same physical frames (mapped by image content);
        # use the matched GT frame timestamps as the teacher time axis.
        teacher_times_rel = gt_times_rel.copy()
        res = _compare_pair(
            poses,
            gt_subset,
            args.sample,
            max_ate_ratio=args.max_ate_ratio,
            max_rot_deg=args.max_rot_deg,
            gt_times=gt_times_rel,
            teacher_times=teacher_times_rel,
        )
        gt_fps = float(getattr(gt_source, "fps", DEFAULT_FPS) or DEFAULT_FPS)
        res.update(
            {
                "seq_id": seq_id,
                "status": "PASS" if res.get("pass") else "FAIL",
                "teacher": {
                    "dir": run["dir"],
                    "chunks": run["chunks"],
                    "pose_convention": run["pose_convention"],
                    "keyframe_policy": run["keyframe_policy"],
                    "keyframe_interval": run["keyframe_interval"],
                },
                "mapping": mapping,
                "gt_first_index": int(idx[0]),
                "gt_last_index": int(idx[-1]),
                "gt_covered_frames": int(len(idx)),
                "gt_total_frames": int(len(gt_source.poses)),
                "coverage": float(len(idx) / max(len(gt_source.poses), 1)),
                "gt_source": gt_source.description,
                "gt_fps": gt_fps,
                "gt_time_step_s": float(1.0 / gt_fps),
                "gt_time_step_source": str(getattr(gt_source, "time_source", "fps")),
                "_raw_indices": idx,
            }
        )
        for key in ("ate_worst_frame", "rot_worst_frame", "speed_worst_frame"):
            local_frame = res.get(key)
            if local_frame is not None and 0 <= int(local_frame) < len(idx):
                res[key.replace("_frame", "_gt_index")] = int(idx[int(local_frame)])
        for key in ("sample_points", "_per_frame"):
            for entry in res.get(key, []):
                local_frame = int(entry.get("local_frame", -1))
                if 0 <= local_frame < len(idx):
                    entry["gt_frame"] = int(idx[local_frame])
        row.update(res)
        return row
    except Exception as exc:
        row.update(
            {
                "status": "FAIL",
                "pass": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
        )
        return row


def _latest_npz_mtime(run_dir: Path) -> float:
    mtimes = []
    for p in run_dir.glob("*.npz"):
        if not p.name.startswith("."):
            try:
                mtimes.append(p.stat().st_mtime)
            except OSError:
                pass
    return max(mtimes, default=0.0)


def _check_base(
    base: str,
    layout: dict[str, Path],
    args: argparse.Namespace,
) -> dict[str, Any]:
    teacher_outputs = layout["teacher_outputs"]
    full_dir = teacher_outputs / base
    part_dirs = _teacher_part_dirs(teacher_outputs, base)
    has_full = _has_teacher_npz(full_dir)
    prefer = str(getattr(args, "prefer", "auto") or "auto").lower()
    dup_warning = ""
    use_slices = bool(part_dirs) and not has_full

    if has_full and part_dirs:
        if prefer == "slices":
            use_slices = True
            dup_warning = (
                f"同时存在整段输出 ({base}) 与切片输出 ({base}_p1..p{len(part_dirs)})，"
                f"已按 --prefer slices 选用切片输出（共 {len(part_dirs)} 片）"
            )
        elif prefer == "full":
            use_slices = False
            dup_warning = (
                f"同时存在整段输出 ({base}) 与切片输出 ({base}_p1..p{len(part_dirs)})，"
                "已按 --prefer full 选用整段输出"
            )
        else:
            full_mtime = _latest_npz_mtime(full_dir)
            slices_mtime = max((_latest_npz_mtime(p) for _, p in part_dirs), default=0.0)
            use_slices = slices_mtime >= full_mtime
            chosen = f"切片输出（共 {len(part_dirs)} 片）" if use_slices else "整段输出"
            alt = "full" if use_slices else "slices"
            dup_warning = (
                f"同时存在整段输出 ({base}) 与切片输出 ({base}_p1..p{len(part_dirs)})，"
                f"已自动选用较新的{chosen}（如需切换可加 --prefer {alt}，或清理旧目录）"
            )
    if not has_full and not part_dirs:
        return {
            "seq_id": base,
            "status": "SKIP",
            "mode": "missing",
            "reason": f"teacher output not found: {full_dir}",
        }

    try:
        gt_source, gt_desc = _resolve_gt_source(base, args, layout["project_root"])
    except Exception as exc:
        return {
            "seq_id": base,
            "status": "FAIL",
            "mode": "gt_error",
            "reason": f"{type(exc).__name__}: {exc}",
        }
    if gt_source is None:
        return {
            "seq_id": base,
            "status": "SKIP",
            "mode": "gt_missing",
            "gt_total_frames": None,
            "reason": gt_desc,
        }

    if not use_slices:
        row = _check_teacher_run(full_dir, base, gt_source, layout, args)
        row["mode"] = "single"
        row["gt_source_description"] = gt_desc
        if dup_warning:
            row["warning"] = dup_warning
        return row

    indices = [idx for idx, _ in part_dirs]
    if indices != list(range(1, len(part_dirs) + 1)):
        rep_bad: dict[str, Any] = {
            "seq_id": base,
            "status": "FAIL",
            "mode": "slices",
            "reason": (
                "slice numbering not contiguous p1..pK: "
                f"{[p.name for _, p in part_dirs]}"
            ),
        }
        if dup_warning:
            rep_bad["warning"] = dup_warning
        return rep_bad

    rows = [
        _check_teacher_run(path, path.name, gt_source, layout, args)
        for _, path in part_dirs
    ]
    all_ok = all(bool(r.get("pass")) for r in rows)
    covered = np.zeros(len(gt_source.poses), dtype=bool)
    successful_rows = [r for r in rows if r.get("pass") or r.get("mapping")]
    for r in successful_rows:
        mapping = r.get("mapping") or {}
        # Recover the covered raw indices from the mapped row's range if possible.
        # Store them directly when available; fall back to first/last interval.
        raw_idx = r.get("_raw_indices")
        if raw_idx is not None:
            covered[np.asarray(raw_idx, dtype=np.int64)] = True
    order_problem = ""
    prev_first: int | None = None
    for r in successful_rows:
        first = r.get("gt_first_index")
        if first is None:
            continue
        if prev_first is not None and int(first) < prev_first:
            order_problem = (
                f"slice {r['seq_id']} maps before previous slice "
                f"(gt_first_index {first} < {prev_first})"
            )
            break
        prev_first = int(first)
    if order_problem:
        rep_ord: dict[str, Any] = {
            "seq_id": base,
            "status": "FAIL",
            "mode": "slices",
            "reason": order_problem,
            "parts": rows,
            "gt_source_description": gt_desc,
        }
        if dup_warning:
            rep_ord["warning"] = dup_warning
        return rep_ord
    slice_overlaps: list[dict[str, Any]] = []
    for prev_row, next_row in zip(rows, rows[1:]):
        prev_idx = prev_row.get("_raw_indices")
        next_idx = next_row.get("_raw_indices")
        if prev_idx is None or next_idx is None:
            continue
        overlap = int(np.intersect1d(np.asarray(prev_idx), np.asarray(next_idx)).size)
        slice_overlaps.append(
            {
                "prev": prev_row["seq_id"],
                "next": next_row["seq_id"],
                "overlap_frames": overlap,
            }
        )
    covered_count = int(covered.sum()) if any(r.get("_raw_indices") is not None for r in rows) else None
    rep_out: dict[str, Any] = {
        "seq_id": base,
        "status": "PASS" if all_ok else "FAIL",
        "mode": "slices",
        "slice_count": len(part_dirs),
        "parts": rows,
        "slice_overlaps": slice_overlaps,
        "covered_raw_frames": covered_count,
        "gt_total_frames": int(len(gt_source.poses)),
        "coverage": (
            float(covered_count / max(len(gt_source.poses), 1))
            if covered_count is not None
            else None
        ),
        "gt_source_description": gt_desc,
    }
    if dup_warning:
        rep_out["warning"] = dup_warning
    return rep_out


# ------------------------------------------------------------------------ CLI
def _resolve_layout(args: argparse.Namespace) -> dict[str, Path]:
    root = Path(args.data_root).expanduser().resolve()
    if (root / "data").is_dir():
        project_root, data_dir = root, root / "data"
    elif root.name == "data":
        project_root, data_dir = root.parent, root
    else:
        project_root, data_dir = root, root / "data"

    teacher = (
        Path(args.teacher_root).expanduser()
        if args.teacher_root
        else project_root.parent / "lingbot" / "lingbot-map-v2"
    )
    teacher = (
        (Path.cwd() / teacher).resolve() if not teacher.is_absolute() else teacher.resolve()
    )
    outputs = teacher if teacher.name == "outputs" else teacher / "outputs"
    if not outputs.is_dir() and (teacher / "outputs").is_dir():
        outputs = teacher / "outputs"
    return {
        "project_root": project_root,
        "data_dir": data_dir,
        "shard_root": data_dir / "processed",
        "teacher_outputs": outputs,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Simple check: dataset-native ground-truth odometry vs teacher pseudo-GT "
            "(Sim(3)-aligned; slices supported)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--data-root", default=".", help="Project root (default: current directory).")
    p.add_argument("--teacher-root", default=None, help="Teacher repo or outputs dir (default: ../lingbot/lingbot-map-v2).")
    p.add_argument(
        "--gt-root",
        default=None,
        help="Raw dataset root to search (default: <project>/datasets/train and datasets/download).",
    )
    p.add_argument(
        "--gt-dir",
        default=None,
        help="Explicit raw TartanGround sequence dir (or an exported GT .npz/.csv); applies to one --seq.",
    )
    p.add_argument(
        "--gt-npz",
        default=None,
        help="Explicit GT trajectory .npz (pose_c2w_metric) for single-sequence / full-frame checks.",
    )
    p.add_argument(
        "--gt-csv",
        default=None,
        help=(
            "Explicit standard trajectory CSV (frame,t,x,y,z,qx,qy,qz,qw,speed_mps) as GT; "
            "single-sequence / 1:1 frame order (use --gt-dir raw sequence for slices)."
        ),
    )
    p.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help=("GT timestamp/speed fps: 0 = auto from metadata.json time_step "
              "(fallback 10 Hz); used to derive t and speed_mps."),
    )
    p.add_argument("--camera", default="lcam_front", help="TartanGround camera name (default: lcam_front).")
    p.add_argument(
        "--seq",
        nargs="+",
        default=None,
        help=(
            "Teacher output name(s) WITHOUT directory (e.g. tg_abandonedcable_p1000). "
            "For slices pass the base name (e.g. tg_x for outputs/tg_x_p1..pK/). "
            "Multiple/comma-separated; omit/all = all teacher outputs."
        ),
    )
    p.add_argument("--sample", default="0", help="0/all=all frames; N=max frames per seq; 0<f<1=fraction.")
    p.add_argument(
        "--max-ate-ratio",
        type=float,
        default=DEFAULT_MAX_ATE_RATIO,
        help="PASS threshold: Sim(3) ATE RMSE / GT path length (default: 0.05 = 5%%).",
    )
    p.add_argument(
        "--max-rot-deg",
        type=float,
        default=DEFAULT_MAX_ROT_DEG,
        help="PASS threshold: mean orientation error after global rotation alignment, degrees (default: 5).",
    )
    p.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help=(
            "Optional per-frame comparison CSV: GT and teacher raw/aligned standard odometry "
            "fields (t, x/y/z, qx/qy/qz/qw, speed_mps), deltas, distance/rotation errors."
        ),
    )
    p.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help=(
            "Optional dir for standard trajectory CSVs (header frame,t,x,y,z,qx,qy,qz,qw,speed_mps): "
            "<seq>_gt.csv, <seq>_teacher_raw.csv and <seq>_teacher_aligned.csv per run/part."
        ),
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help=(
            "Recommended one-stop human-readable report bundle dir: writes index.html "
            "(embedded charts + Chinese diagnosis), SUMMARY.md, charts/*.png, and data/* "
            "(compact 14-col CSV, full 41-col CSV, report.json, and std/ trajectory CSVs)."
        ),
    )
    p.add_argument(
        "--prefer",
        choices=("auto", "slices", "full"),
        default="auto",
        help="When both full (<base>/) and sliced (<base>_p1..pK/) teacher outputs exist: pick newer automatically (default), or force slices/full.",
    )
    p.add_argument(
        "--brief",
        action="store_true",
        help="Print compact one-line results instead of the detailed report blocks.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    layout = _resolve_layout(args)

    if args.seq:
        bases: list[str] = []
        for token in args.seq:
            for part in str(token).split(","):
                part = part.strip()
                if not part:
                    continue
                if part.lower() == "all":
                    bases = _discover_bases(layout["teacher_outputs"])
                    break
                m = SLICE_RE.match(part)
                base = m.group("base") if m else part
                if base not in bases:
                    bases.append(base)
    else:
        bases = _discover_bases(layout["teacher_outputs"])

    if not bases:
        print(f"[error] no teacher outputs found under {layout['teacher_outputs']}")
        return 2
    if len(bases) > 1 and (args.gt_dir or args.gt_npz or args.gt_csv):
        print("[error] --gt-dir/--gt-npz/--gt-csv 只能配合单个 --seq 使用")
        return 2

    reports: list[dict[str, Any]] = []
    n_pass = n_fail = n_skip = 0
    for base in bases:
        rep = _check_base(base, layout, args)
        reports.append(rep)
        status = rep["status"]
        if status == "PASS":
            n_pass += 1
        elif status == "FAIL":
            n_fail += 1
        else:
            n_skip += 1
        if rep.get("mode") == "slices" and rep.get("parts"):
            if args.brief:
                for row in rep["parts"]:
                    print(_fmt_line(row["seq_id"], row, extra="[slice] "))
                if rep.get("status") == "FAIL" and rep.get("reason"):
                    print(f"[FAIL] {base:30s} {rep['reason']}")
                elif rep.get("coverage") is not None:
                    print(
                        f"       {base:30s} slices={rep.get('slice_count')} "
                        f"coverage={rep.get('covered_raw_frames')}/{rep.get('gt_total_frames')} "
                        f"({rep['coverage'] * 100:.1f}%)"
                    )
            else:
                print()
                print("\n".join(_slice_group_lines(base, rep)))
        else:
            if args.brief:
                print(_fmt_line(base, rep))
            else:
                print()
                print("\n".join(_result_block_lines(base, rep, show_sources=True)))

    print(
        f"\n[总结] 共 {len(reports)} 个序列/切片组："
        f"通过 {n_pass}，失败 {n_fail}，跳过 {n_skip}"
    )
    if not args.brief:
        print(
            "[术语] 位置误差 = Sim(3) 对齐后相机中心 ATE RMSE（括号内为占 GT 路径长度的百分比）；\n"
            "       朝向误差 = 全局旋转对齐后的姿态夹角；scale = 教师单位→GT 米制的拟合倍数（不是误差）；\n"
            "       标准轨迹字段 = frame,t,x,y,z,qx,qy,qz,qw,speed_mps（GT 来自 metadata.zip/pose_<cam>.txt，\n"
            "       教师由 poses_c2w 换算；四元数按 q/-q 同号后比较；速度误差为诊断项）；\n"
            f"       门槛: 位置 ATE RMSE / GT 路径 ≤ {args.max_ate_ratio * 100:.2f}%，"
            f"朝向平均误差 ≤ {args.max_rot_deg:.2f}°（可用 --max-ate-ratio / --max-rot-deg 修改）"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(_clean(reports), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[report] {args.out}")
    if args.csv is not None:
        csv_path = Path(args.csv)
        if not csv_path.is_absolute():
            csv_path = (Path.cwd() / csv_path).resolve()
        n_rows = _write_csv(csv_path, reports)
        print(
            f"[csv] {csv_path}（{n_rows} 行逐帧对照：GT/教师 t、x/y/z、qx/qy/qz/qw、speed_mps 及误差）"
        )
    if args.export_dir is not None:
        export_dir = Path(args.export_dir)
        if not export_dir.is_absolute():
            export_dir = (Path.cwd() / export_dir).resolve()
        n_runs, n_rows = _write_standard_exports(export_dir, reports)
        print(
            f"[export] {export_dir}（{n_runs} 组 × 3 个标准轨迹 CSV，共 {n_rows} 行；"
            "表头 frame,t,x,y,z,qx,qy,qz,qw,speed_mps）"
        )
    if args.report_dir is not None:
        report_dir = Path(args.report_dir)
        if not report_dir.is_absolute():
            report_dir = (Path.cwd() / report_dir).resolve()
        data_dir = report_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "report.json").write_text(
            json.dumps(_clean(reports), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _write_csv(data_dir / "per_frame_full.csv", reports)
        _write_standard_exports(data_dir / "std", reports)
        bundle = generate_report_bundle(reports, report_dir)
        print(f"[report-dir] {report_dir}")
        print(f"  打开可视化报告: {bundle['html']}")
        print(f"  查看简洁摘要  : {bundle['md']}")
        print(f"  精简逐帧表    : {bundle['compact_csv']}")
    return 0 if n_fail == 0 else 1


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
