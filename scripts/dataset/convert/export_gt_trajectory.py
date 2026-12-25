#!/usr/bin/env python3
"""Export dataset-native ground-truth odometry to the project's standard files.

Supported kinds
---------------
``tartanground``
    ``pose_<cam>.txt`` — one line per frame ``tx ty tz qx qy qz qw`` (camera->world,
    AirSim NED camera axes). Read from the sequence folder *or* from ``metadata.zip``.
``tum``
    ``groundtruth.txt`` — ``timestamp tx ty tz qx qy qz qw`` (cam->world, OpenCV axes).
``grandtour``
    ``cpt7_ie_tc_odometry`` zarr (folder or ``.tar``):
    ``pose_pos [N,3]`` (ENU), ``pose_orien [N,4]``, ``timestamp [N]``.
    Requires the optional ``zarr`` + ``numcodecs`` packages.
``shard``
    An existing training ``.npz`` shard; re-exports its ``pose_c2w_metric``.

Output = the same schema the runtime writes (see ``lingbot_mono_vo.runtime``)::

    <out-dir>/<stem>.npz    pose_c2w_metric [N,4,4] + timestamps [N]
    <out-dir>/<stem>.csv    frame,t,x,y,z,qx,qy,qz,qw,speed_mps
    <out-dir>/<stem>.tum    evo-compatible
    <out-dir>/<stem>_summary.json

Coordinate conventions (important for plots / metrics)
------------------------------------------------------
* TartanGround: ``convert_tartan_gt.pose7_to_c2w`` rotates the NED camera
  rotation into the OpenCV camera frame; translations stay in the NED world.
  Plotting/metrics always align to frame 0 first (``inv(T0) @ T``), which is a
  global rigid transform and therefore removes this world-frame difference —
  the exported GT is therefore directly comparable with the training shards.
* GrandTour: ENU positions/orientations are mapped to the project's OpenCV world
  (x east, y down, z north) with ``ENU_TO_OPENCV``. The quaternion is assumed
  body->ENU (ROS convention); pass ``--orien w2b`` if the plot comes out mirrored.
* TUM: ``groundtruth.txt`` is already camera->world in OpenCV axes.

Examples
--------
    python scripts/dataset/convert/export_gt_trajectory.py --kind tartanground \
        --seq-dir data/raw/tartanground/AbandonedCable/Data_diff/P1000 \
        --out-dir datasets/test/tartanground_p1000/gt

    python scripts/dataset/convert/export_gt_trajectory.py --kind grandtour \
        --mission-dir data/raw/grandtour/2024-10-01-11-29-55 --stride 10 \
        --out-dir datasets/test/grandtour_20241001_112955/gt

    python scripts/dataset/convert/export_gt_trajectory.py --kind shard \
        --shard data/processed/tg_abandonedcable_p1000.npz \
        --out-dir /tmp/gt_p1000
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "scripts" / "dataset" / "download"))

from lingbot_mono_vo.runtime import path_length, save_trajectory  # noqa: E402
from convert_tartan_gt import pose7_to_c2w  # noqa: E402

# ENU world (x east, y north, z up) -> project OpenCV world (x east, y down, z north)
ENU_TO_OPENCV = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

POSE_KEYS = ("pose_c2w_metric", "pose_c2w", "poses_c2w", "c2w", "poses")

GT_KINDS = ("tartanground", "tum", "grandtour", "shard")


# --------------------------------------------------------------------- helpers
def quat_to_rot(q: Sequence[float], order: str = "xyzw") -> np.ndarray:
    """Quaternion -> 3x3 rotation matrix. ``order`` is ``xyzw`` or ``wxyz``."""
    values = np.asarray(q, dtype=np.float64).reshape(4)
    if order == "wxyz":
        w, x, y, z = values
    elif order == "xyzw":
        x, y, z, w = values
    else:
        raise ValueError(f"unsupported quaternion order: {order}")
    n = float(np.linalg.norm([x, y, z, w]))
    if n < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _subsample(n: int, stride: int, max_frames: int) -> np.ndarray:
    if stride < 1:
        raise ValueError("stride must be >= 1")
    idx = np.arange(0, n, stride, dtype=np.int64)
    if max_frames and max_frames > 0:
        idx = idx[:max_frames]
    return idx


def _tartan_time_step(seq_dir: Path) -> float | None:
    """Read ``time_step`` from ``P####_metadata.json`` (folder or metadata.zip)."""
    candidates = sorted(seq_dir.glob("*_metadata.json"))
    if candidates:
        try:
            payload = json.loads(candidates[0].read_text(encoding="utf-8"))
            step = float(payload.get("time_step", 0.0))
            return step if step > 0 else None
        except (OSError, ValueError, TypeError):
            return None
    meta_zip = seq_dir / "metadata.zip"
    if meta_zip.is_file():
        try:
            with zipfile.ZipFile(meta_zip) as zf:
                for name in zf.namelist():
                    if name.endswith("_metadata.json"):
                        payload = json.loads(zf.read(name).decode("utf-8"))
                        step = float(payload.get("time_step", 0.0))
                        return step if step > 0 else None
        except (OSError, ValueError, TypeError, zipfile.BadZipFile):
            return None
    return None


def read_tartan_pose7(seq_dir: Path, camera: str = "lcam_front") -> tuple[np.ndarray, str]:
    """Read the 7-column pose file from the sequence folder or ``metadata.zip``."""
    seq_dir = Path(seq_dir)
    pose_path = seq_dir / f"pose_{camera}.txt"
    if pose_path.is_file():
        buf = pose_path.read_bytes()
        origin = str(pose_path)
    else:
        meta_zip = seq_dir / "metadata.zip"
        if not meta_zip.is_file():
            raise FileNotFoundError(
                f"找不到 {pose_path}，也没有 {meta_zip}；这不是有效的 TartanGround 序列目录"
            )
        member = f"pose_{camera}.txt"
        with zipfile.ZipFile(meta_zip) as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"{meta_zip} 里没有 {member}")
            buf = zf.read(member)
        origin = f"{meta_zip}:{member}"
    poses = np.loadtxt(io.BytesIO(buf))
    poses = np.atleast_2d(poses)
    if poses.ndim != 2 or poses.shape[1] < 7:
        raise ValueError(f"{origin} 不是每行 7 个数的位姿文件（实际列数 {poses.shape[1]}）")
    return poses[:, :7], origin


# ---------------------------------------------------------------- dataset kinds
def load_tartanground(
    seq_dir: Path,
    camera: str = "lcam_front",
    fps: float = 0.0,
    stride: int = 1,
    max_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    pose7, origin = read_tartan_pose7(seq_dir, camera)
    idx = _subsample(len(pose7), stride, max_frames)
    rows = pose7[idx]
    poses = np.stack([pose7_to_c2w(row) for row in rows], axis=0)

    time_step = _tartan_time_step(Path(seq_dir))
    fps_used = fps if fps > 0 else (1.0 / time_step if time_step else 10.0)
    times = np.arange(len(poses), dtype=np.float64) / fps_used
    meta: dict[str, object] = {
        "kind": "tartanground",
        "source": origin,
        "camera": camera,
        "fps": fps_used,
        "stride": stride,
        "pose_convention": "c2w, translation in AirSim NED world; rotation in OpenCV camera axes",
    }
    return poses, times, meta


def load_tum(
    seq_dir: Path,
    stride: int = 1,
    max_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    from fetch_tum_samples import read_groundtruth  # local import: stdlib+numpy only

    seq_dir = Path(seq_dir)
    if not (seq_dir / "groundtruth.txt").is_file():
        raise FileNotFoundError(f"{seq_dir} 下没有 groundtruth.txt；这不是 TUM RGB-D 序列目录")
    stamps, poses_all = read_groundtruth(seq_dir)
    idx = _subsample(len(poses_all), stride, max_frames)
    poses = poses_all[idx]
    stamps = stamps[idx]
    times = stamps - stamps[0] if len(stamps) else stamps
    meta: dict[str, object] = {
        "kind": "tum",
        "source": str(seq_dir / "groundtruth.txt"),
        "stride": stride,
        "pose_convention": "c2w, OpenCV axes, metric motion-capture ground truth",
        "raw_start_timestamp": float(stamps[0]) if len(stamps) else None,
    }
    return poses, times, meta


def grandtour_arrays_to_c2w(
    positions: np.ndarray,
    orientations: np.ndarray,
    quat_order: str = "xyzw",
    orien: str = "b2w",
) -> np.ndarray:
    """ENU positions/orientations -> OpenCV-world c2w poses (pure, unit-testable)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    ori = np.asarray(orientations, dtype=np.float64).reshape(-1, 4)
    if len(pos) != len(ori):
        raise ValueError(f"pose_pos ({len(pos)}) != pose_orien ({len(ori)})")
    poses = np.tile(np.eye(4, dtype=np.float64), (len(pos), 1, 1))
    for i in range(len(pos)):
        rot = quat_to_rot(ori[i], quat_order)
        if orien == "w2b":
            rot = rot.T
        elif orien != "b2w":
            raise ValueError(f"unsupported orientation convention: {orien}")
        poses[i, :3, :3] = ENU_TO_OPENCV @ rot
        poses[i, :3, 3] = ENU_TO_OPENCV @ pos[i]
    return poses


def _extract_tar_safe(archive: Path, target: Path) -> None:
    """Extract a tar while rejecting absolute paths and ``..`` traversal."""
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as handle:
        members = []
        for member in handle.getmembers():
            name = member.name.replace("\\", "/")
            parts = Path(name).parts
            if Path(name).is_absolute() or any(part == ".." for part in parts):
                print(f"[warn] skip unsafe tar member: {member.name}")
                continue
            members.append(member)
        try:
            handle.extractall(path=target, members=members, filter="data")
        except TypeError:  # Python < 3.12
            handle.extractall(path=target, members=members)


def load_grandtour(
    mission_dir: Path,
    stream: str = "cpt7_ie_tc_odometry",
    quat_order: str = "xyzw",
    orien: str = "b2w",
    stride: int = 10,
    max_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    mission_dir = Path(mission_dir)
    data_dir = mission_dir / "data"
    candidates = [data_dir / stream, data_dir / f"{stream}.tar"]
    source = next((p for p in candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(
            f"{mission_dir} 下没有 data/{stream} 或 data/{stream}.tar（GrandTour GT 里程计）"
        )

    try:
        import zarr  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - depends on the environment
        print(
            "[error] 读取 GrandTour GT 需要 zarr + numcodecs：\n"
            "        pip install 'zarr>=2.18,<3' numcodecs\n"
            "        （或用 --kind shard 读取已转换好的 .npz）"
        )
        raise SystemExit(3) from exc

    tmp: tempfile.TemporaryDirectory | None = None
    try:
        if source.is_dir():
            root = source
        else:
            tmp = tempfile.TemporaryDirectory(prefix="lingbot_gt_")
            _extract_tar_safe(source, Path(tmp.name))
            hits = sorted(p.parent for p in Path(tmp.name).rglob("pose_pos") if p.is_dir())
            if not hits:
                raise FileNotFoundError(f"{source} 里找不到 zarr 数组 pose_pos/")
            root = hits[0]

        store = zarr.open(str(root), mode="r")
        positions = np.asarray(store["pose_pos"][:], dtype=np.float64)
        orientations = np.asarray(store["pose_orien"][:], dtype=np.float64)
        try:
            stamps = np.asarray(store["timestamp"][:], dtype=np.float64)
        except KeyError:
            stamps = np.arange(len(positions), dtype=np.float64)
    finally:
        if tmp is not None:
            tmp.cleanup()

    n = min(len(positions), len(orientations), len(stamps))
    idx = _subsample(n, stride, max_frames)
    poses = grandtour_arrays_to_c2w(
        positions[idx], orientations[idx], quat_order=quat_order, orien=orien
    )
    times = stamps[idx]
    times = times - times[0] if len(times) else times
    meta: dict[str, object] = {
        "kind": "grandtour",
        "source": str(source),
        "stream": stream,
        "stride": stride,
        "quat_order": quat_order,
        "orien": orien,
        "raw_samples": int(n),
        "pose_convention": "c2w, ENU mapped to OpenCV world (x east, y down, z north)",
    }
    return poses, times, meta


def load_shard(
    shard: Path,
    stride: int = 1,
    max_frames: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    shard = Path(shard)
    if not shard.is_file():
        raise FileNotFoundError(f"{shard} 不存在")
    with np.load(str(shard), allow_pickle=False) as data:
        key = next((k for k in POSE_KEYS if k in data.files), None)
        if key is None:
            raise ValueError(f"{shard} 里没有位姿数组（期望 {POSE_KEYS[0]}）")
        poses_all = np.asarray(data[key], dtype=np.float64)
        if "timestamps" in data.files:
            times_all = np.asarray(data["timestamps"], dtype=np.float64)
        else:
            times_all = np.arange(len(poses_all), dtype=np.float64) / 10.0
        teacher_meta = data["teacher_meta_json"] if "teacher_meta_json" in data.files else None
    if poses_all.ndim != 3 or poses_all.shape[1:] != (4, 4):
        raise ValueError(f"{shard}: {key} 形状 {poses_all.shape}，要求 [N,4,4]")
    idx = _subsample(len(poses_all), stride, max_frames)
    poses = poses_all[idx]
    times = times_all[idx]
    times = times - times[0] if len(times) else times
    meta: dict[str, object] = {
        "kind": "shard",
        "source": str(shard),
        "pose_key": key,
        "stride": stride,
        "pose_convention": "copied from the shard (pose_c2w_metric)",
    }
    if teacher_meta is not None:
        try:
            meta["teacher_meta"] = json.loads(str(teacher_meta.item() if hasattr(teacher_meta, "item") else teacher_meta))
        except (TypeError, ValueError):
            pass
    return poses, times, meta


# -------------------------------------------------------------------- exporter
def export_poses(
    poses: np.ndarray,
    times: np.ndarray,
    out_dir: Path,
    stem: str = "trajectory",
    meta: dict[str, object] | None = None,
) -> dict[str, str]:
    """Write the standard npz/csv/tum (+summary json) for any pose array."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"poses must be [N,4,4], got {poses.shape}")
    payload: dict[str, object] = dict(meta or {})
    payload.setdefault("exported_by", "scripts/dataset/convert/export_gt_trajectory.py")
    payload["path_length_m"] = round(path_length(poses), 6)
    return save_trajectory(poses, Path(out_dir), timestamps=times, stem=stem, meta=payload)


def export(kind: str, out_dir: Path, stem: str = "trajectory", **kwargs) -> dict[str, str]:
    """Load dataset-native GT and write the standard trajectory artifacts."""
    if kind == "tartanground":
        poses, times, meta = load_tartanground(**kwargs)
    elif kind == "tum":
        poses, times, meta = load_tum(**kwargs)
    elif kind == "grandtour":
        poses, times, meta = load_grandtour(**kwargs)
    elif kind == "shard":
        poses, times, meta = load_shard(**kwargs)
    else:
        raise ValueError(f"unsupported kind: {kind} (choose from {GT_KINDS})")
    print(
        f"[gt] {kind}: {len(poses)} frames, {path_length(poses):.3f} m, "
        f"{times[-1]:.1f}s -> {out_dir}"
    )
    return export_poses(poses, times, out_dir, stem=stem, meta=meta)


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dataset-native GT odometry -> standard trajectory.npz/.csv/.tum."
    )
    parser.add_argument("--kind", choices=GT_KINDS, required=True)
    parser.add_argument("--seq-dir", type=Path, help="tartanground / tum sequence folder.")
    parser.add_argument("--mission-dir", type=Path, help="grandtour mission folder.")
    parser.add_argument("--shard", type=Path, help="existing .npz shard (kind=shard).")
    parser.add_argument("--camera", default="lcam_front", help="TartanGround camera name.")
    parser.add_argument("--fps", type=float, default=0.0, help="0 = auto (metadata or 10 Hz).")
    parser.add_argument("--stride", type=int, default=1, help="Keep every N-th sample.")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap exported samples (0 = all).")
    parser.add_argument("--stream", default="cpt7_ie_tc_odometry", help="GrandTour odometry stream.")
    parser.add_argument("--quat-order", choices=["xyzw", "wxyz"], default="xyzw")
    parser.add_argument("--orien", choices=["b2w", "w2b"], default="b2w")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/gt"))
    parser.add_argument("--stem", default="trajectory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.kind in {"tartanground", "tum"}:
            if args.seq_dir is None:
                raise SystemExit("[error] 缺少 --seq-dir")
            kwargs = dict(seq_dir=args.seq_dir, stride=args.stride, max_frames=args.max_frames)
            if args.kind == "tartanground":
                kwargs.update(camera=args.camera, fps=args.fps)
        elif args.kind == "grandtour":
            if args.mission_dir is None:
                raise SystemExit("[error] 缺少 --mission-dir")
            kwargs = dict(
                mission_dir=args.mission_dir,
                stream=args.stream,
                quat_order=args.quat_order,
                orien=args.orien,
                stride=args.stride,
                max_frames=args.max_frames,
            )
        else:
            if args.shard is None:
                raise SystemExit("[error] 缺少 --shard")
            kwargs = dict(shard=args.shard, stride=args.stride, max_frames=args.max_frames)

        paths = export(args.kind, args.out_dir, stem=args.stem, **kwargs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}")
        return 2
    print("[out] " + ", ".join(f"{key}={value}" for key, value in paths.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
