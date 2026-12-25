#!/usr/bin/env python3
"""Dump what a teacher/prediction npz actually contains (pose convention facts).

The route map is only as good as the poses in the file. When a 348 s walk "covers"
7 m, the file is not storing camera positions and no stitching can fix it — this
script prints the numbers that identify which convention was written:

    python scripts/dataset/teacher/inspect_teacher_poses.py \
        --inputs data/processed/gt_20241001_112955_p{1..5}.npz \
        --gt datasets/test/grandtour_20241001_112955/gt/trajectory.npz

Legend for the verdict line
---------------------------
* ``c2w``          positions grow with the walk, orientations point along it
* ``rot_t``        positions are fine but ``R`` is transposed (w2c rotation)
* ``w2c``          positions are ``-R^T t``: magnitude == distance to origin
* ``incremental``  positions are per-frame offsets: path >> displacement,
                   orientations almost identity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stitch_trajectories import _path_length, _spread_m, compose_incremental  # noqa: E402

POSE_KEYS = ("pose_c2w_metric", "pose_c2w", "poses_c2w", "c2w", "poses")


def _rot_identity_deg(poses: np.ndarray) -> float:
    rot = poses[:, :3, :3]
    trace = np.clip((np.einsum("nii->n", rot) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)).mean())


def describe(path: Path) -> dict | None:
    with np.load(str(path), allow_pickle=False) as data:
        keys = list(data.files)
        poses = next((np.asarray(data[k], dtype=np.float64) for k in POSE_KEYS if k in data),
                     None)
        extra = {k: data[k] for k in ("scale_valid", "num_frames") if k in data}
    if poses is None:
        print(f"[skip] {path.name}: no pose key (has {keys[:6]}...)")
        return None
    pos = poses[:, :3, 3]
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=-1) if len(pos) > 1 else np.zeros(1)
    path_len = _path_length(poses)
    disp = float(np.linalg.norm(pos[-1] - pos[0]))
    med_step = float(np.median(steps)) if len(steps) else 0.0
    # 「滑动窗口每窗口重置」的教师：位置每隔 N 帧掉回原点 -> 巨大的跳变
    resets = int((steps > max(10.0 * med_step, 1e-9)).sum()) if med_step > 0 else 0
    info = {
        "name": path.name,
        "frames": int(len(poses)),
        "path_m": path_len,
        "disp_m": disp,
        "disp_ratio": disp / path_len if path_len > 1e-9 else 0.0,
        "step_m": med_step,
        "resets": resets,
        "extent_m": _spread_m(pos),
        "rot_from_identity_deg": _rot_identity_deg(poses),
        "scale_valid": bool(np.asarray(extra["scale_valid"]).ravel()[0]) if "scale_valid" in extra else None,
    }
    info["composed_path_m"] = _path_length(compose_incremental(poses))
    info["verdict"] = _guess(info)
    print(
        f"  {info['name']}: {info['frames']} 帧  path {path_len:.2f} m  "
        f"首尾位移 {disp:.2f} m (ratio {info['disp_ratio']:.4f})\n"
        f"      中位步长 {info['step_m'] * 1000:.2f} mm  散布 {info['extent_m']:.2f} m  "
        f"朝向偏离单位阵 {info['rot_from_identity_deg']:.1f} deg  "
        f"积分后 {info['composed_path_m']:.1f} m  跳变 {info['resets']} 次  "
        f"scale_valid={info['scale_valid']}"
        f"\n      判定: {info['verdict']}"
    )
    return info


def _guess(info: dict) -> str:
    if info["resets"] >= 3 and info["disp_ratio"] < 0.3:
        return "滑动窗口重置（每窗口相对自己的第一帧）—— 需要按窗口拼接，不能直接当 c2w"
    if info["disp_ratio"] < 0.02 and info["rot_from_identity_deg"] < 15.0:
        return "incremental（逐帧相对位姿）"
    if info["disp_ratio"] > 0.3:
        return "c2w（位置像相机轨迹；尺度误差请与 GT 步长对比）"
    return "不确定（可能是 w2c / rot_t）：交给 stitch --pose-mode auto 用 GT 判定"


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect pose convention of an npz.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=None, help="可选：参考 GT，做长度对比")
    args = parser.parse_args()

    print("=== pose facts ===")
    rows = [info for info in (describe(p) for p in args.inputs) if info]
    if not rows:
        return 1
    total = sum(r["path_m"] for r in rows)
    print(f"  合计 path {total:.2f} m（未去重叠）")
    if args.gt is not None:
        gt_info = describe(args.gt)
        if gt_info is not None:
            print(f"  GT 长度比（教师/GT）：{total / max(gt_info['path_m'], 1e-9):.3f}")
            print(f"  若教师是 c2w 但尺度过小，锚定需要的尺度倍数约 "
                  f"x{gt_info['path_m'] / max(total, 1e-9):.2f}")
    print("\n下一步：把上面每段的『判定』贴回来；判定为 rot_t/incremental 时\n"
          "stitch_trajectories.py --pose-mode auto 会自动选对读法。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
