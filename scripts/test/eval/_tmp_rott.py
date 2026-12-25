"""Throwaway: teacher with transposed rotation blocks must be auto-detected."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "stitch_trajectories", ROOT / "scripts" / "dataset" / "teacher" / "stitch_trajectories.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

gt = np.load(ROOT / "datasets/test/grandtour_20241001_112955/gt/trajectory.npz")[
    "pose_c2w_metric"
].astype(np.float64)
gt = gt[: int(len(gt) * 0.8)]
rng = np.random.default_rng(3)

n_video, overlap, length = 3387, 8, 684
idx = np.linspace(0, len(gt) - 1, n_video).round().astype(int)
frames = gt[idx]

segments = []
for i in range(5):
    lo = i * (length - overlap)
    seg_gt = frames[lo:lo + length]
    seg = np.einsum("ij,njk->nik", np.linalg.inv(seg_gt[0]), seg_gt)   # 自己的世界系
    seg[:, :3, 3] *= 0.107                    # 教师尺度偏低 ~9 倍
    seg[:, :3, :3] = np.transpose(seg[:, :3, :3], (0, 2, 1))          # 旋转块写反
    seg[:, :3, 3] += rng.normal(scale=0.02, size=seg[:, :3, 3].shape)
    segments.append(seg)

times = [np.arange(len(s)) / 9.73 for s in segments]
for i, s in enumerate(segments):
    print(f"input p{i + 1}: {len(s)} frames, path {mod._path_length(s):.2f} m")
poses, _, report, _ = mod.stitch(
    segments, times, overlap, fps=9.73, gt_reference=gt, anchor_to_gt=True
)
print("pose_mode:", report["pose_mode"])
print("path:", round(report["path_length_m"], 1), "gt:", round(mod._path_length(gt), 1))
for info in report.get("gt_anchors", []):
    print(f"  teacher {info['teacher_length_m']:.1f} m vs GT {info['gt_length_m']:.1f} m "
          f"scale x{info['scale']:.3f} rmse {info['trans_rmse_m']:.2f} "
          f"rot {info['rot_rmse_deg']:.1f} orient {info['orient_rot_deg']:.1f} "
          f"accepted={info['accepted']} [{info['method']}]")
truth = frames[: len(poses)]
err = np.linalg.norm(poses[:, :3, 3] - truth[:, :3, 3], axis=1)
print("pos err median", round(float(np.median(err)), 2), "rmse", round(float(np.sqrt((err ** 2).mean())), 2))
print("verdict:", mod.quality_issues(report) or "PASS")
