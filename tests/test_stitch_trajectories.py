"""Sim(3) stitching of segmented trajectories (no GPU, no data needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "teacher" / "stitch_trajectories.py"


def _load():
    spec = importlib.util.spec_from_file_location("stitch_trajectories", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _poses_from_xyz(xyz: np.ndarray) -> np.ndarray:
    poses = np.tile(np.eye(4), (len(xyz), 1, 1))
    poses[:, :3, 3] = xyz
    return poses


def test_umeyama_recovers_known_sim3() -> None:
    mod = _load()
    rng = np.random.default_rng(0)
    src = rng.normal(size=(20, 3))
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    scale, trans = 2.5, np.array([1.0, -2.0, 0.5])
    dst = scale * (src @ rot.T) + trans

    got_scale, got_rot, got_trans = mod.umeyama_sim3(src, dst)
    assert abs(got_scale - scale) < 1e-9
    assert np.allclose(got_rot, rot, atol=1e-9)
    assert np.allclose(got_trans, trans, atol=1e-9)


def test_smooth_positions_reduces_noise_and_length() -> None:
    mod = _load()
    rng = np.random.default_rng(3)
    truth = np.stack([np.arange(60.0), np.zeros(60), np.zeros(60)], axis=1)
    noisy = truth + rng.normal(scale=0.05, size=truth.shape)
    poses = _poses_from_xyz(noisy)
    smoothed = mod._smooth_positions(poses, 9)
    assert mod._path_length(smoothed) < mod._path_length(poses)
    interior = slice(10, -10)
    noisy_err = np.linalg.norm(noisy[interior] - truth[interior], axis=1).mean()
    smooth_err = np.linalg.norm(smoothed[interior, :3, 3] - truth[interior], axis=1).mean()
    assert smooth_err < noisy_err


def test_write_outputs_embeds_gt_window(tmp_path: Path) -> None:
    mod = _load()
    poses = _poses_from_xyz(np.stack([np.arange(5.0), np.zeros(5), np.zeros(5)], axis=1))
    times = np.arange(5, dtype=np.float64)
    report = {
        "path_length_m": 4.0,
        "num_frames": 5,
        "segments": 2,
        "overlap": 2,
        "gt_anchors": [
            {"used": True, "accepted": True, "window_start": 10, "window_end": 14},
            {"used": True, "accepted": True, "window_start": 20, "window_end": 24},
        ],
    }
    mod.write_outputs(poses, times, report, tmp_path, "teacher", plot=False)
    with np.load(tmp_path / "teacher.npz", allow_pickle=False) as data:
        assert int(data["gt_window_start"]) == 10
        assert int(data["gt_window_end"]) == 24
        embedded = json.loads(str(data["stitch_report_json"]))
        assert embedded["segments"] == 2
        assert embedded["gt_anchors"][1]["window_start"] == 20


def test_write_outputs_skips_gt_window_on_anchor_fallback(tmp_path: Path) -> None:
    """A fallback stitch lives in the teacher's own world: no GT window metadata."""
    mod = _load()
    poses = _poses_from_xyz(np.stack([np.arange(5.0), np.zeros(5), np.zeros(5)], axis=1))
    times = np.arange(5, dtype=np.float64)
    report = {
        "path_length_m": 4.0,
        "num_frames": 5,
        "segments": 2,
        "overlap": 2,
        "gt_anchor_fallback": True,
        "gt_anchors": [
            {"used": True, "accepted": True, "window_start": 10, "window_end": 14},
            {"used": True, "accepted": False, "window_start": 20, "window_end": 24},
        ],
    }
    mod.write_outputs(poses, times, report, tmp_path, "teacher", plot=False)
    with np.load(tmp_path / "teacher.npz", allow_pickle=False) as data:
        assert "gt_window_start" not in data.files
        assert "gt_window_end" not in data.files
        embedded = json.loads(str(data["stitch_report_json"]))
        assert embedded["gt_anchor_fallback"] is True


def test_write_outputs_saves_merged_gt_for_compare_plot(tmp_path: Path) -> None:
    mod = _load()
    xyz = np.stack([np.arange(5.0), np.zeros(5), np.zeros(5)], axis=1)
    poses = _poses_from_xyz(xyz)
    gt = _poses_from_xyz(xyz + np.array([0.0, 0.5, 0.0]))
    times = np.arange(5, dtype=np.float64)
    report = {"path_length_m": 4.0, "num_frames": 5, "segments": 2, "overlap": 2}

    mod.write_outputs(
        poses, times, report, tmp_path, "trajectory", plot=False,
        extras={"gt_poses": gt.astype(np.float32)},
    )

    with np.load(tmp_path / "trajectory_gt.npz", allow_pickle=False) as data:
        assert data["pose_c2w_metric"].shape == (5, 4, 4)
        assert np.allclose(data["pose_c2w_metric"], gt, atol=1e-6)
        assert np.allclose(data["timestamps"], times)


def test_stitch_recovers_world_trajectory() -> None:
    mod = _load()
    theta = np.linspace(0.0, 2.0 * np.pi, 30)
    xyz = np.stack(
        [2.0 * np.cos(theta), 0.3 * np.sin(2.0 * theta), 2.0 * np.sin(theta)],
        axis=1,
    )
    world = _poses_from_xyz(xyz)

    overlap = 6
    seg_a = world[:16].copy()

    scale = 0.7
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    trans = np.array([5.0, 1.0, -3.0])

    def to_local(poses: np.ndarray) -> np.ndarray:
        local = poses.copy()
        local[:, :3, :3] = rot.T @ poses[:, :3, :3]
        local[:, :3, 3] = ((poses[:, :3, 3] - trans) / scale) @ rot
        return local

    seg_b = to_local(world[10:26].copy())

    poses, times, report, extras = mod.stitch(
        [seg_a, seg_b],
        [np.arange(16) / 5.0, np.arange(16) / 5.0],
        overlap,
        fps=5.0,
    )

    assert report["segments"] == 2
    assert report["has_gt"] is False
    assert extras["gt_poses"] is None
    assert len(extras["segment_poses"]) == 2
    assert report["num_frames"] == 16 + (16 - overlap)
    assert abs(report["joints"][0]["scale"] - scale) < 1e-6
    assert report["joints"][0]["trans_rmse_m"] < 1e-6
    assert report["joints"][0]["rot_deg"] < 1e-6
    assert abs(report["joints"][0]["rot_applied_deg"] - 90.0) < 1e-6

    expected = np.concatenate([xyz[:16], xyz[16:26]], axis=0)
    assert np.allclose(poses[:, :3, 3], expected, atol=1e-4)
    assert np.all(np.diff(times) > 0.0)


def test_scale_segments_to_gt_fixes_no_baseline_scales() -> None:
    """老师分段的任意尺度：用整条 GT 的时段长度标定后，接缝应回到 scale=1。"""
    mod = _load()
    xyz = np.stack([np.arange(20.0), np.zeros(20), np.zeros(20)], axis=1)
    world = _poses_from_xyz(xyz)

    overlap = 8
    seg_a = world[:12].copy()
    seg_b = world[4:20].copy()
    seg_b[:, :3, 3] *= 0.5          # 第二段是另一套任意尺度
    gt = world[:20].copy()         # unique frames = 12 + 16 - 8 = 20

    _, _, report, _ = mod.stitch(
        [seg_a, seg_b],
        [np.arange(12) / 5.0, np.arange(16) / 5.0],
        overlap,
        fps=5.0,
        gt_reference=gt,
        scale_segments_to_gt=True,
    )

    assert np.isclose(report["gt_scales"][1], 2.0, atol=1e-6)
    assert np.isclose(report["path_length_m"], mod._path_length(gt), atol=1e-6)
    assert np.isclose(report["joints"][0]["scale"], 1.0, atol=1e-6)


def test_anchor_to_gt_recovers_world_frame_despite_segment_drift() -> None:
    """分段各自任意世界系（旋转+尺度+平移）：锚定到 GT 时段后应回到 GT 世界轨迹。"""
    mod = _load()
    theta = np.linspace(0.0, 1.5 * np.pi, 40)
    xyz = np.stack(
        [3.0 * np.cos(theta), 0.2 * np.sin(2.0 * theta), 3.0 * np.sin(theta)], axis=1
    )
    world = _poses_from_xyz(xyz)

    overlap = 8
    seg_a = world[:24].copy()
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    trans = np.array([12.0, -4.0, 3.0])
    scale = 0.4
    seg_b = world[16:40].copy()
    seg_b[:, :3, :3] = rot.T @ seg_b[:, :3, :3]
    seg_b[:, :3, 3] = ((seg_b[:, :3, 3] - trans) / scale) @ rot

    poses, _, report, _ = mod.stitch(
        [seg_a, seg_b],
        [np.arange(24) / 5.0, np.arange(24) / 5.0],
        overlap,
        fps=5.0,
        gt_reference=world,
        anchor_to_gt=True,
    )

    assert report["joints"][0]["method"] == "gt-anchor"
    assert np.isclose(report["gt_scales"][1], scale, atol=1e-6)
    assert report["gt_anchor_rmse_m"] < 1e-4
    assert report["joints"][0]["trans_rmse_m"] < 1e-3
    assert np.isclose(report["path_length_m"], mod._path_length(world), atol=1e-3)
    assert np.allclose(poses[:, :3, 3], world[:, :3, 3], atol=1e-3)


def test_anchor_to_gt_ignores_cold_start_flying_frames() -> None:
    """冷启动飞帧（几百米外）不能把整段拟合的尺度/旋转带跑。"""
    mod = _load()
    n = 120
    t = np.linspace(0.0, 1.0, n)
    xyz = np.stack([40.0 * t, 0.1 * np.sin(5.0 * t), -60.0 * t + 8.0 * np.sin(3.0 * t)], axis=1)
    gt = _poses_from_xyz(xyz)

    seg = gt.copy()
    seg[:, :3, 3] *= 0.8
    seg[:3, :3, 3] += np.array([300.0, -40.0, 500.0])   # 冷启动飞帧

    aligned, info = mod._align_segment_to_gt(seg, gt)
    assert abs(info["scale"] - 1.25) < 0.05
    assert info["trans_rmse_m"] < 2.0
    assert info["used"] < info["frames"]
    assert mod._anchor_is_sane(info)
    assert np.allclose(aligned[10:, :3, 3], gt[10:, :3, 3], atol=1.0)


def test_anchor_guard_rejects_absurd_scale_and_residual() -> None:
    """位置拟合不可信（尺度离谱 / 残差相对窗口过大）时必须判不可信。"""
    mod = _load()
    good = {"scale": 20.0, "trans_rmse_m": 1.0, "rot_rmse_deg": 120.0, "gt_length_m": 40.0}
    assert mod._anchor_is_sane(good)          # 朝向差不影响路线图
    assert not mod._anchor_is_sane({**good, "scale": 5e3})
    assert not mod._anchor_is_sane({**good, "trans_rmse_m": 39.0})
    assert mod._anchor_is_sane({"stationary": True, "scale": 1.0, "trans_rmse_m": 99.0})


def test_never_mix_anchored_and_unanchored_segments() -> None:
    """只要有段落锚不住，整条都回退（两套世界系混拼会把线甩到几十米外）。"""
    mod = _load()
    xyz = np.stack([np.arange(40.0), np.zeros(40), np.zeros(40)], axis=1)
    gt = _poses_from_xyz(xyz)
    seg_a, seg_b = gt[:24].copy(), gt[16:40].copy()
    original = mod._anchor_is_sane
    mod._anchor_is_sane = lambda info: False
    try:
        _, _, report, _ = mod.stitch(
            [seg_a, seg_b],
            [np.arange(24) / 5.0, np.arange(24) / 5.0],
            8,
            fps=5.0,
            gt_reference=gt,
            anchor_to_gt=True,
            pose_mode="c2w",
        )
    finally:
        mod._anchor_is_sane = original
    assert all(not info["accepted"] for info in report["gt_anchors"])
    assert report["joints"][0]["method"] != "gt-anchor"


def test_anchor_to_gt_requires_reference() -> None:
    mod = _load()
    xyz = np.stack([np.arange(20.0), np.zeros(20), np.zeros(20)], axis=1)
    world = _poses_from_xyz(xyz)
    try:
        mod.stitch([world[:12], world[4:20]], [np.arange(12) / 5.0, np.arange(16) / 5.0],
                   8, fps=5.0, anchor_to_gt=True)
    except ValueError as exc:
        assert "gt_reference" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("anchor_to_gt without gt_reference must raise")


def test_robust_sim3_ignores_one_flying_frame() -> None:
    """冷启动帧飞走时，最小二乘尺度会爆掉；鲁棒估计仍应该接近真值。"""
    mod = _load()
    rng = np.random.default_rng(1)
    src_pts = rng.normal(size=(8, 3))
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    scale, trans = 0.8, np.array([2.0, -1.0, 0.5])
    dst_pts = scale * (src_pts @ rot.T) + trans

    src = _poses_from_xyz(src_pts)
    dst = _poses_from_xyz(dst_pts)
    src[:, :3, :3] = rot.T
    bad = src.copy()
    bad[0, :3, 3] += np.array([50.0, 0.0, 0.0])  # 一帧飞走

    s_bad, _, _ = mod.umeyama_sim3(bad[:, :3, 3], dst[:, :3, 3])
    assert s_bad < 0.1 or s_bad > 10.0  # 普通最小二乘被带飞

    got_scale, got_rot, got_trans, info = mod.robust_sim3(bad, dst)
    assert abs(got_scale - scale) < 1e-6
    assert np.allclose(got_rot, rot, atol=1e-6)
    assert np.allclose(got_trans, trans, atol=1e-6)
    assert info["method"] == "robust"
    assert info["spread_src_m"] > 0.1  # 飞点被纳入 spread 统计，但不影响拟合


def test_stitch_clamps_absurd_scale_and_falls_back() -> None:
    """重叠帧尺度离谱（如 0.006x）时不能把整段缩成点，应限幅并标记回退。"""
    mod = _load()
    theta = np.linspace(0.0, 1.5 * np.pi, 24)
    xyz = np.stack([2.0 * np.cos(theta), 0.0 * theta, 2.0 * np.sin(theta)], axis=1)
    world = _poses_from_xyz(xyz)

    seg_a = world[:14].copy()
    seg_b = world[6:24].copy()
    seg_b[:, :3, 3] *= 500.0  # 模拟冷启动把前几帧放大几百倍

    poses, _, report, _ = mod.stitch(
        [seg_a, seg_b],
        [np.arange(14) / 5.0, np.arange(18) / 5.0],
        overlap=8,
        fps=5.0,
    )
    joint = report["joints"][0]
    assert 0.5 <= joint["scale"] <= 2.0
    assert joint["method"] != "robust"
    assert "raw_scale" in joint
    # 段没被缩成点：拼接后横向跨度与真实轨迹同量级
    assert float(np.ptp(poses[:, 0, 3])) > 3.0


def test_stitch_applies_same_transforms_to_gt() -> None:
    """GT 用每段同一个 Sim3 对齐/拼接，应还原成统一的真值轨迹。"""
    mod = _load()
    theta = np.linspace(0.0, 2.0 * np.pi, 40)
    xyz = np.stack([2.0 * np.cos(theta), 0.3 * np.sin(2.0 * theta), 2.0 * np.sin(theta)], axis=1)
    world = _poses_from_xyz(xyz)

    overlap = 6
    seg_a = world[:18].copy()
    # 第二段用自己的坐标系（旋转 + 平移 + 0.7 尺度）
    scale = 0.7
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    trans = np.array([5.0, 1.0, -3.0])
    seg_b = world[12:30].copy()
    seg_b[:, :3, :3] = rot.T @ seg_b[:, :3, :3]
    seg_b[:, :3, 3] = ((seg_b[:, :3, 3] - trans) / scale) @ rot

    gt_list = [world[:18].copy(), world[12:30].copy()]
    poses, _, report, extras = mod.stitch(
        [seg_a, seg_b],
        [np.arange(18) / 5.0, np.arange(18) / 5.0],
        overlap,
        fps=5.0,
        gt_list=gt_list,
    )

    assert report["has_gt"] is True
    gt = extras["gt_poses"]
    assert gt.shape[0] == report["num_frames"]
    expected = xyz[: 18 + (18 - overlap)]
    assert np.allclose(gt[:, :3, 3], expected, atol=1e-4)
    # 预测本身也对（同一套变换）
    assert np.allclose(poses[:, :3, 3], expected, atol=1e-4)


def test_stitch_rejects_too_few_overlap_frames() -> None:
    mod = _load()
    poses = _poses_from_xyz(np.zeros((10, 3)))
    try:
        mod.stitch([poses], [np.arange(10.0)], 2)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_cli_writes_stitched_outputs(tmp_path, monkeypatch) -> None:
    mod = _load()
    theta = np.linspace(0.0, 2.0 * np.pi, 20)
    xyz = np.stack([2.0 * np.cos(theta), 0.2 * np.sin(2.0 * theta), 2.0 * np.sin(theta)], axis=1)
    world = _poses_from_xyz(xyz)

    np.savez(tmp_path / "a.npz", pose_c2w_metric=world[:12].astype(np.float32),
             timestamps=np.arange(12) / 5.0)
    np.savez(tmp_path / "b.npz", pose_c2w_metric=world[8:20].astype(np.float32),
             timestamps=np.arange(12) / 5.0)
    # 每段的伪真值（与 pose 同源，这里只是验证 CLI 能把 GT 拼进去）
    np.savez(tmp_path / "a_gt.npz", pose_c2w_metric=world[:12].astype(np.float32))
    np.savez(tmp_path / "b_gt.npz", pose_c2w_metric=world[8:20].astype(np.float32))

    args = [
        "stitch", "--inputs", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"),
        "--gt-inputs", str(tmp_path / "a_gt.npz"), str(tmp_path / "b_gt.npz"),
        "--overlap", "4", "--fps", "5", "--out", str(tmp_path / "out"),
    ]
    monkeypatch.setattr("sys.argv", args)
    assert mod.main() == 0

    out = tmp_path / "out"
    assert (out / "trajectory_stitched.npz").is_file()
    assert (out / "trajectory_stitched.csv").is_file()
    assert (out / "trajectory_stitched.tum").is_file()
    report = json.loads((out / "stitch_report.json").read_text(encoding="utf-8"))
    assert report["has_gt"] is True


def test_gt_alignment_uses_all_overlap_frames() -> None:
    """GT 没有冷启动飞点：即使 --align-skip 很大，也要用满重叠帧估尺度。

    构造：共享区最后 4 帧几乎静止（旧代码只用这 4 帧 -> 无基线 -> 尺度退回 1），
    前 8 帧有真实位移。旧代码会把第二段 GT 放大 1/0.6，新代码应还原。
    """
    mod = _load()
    xs = np.concatenate(
        [
            np.linspace(0.0, 3.0, 12),
            3.0 + np.arange(4) * 0.002,  # 12..15: 近静止
            np.linspace(3.0, 6.0, 8),    # 16..23
        ]
    )
    xyz = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    world = _poses_from_xyz(xyz)

    overlap, align_skip = 12, 8
    seg_a = world[:16].copy()
    gt_a = world[:16].copy()

    def to_local(poses: np.ndarray, scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
        local = poses.copy()
        local[:, :3, :3] = rot.T @ poses[:, :3, :3]
        local[:, :3, 3] = ((poses[:, :3, 3] - trans) / scale) @ rot
        return local

    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    trans = np.array([2.0, -1.0, 0.5])
    seg_b = to_local(world[4:20].copy(), 0.6, rot, trans)
    gt_b = to_local(world[4:20].copy(), 0.6, rot, trans)

    _, _, report, extras = mod.stitch(
        [seg_a, seg_b],
        [np.arange(16) / 5.0, np.arange(16) / 5.0],
        overlap,
        fps=5.0,
        align_skip=align_skip,
        gt_list=[gt_a, gt_b],
    )
    gt = extras["gt_poses"]
    assert np.allclose(gt[:, :3, 3], xyz[:20], atol=1e-4)
    joint = report["joints"][0]
    assert joint["gt_method"] == "robust"
    assert abs(joint["gt_scale"] - 0.6) < 1e-6


def test_quality_issues_flags_bad_joint_and_length_ratio() -> None:
    mod = _load()
    bad = {        "joints": [
            {
                "pair": [0, 1],
                "method": "robust",
                "trans_rmse_m": 0.2,
                "rot_deg": 3.0,
                "scale": 1.5,
            }
        ],
        "path_length_ratio": 0.2,
    }
    issues = mod.quality_issues(bad)
    assert len(issues) == 4  # trans + rot + scale + ratio

    good = {
        "joints": [
            {
                "pair": [0, 1],
                "method": "robust",
                "trans_rmse_m": 0.01,
                "rot_deg": 0.2,
                "scale": 1.01,
            }
        ],
        "path_length_ratio": 0.95,
    }
    assert mod.quality_issues(good) == []


def test_quality_issues_ignores_joint_rotation_in_gt_anchor_mode() -> None:
    """锚定模式每段已独立对齐 GT，接缝残差只是教师自身误差，不该判 FAIL。"""
    mod = _load()
    report = {
        "joints": [
            {
                "pair": [0, 1],
                "method": "gt-anchor",
                "trans_rmse_m": 5.2,
                "rot_deg": 168.0,
                "scale": 1.0,
            }
        ],
        "path_length_ratio": 0.98,
    }
    assert mod.quality_issues(report) == []


def test_search_gt_mapping_finds_the_true_window() -> None:
    """帧号->GT 样本的映射不能靠假设：搜索应找回真实的 (start, step)。"""
    mod = _load()
    n = 460
    t = np.linspace(0.0, 1.0, n)
    xyz = np.stack([60.0 * t, 0.2 * np.sin(9.0 * t), 25.0 * np.sin(2.4 * np.pi * t)], axis=1)
    gt = _poses_from_xyz(xyz)

    step, start, length = 2, 12, 72
    overlap = 8
    frames = gt[start + step * np.arange(3 * length - 2 * overlap)]
    segments = []
    for i in range(3):
        lo = i * (length - overlap)
        seg = np.einsum("ij,njk->nik", np.linalg.inv(frames[lo]), frames[lo:lo + length])
        seg[:, :3, 3] *= 0.5 + 0.4 * i      # 每段任意尺度
        segments.append(seg)

    mapping = mod.search_gt_mapping(segments, gt, overlap)
    assert abs(mapping["start"] - start) <= 12
    assert abs(mapping["step"] - step) <= 0.2


def test_drop_fast_jumps_removes_cold_start_spikes() -> None:
    mod = _load()
    xyz = np.stack([np.arange(20.0), np.zeros(20), np.zeros(20)], axis=1)
    poses = _poses_from_xyz(xyz)
    poses[3, :3, 3] += np.array([300.0, 0.0, 400.0])

    kept, _, dropped = mod.drop_fast_jumps(poses, np.arange(20.0), max_step_m=5.0)
    assert dropped == 1
    assert len(kept) == 19
    expected = xyz[[i for i in range(20) if i != 3]]
    assert np.allclose(kept[:, :3, 3], expected, atol=1e-9)
