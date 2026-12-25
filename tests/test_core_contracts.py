"""Core contract unit tests for LingBot-Mono-VO."""

from __future__ import annotations

import numpy as np
import torch

from lingbot_mono_vo.data.dataset import foldback_sample_indices
from lingbot_mono_vo.geometry.metric_scale import (
    estimate_scale_from_depth_maps,
    estimate_scale_from_route,
)
from lingbot_mono_vo.geometry.ray_map import build_ray_map, resize_crop_with_intrinsics
from lingbot_mono_vo.geometry.rotation6d import (
    geodesic_rotation_error,
    mat_to_rot6d,
    rot6d_to_mat,
    se3_from_t_rot6d,
)
from lingbot_mono_vo.losses.vo_loss import CompositeVOLoss, VOLossConfig
from lingbot_mono_vo.models.gca_mask import build_gca_dense_mask
from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig
from lingbot_mono_vo.runtime.ring_kv_engine import FixedRingKVCache, RingKVConfig


def test_rot6d_roundtrip_and_orthogonality() -> None:
    raw = torch.randn(4, 10, 6)
    R = rot6d_to_mat(raw)
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(torch.matmul(R, R.transpose(-1, -2)), eye, atol=1e-5)
    assert torch.allclose(torch.det(R), torch.ones(4, 10), atol=1e-5)

    r6 = mat_to_rot6d(R)
    R2 = rot6d_to_mat(r6)
    err = geodesic_rotation_error(R, R2)
    assert float(err.max()) < 1e-3


def test_ray_map_multi_resolution_consistency() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    intr = (640.0, 640.0, 640.0, 360.0)
    _, intr_a = resize_crop_with_intrinsics(img, intr, (196, 336))
    _, intr_b = resize_crop_with_intrinsics(img, intr, (280, 504))

    ray_a = build_ray_map(196, 336, torch.tensor(intr_a))
    ray_b = build_ray_map(280, 504, torch.tensor(intr_b))
    # Optical center rays should both be near (0, 0)
    assert abs(float(ray_a[0, 98, 168])) < 0.02
    assert abs(float(ray_b[0, 140, 252])) < 0.02


def test_viewpoint_agnostic_metric_scale_recovery() -> None:
    rng = np.random.default_rng(0)
    # 1) Route-length calibration: arbitrary 3D motion (including vertical climb)
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (6, 4, 4)).copy()
    for i in range(6):
        poses[i, :3, 3] = [0.0, 0.3 * i, 0.4 * i]  # step = 0.5 units -> total = 2.5 units
    cal_r = estimate_scale_from_route(poses, known_distance=5.0)
    assert cal_r.valid and abs(cal_r.scale - 2.0) < 1e-6

    # 2) Metric depth map median-ratio calibration (works at any tilt/height, no ground needed)
    td = rng.uniform(0.5, 4.0, size=(4, 24, 32)).astype(np.float32)
    md = td * 2.5 + rng.normal(0.0, 0.02, size=td.shape).astype(np.float32)
    conf = np.full_like(td, 3.0)
    cal_d = estimate_scale_from_depth_maps(td, md, teacher_conf=conf)
    assert cal_d.valid
    assert abs(cal_d.scale - 2.5) < 0.05


def test_gca_3tier_causal_mask_structure() -> None:
    S, P, n_a, win, n_s = 12, 10, 2, 3, 4
    mask = build_gca_dense_mask(S, P, num_anchor=n_a, local_window=win, num_special=n_s)
    assert mask.shape == (S * P, S * P)

    # Anchor frame 0 attends bidirectionally to anchor frame 1
    assert bool(mask[0, P + P - 1])
    # Anchor frame 0 cannot see streaming frame 2
    assert not bool(mask[0, 2 * P])

    # Frame 10 (win=3 -> local frames {8, 9, 10}; anchor={0,1}; evicted={2..7})
    q = 10 * P
    assert bool(mask[q, 1 * P + P - 1])       # sees anchor patch
    assert bool(mask[q, 8 * P + P - 1])       # sees local window patch
    assert bool(mask[q, 5 * P + (n_s - 1)])   # sees evicted special token
    assert not bool(mask[q, 5 * P + n_s])     # CANNOT see evicted patch token
    assert not bool(mask[q, 11 * P])          # CANNOT see future frame


def test_gct_small_vo_forward_backward_multi_resolution() -> None:
    cfg = GCTSmallVOConfig(
        embed_dim=128,
        num_heads=2,
        depth=2,
        selected_idx=[0, 1],
        gca_grid_hw=(4, 6),
        anchor_frames=2,
        local_window=4,
        camera_trunk_depth=2,
        camera_num_iterations=2,
        teacher_dim=256,
    )
    model = GCTSmallVO(cfg)
    criterion = CompositeVOLoss(VOLossConfig(local_window=4))

    for H, W in [(196, 336), (252, 448)]:
        x = torch.randn(1, 6, 5, H, W)
        out = model(x, run_depth=True)
        assert out["pose9d"].shape == (1, 6, 9)
        assert out["depth"].shape == (1, 6, H // 4, W // 4)
        assert out["student_special_proj"].shape == (1, 6, 6, 256)

        gt_pose = se3_from_t_rot6d(torch.randn(1, 6, 9))
        batch = {
            "pose_c2w_metric": gt_pose,
            "depth_metric": torch.ones(1, 6, H // 4, W // 4),
            "depth_conf": torch.full((1, 6, H // 4, W // 4), 2.5),
            "teacher_special": torch.randn(1, 6, 6, 256),
            "scale_valid": torch.tensor([True]),
        }
        losses = criterion(out, batch)
        losses["loss_total"].backward()
        model.zero_grad()


def test_fixed_ring_kv_cache_and_foldback_sampler() -> None:
    cfg = RingKVConfig(num_layers=2, num_heads=6, head_dim=64)
    assert cfg.total_slots == 5112
    cache = FixedRingKVCache(cfg, device="cpu", dtype=torch.float32)

    for _ in range(25):
        k = torch.randn(1, 6, cfg.tokens_per_frame, 64)
        v = torch.randn(1, 6, cfg.tokens_per_frame, 64)
        for layer in range(cfg.num_layers):
            cache.commit_keyframe(layer, k, v)
        cache.advance_pointers()

    assert cache.anchor_count == 4
    assert cache.traj_ptr == 5  # 25 - (4 anchor + 16 window) = 5 archived keyframes
    assert cache.k_pool.shape == (2, 1, 6, 5112, 64)

    idx = foldback_sample_indices(total_frames=20, seq_len=32, strides=(1, 2, 3))
    assert len(idx) == 32
    assert idx.min() >= 0 and idx.max() < 20


def test_foldback_dataset_shard_smoke(tmp_path) -> None:
    """End-to-end: .npz shard -> manifest -> 5-channel clip with consistent depth/intrinsics."""
    from lingbot_mono_vo.data.dataset import FoldbackSequenceDataset, build_manifest

    S, H, W = 12, 56, 112  # divisible by 14 (patch) and by 4 (depth stride)
    rng = np.random.default_rng(0)
    shard = tmp_path / "seq_000001.npz"
    np.savez_compressed(
        shard,
        images=rng.integers(0, 255, size=(S, H, W, 3), dtype=np.uint8),
        intrinsics=np.tile(np.array([[80.0, 80.0, W / 2, H / 2]], np.float32), (S, 1)),
        pose_c2w_metric=np.tile(np.eye(4, dtype=np.float32), (S, 1, 1)),
        depth_metric=np.full((S, H // 4, W // 4), 2.0, np.float16),
        depth_conf=np.full((S, H // 4, W // 4), 3.0, np.float16),
        teacher_special=rng.normal(size=(S, 6, 8)).astype(np.float16),
        scale_valid=np.array(True),
    )

    build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.0)
    ds = FoldbackSequenceDataset(
        tmp_path / "train_manifest.json", seq_len=6, target_hw=(H, W), is_train=True, seed=0
    )
    ds.set_curriculum(8, (H, W))
    item = ds[0]

    assert item["images_5ch"].shape == (8, 5, H, W)
    assert item["pose_c2w_metric"].shape == (8, 4, 4)
    assert item["depth_metric"].shape == (8, H // 4, W // 4)
    assert item["depth_conf"].shape == (8, H // 4, W // 4)
    assert item["teacher_special"].shape == (8, 6, 8)
    assert bool(item["scale_valid"]) is True
    # Ray map at the principal point must be ~0, RGB must be ImageNet-normalised
    assert abs(float(item["images_5ch"][0, 3, H // 2, W // 2])) < 0.05
    assert item["images_5ch"][:, :3].abs().max() < 8.0


def test_convert_v2_npz_shard_without_teacher_tokens(tmp_path) -> None:
    """A LingBot-Map 2.0 style npz (no teacher tokens) must convert into a usable shard."""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "convert"))
    from convert_v2_npz import convert  # noqa: E402

    H, W, S = 56, 112, 4
    rng = np.random.default_rng(1)
    pose = np.tile(np.eye(4, dtype=np.float32)[:3], (S, 1, 1))  # [S,3,4] c2w
    depth = np.full((S, H, W), 2.0, np.float32) + rng.normal(0, 0.01, (S, H, W)).astype(np.float32)
    conf = np.full((S, H, W), 3.0, np.float32)
    intr = np.tile(np.array([80.0, 80.0, W / 2, H / 2], np.float32), (S, 1))
    images = rng.integers(0, 255, size=(S, H, W, 3), dtype=np.uint8)

    npz_dir = tmp_path / "v2_out"
    npz_dir.mkdir()
    np.savez_compressed(npz_dir / "frame_000.npz", depth=depth, depth_conf=conf, pose=pose, intrinsics=intr, images=images)
    (npz_dir / "manifest.json").write_text(
        json.dumps(
            {
                "keyframe_policy": "Uniform320",
                "keyframe_interval": 3,
                "input_count": S,
                "persistent_raw_ids": list(range(S)),
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "processed" / "seq_000000.npz"
    convert([npz_dir / "frame_000.npz"], None, out, pose_convention="auto")

    with np.load(out) as d:
        assert d["images"].shape == (S, H, W, 3)
        assert d["pose_c2w_metric"].shape == (S, 4, 4)
        assert d["depth_metric"].shape == (S, H // 4, W // 4)
        assert d["depth_conf"].shape == (S, H // 4, W // 4)
        assert "teacher_special" not in d.files  # 2.0 cannot provide it
        meta = json.loads(str(d["teacher_meta_json"].item()))
        assert meta["keyframe_policy"] == "Uniform320"
        assert meta["persistent_count"] == S

    from lingbot_mono_vo.data.dataset import FoldbackSequenceDataset, build_manifest

    build_manifest(out.parent, out_dir=out.parent, val_ratio=0.0)
    ds = FoldbackSequenceDataset(out.parent / "train_manifest.json", seq_len=3, target_hw=(H, W), seed=0)
    item = ds[0]
    assert item["images_5ch"].shape == (3, 5, H, W)
    assert "teacher_special" not in item


def test_prune_step_checkpoints(tmp_path) -> None:
    """keep_last_k must prune only old step_*.pt files."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train" / "run"))
    from train_distill import prune_step_checkpoints  # noqa: E402

    for i in (1, 2, 3, 5):
        (tmp_path / f"step_{i:07d}.pt").write_bytes(b"x")
    (tmp_path / "latest.pt").write_bytes(b"x")
    (tmp_path / "best.pt").write_bytes(b"x")

    removed = prune_step_checkpoints(tmp_path, keep_last_k=2)
    assert {p.name for p in removed} == {"step_0000001.pt", "step_0000002.pt"}
    assert sorted(p.name for p in tmp_path.glob("step_*.pt")) == ["step_0000003.pt", "step_0000005.pt"]
    assert (tmp_path / "latest.pt").exists()
    assert (tmp_path / "best.pt").exists()

    assert prune_step_checkpoints(tmp_path, keep_last_k=0) == []
    assert prune_step_checkpoints(tmp_path, keep_last_k=5) == []


def test_rope_2d_and_video_3d_contracts() -> None:
    """docs/01 §3.3: frame-local 2D RoPE + cross-frame 3D video RoPE."""
    from lingbot_mono_vo.models.rope import (
        FrameRoPE2D,
        VideoRoPE3D,
        apply_rotary,
        frame_rope_positions,
    )

    heads, head_dim, frames, gh, gw, ns = 2, 64, 4, 8, 12, 6
    P = ns + gh * gw

    # --- frame-local 2D: shape, norm preservation, special tokens unrotated ---
    rope2d = FrameRoPE2D()
    q = torch.randn(frames, heads, P, head_dim)
    pos = frame_rope_positions(frames, gh, gw, ns, torch.device("cpu"))
    out = rope2d(q, pos)
    assert out.shape == q.shape
    assert torch.allclose(out.norm(dim=-1), q.norm(dim=-1), atol=1e-4)
    assert torch.allclose(out[:, :, :ns], q[:, :, :ns], atol=1e-6)
    assert not torch.allclose(out[:, :, ns:], q[:, :, ns:], atol=1e-3)

    # --- cross-frame 3D: phase layout + temporal sensitivity ---
    rope3d = VideoRoPE3D(head_dim=head_dim, fhw_dim=(20, 22, 22), max_seq_len=1024)
    freqs = rope3d(frames, gh, gw, ns, torch.device("cpu"))
    assert freqs.shape == (1, 1, frames * P, head_dim // 2)

    x = torch.randn(2, heads, frames * P, head_dim)
    y = apply_rotary(x, freqs)
    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-3)

    same = x[:, :, :P]
    frame0 = apply_rotary(same, freqs[:, :, :P])
    frame1 = apply_rotary(same, freqs[:, :, P : 2 * P])
    assert not torch.allclose(frame0, frame1, atol=1e-3), "temporal phases should differ"


def test_roll_augmentation_is_geometrically_consistent() -> None:
    """doc 03 §3.3-4: image roll, ray map and GT extrinsic must be rotated together."""
    import math

    from lingbot_mono_vo.data.dataset import rotate_clip_in_plane, rotate_poses_in_plane

    H, W = 56, 112
    fx = fy = 80.0
    cx, cy = W / 2.0, H / 2.0
    theta = 5.0

    R = rot6d_to_mat(torch.randn(1, 1, 6))[0, 0]
    t = torch.tensor([0.1, -0.2, 2.0])
    X = torch.tensor([0.3, 0.1, 3.0])

    def project(rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        xc = rot.transpose(0, 1) @ (X - trans)
        return torch.stack([fx * xc[0] / xc[2] + cx, fy * xc[1] / xc[2] + cy])

    u = project(R, t)
    pose = torch.eye(4)
    pose[:3, :3] = R
    pose[:3, 3] = t
    pose2 = rotate_poses_in_plane(pose[None], theta)[0]
    u2 = project(pose2[:3, :3], pose2[:3, 3])

    rad = math.radians(theta)
    c, s = math.cos(rad), math.sin(rad)
    d = u - torch.tensor([cx, cy])
    expected = torch.stack([c * d[0] - s * d[1], s * d[0] + c * d[1]]) + torch.tensor([cx, cy])
    assert torch.allclose(u2, expected, atol=1e-4), f"{u2} != {expected}"

    # Image-space transform must follow the same convention: ray(u') = R2(theta) ray(u).
    ray = build_ray_map(H, W, torch.tensor([[fx, fy, cx, cy]]))  # [1,2,H,W]
    ray_r = rotate_clip_in_plane(ray, theta)
    for du, dv in [(8, 6), (-10, 4), (6, -9)]:
        uu, vv = int(round(cx + du)), int(round(cy + dv))
        px, py = c * du - s * dv, s * du + c * dv
        u2i, v2i = int(round(cx + px)), int(round(cy + py))
        rx, ry = float(ray[0, 0, vv, uu]), float(ray[0, 1, vv, uu])
        expected_ray = torch.tensor([c * rx - s * ry, s * rx + c * ry])
        assert torch.allclose(ray_r[0, :, v2i, u2i], expected_ray, atol=0.02)


def test_dataset_reanchors_poses_to_frame0_and_deterministic_eval(tmp_path) -> None:
    """Every sampled clip must start at identity (0, 0, 0, I) while keeping metric deltas."""
    from lingbot_mono_vo.data.dataset import FoldbackSequenceDataset, build_manifest

    S, H, W = 12, 56, 112
    rng = np.random.default_rng(7)
    # Build poses starting far from the world origin with a 90-deg yaw rotation.
    R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    poses = np.zeros((S, 4, 4), dtype=np.float32)
    for i in range(S):
        poses[i] = np.eye(4, dtype=np.float32)
        poses[i, :3, :3] = R0
        poses[i, :3, 3] = np.array([-47.0 + 0.2 * i, 52.0, 0.9], dtype=np.float32)

    shard = tmp_path / "seq_world.npz"
    np.savez_compressed(
        shard,
        images=rng.integers(0, 255, size=(S, H, W, 3), dtype=np.uint8),
        intrinsics=np.tile(np.array([[80.0, 80.0, W / 2, H / 2]], np.float32), (S, 1)),
        pose_c2w_metric=poses,
        depth_metric=np.full((S, H // 4, W // 4), 2.0, np.float16),
        depth_conf=np.full((S, H // 4, W // 4), 3.0, np.float16),
        scale_valid=np.array(True),
    )
    build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.0)

    ds_train = FoldbackSequenceDataset(
        tmp_path / "train_manifest.json", seq_len=6, target_hw=(H, W), is_train=True, seed=0
    )
    item = ds_train[0]
    assert torch.allclose(item["pose_c2w_metric"][0], torch.eye(4), atol=1e-5)
    # Relative step length (0.2m per frame) must stay metric after re-anchoring.
    step_norms = (item["pose_c2w_metric"][1:, :3, 3] - item["pose_c2w_metric"][:-1, :3, 3]).norm(dim=-1)
    assert float(step_norms.max()) > 0.15

    ds_val = FoldbackSequenceDataset(
        tmp_path / "train_manifest.json", seq_len=6, target_hw=(H, W), is_train=False, seed=42
    )
    a = ds_val[0]["pose_c2w_metric"]
    b = ds_val[0]["pose_c2w_metric"]
    assert torch.allclose(a[0], torch.eye(4), atol=1e-5)
    assert torch.allclose(a, b, atol=1e-6)


def test_depth_loss_far_clip_and_cosine_lr_schedule() -> None:
    """Far depths > max_depth_m must be masked out and cosine warmup schedule must decay smoothly."""
    import sys
    from pathlib import Path

    criterion = CompositeVOLoss(VOLossConfig(max_depth_m=50.0, use_log_depth=True))
    depth_pred = torch.full((1, 2, 8, 8), 2.0, requires_grad=True)
    depth_gt = torch.full((1, 2, 8, 8), 2.0)
    depth_gt[:, :, :, 4:] = 199.9  # far sky/background > 50m -> must be ignored
    conf = torch.full((1, 2, 8, 8), 3.0)
    loss = criterion._conf_depth_loss(depth_pred, depth_gt, conf)
    assert float(loss.item()) < 1e-5  # near region matches exactly; far region ignored
    loss.backward()
    assert torch.isfinite(depth_pred.grad).all()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train" / "run"))
    from train_distill import cosine_warmup_lr_scale  # noqa: E402

    assert abs(cosine_warmup_lr_scale(1, 1000, 100, 0.01) - 0.01) < 1e-6
    assert abs(cosine_warmup_lr_scale(100, 1000, 100, 0.01) - 1.0) < 1e-6
    mid = cosine_warmup_lr_scale(550, 1000, 100, 0.01)
    assert 0.45 < mid < 0.55
    assert abs(cosine_warmup_lr_scale(1000, 1000, 100, 0.01) - 0.01) < 1e-6



