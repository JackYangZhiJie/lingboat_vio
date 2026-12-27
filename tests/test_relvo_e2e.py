"""Unit & contract tests for RelVO-E2E (pure end-to-end relative monocular metric VO)."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from lingbot_mono_vo.data.dataset import (
    FoldbackSequenceDataset,
    build_manifest,
    warp_frame_pure_rotation_np,
)
from lingbot_mono_vo.geometry.ray_map import build_ray_map
from lingbot_mono_vo.geometry.rotation6d import (
    compose_relative_se3,
    geodesic_rotation_error,
    homography_warp_by_ray,
    se3_from_t_so3,
    so3_exp,
    so3_log,
)
from lingbot_mono_vo.losses.relvo_loss import RelVOCompositeLoss, RelVOLossConfig
from lingbot_mono_vo.models.relvo_e2e import RelVOConfig, RelVOE2E
from lingbot_mono_vo.runtime.streaming_vo import StreamingConfig, StreamingVO

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_so3_exp_log_roundtrip_and_zero_gradient_stability() -> None:
    # Include exact zero, micro-angles (Taylor regime), moderate, and large rotations
    omegas = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1e-8, -2e-8, 5e-9],
            [1e-4, -2e-4, 3e-4],
            [0.05, -0.18, 0.03],
            [-0.4, 1.2, 0.3],
            [0.8, -1.7, 0.6],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    R = so3_exp(omegas)
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(torch.matmul(R, R.transpose(-1, -2)), eye, atol=1e-5)
    assert torch.allclose(torch.det(R), torch.ones(len(omegas)), atol=1e-5)

    recovered = so3_log(R)
    assert torch.allclose(recovered, omegas.detach(), atol=1e-5)

    # Autograd check right at omega = 0 (must NOT produce NaN!)
    loss = R.sum() + recovered.pow(2).sum()
    loss.backward()
    assert omegas.grad is not None
    assert torch.isfinite(omegas.grad).all()


def test_homography_derotation_cancels_pure_rotation_flow() -> None:
    """Right camera turn (+yaw around +y) shifts scene left; derotation with dR^T restores it."""
    H, W = 32, 56
    intr = torch.tensor([[32.0, 32.0, 28.0, 16.0]], dtype=torch.float32)
    ray = build_ray_map(H, W, intr)  # [1, 2, H, W]

    # Build a smooth Gaussian landmark in frame t-1 at rx = +tan(8 deg), ry = 0
    yaw_rad = math.radians(8.0)
    target_rx = math.tan(yaw_rad)
    feat_prev = torch.exp(-((ray[:, 0:1] - target_rx) ** 2 + ray[:, 1:2] ** 2) / (2 * 0.08**2))

    # Identity warp must be exact (< 1e-6)
    id_warp = homography_warp_by_ray(feat_prev, ray, torch.eye(3).unsqueeze(0))
    assert float((id_warp - feat_prev).abs().max()) < 1e-6

    # Camera t turns right by +8 deg -> dR = R_y(+8 deg). Frame t sees that landmark at its centre!
    dR = so3_exp(torch.tensor([[0.0, yaw_rad, 0.0]], dtype=torch.float32))
    feat_curr = homography_warp_by_ray(feat_prev, ray, dR)  # simulate frame t: r_{t-1} = dR @ r_t
    # Peak in frame t should now sit near optical centre (row 16, col 28)
    peak_curr = int(feat_curr[0, 0, 16].argmax().item())
    assert abs(peak_curr - 28) <= 1

    # Stage-2 derotation inside RelVO-E2E warps F_curr with dR^T back into frame t-1
    feat_curr_derot = homography_warp_by_ray(feat_curr, ray, dR.transpose(-1, -2))
    # Interior region must match feat_prev closely (rotational flow cancelled!)
    interior_err = (feat_curr_derot[:, :, 4:-4, 6:-6] - feat_prev[:, :, 4:-4, 6:-6]).abs().mean()
    assert float(interior_err) < 5e-3


def test_warp_frame_pure_rotation_np_z_foreshortening() -> None:
    H, W = 128, 128
    img = np.full((H, W, 3), 120, dtype=np.uint8)
    depth = np.full((H // 4, W // 4), 10.0, dtype=np.float32)  # fronto-parallel wall Z = 10 m
    conf = np.full((H // 4, W // 4), 3.0, dtype=np.float32)
    intr = (64.0, 64.0, 64.0, 64.0)

    yaw = math.radians(12.0)
    R_aug = np.array(
        [[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]],
        dtype=np.float64,
    )
    _, d_w, c_w, intr_d = warp_frame_pure_rotation_np(img, depth, conf, intr, R_aug, zoom=1.15)
    assert abs(intr_d[0] - 64.0 * 1.15) < 1e-5
    # At the new optical centre (rx'=0, ry'=0), q_z = cos(yaw), so Z' = 10.0 / cos(12 deg)
    expected_center_z = 10.0 / math.cos(yaw)
    cy_d, cx_d = H // 8, W // 8
    assert abs(float(d_w[cy_d, cx_d]) - expected_center_z) < 1e-2
    assert float(c_w[cy_d, cx_d]) == 3.0


def test_relvo_e2e_forward_backward_and_stream_equivalence() -> None:
    torch.manual_seed(7)
    cfg = RelVOConfig(
        stem_channels=(24, 48, 64),
        corr_dim=32,
        ctx_dim=32,
        corr_radius_coarse=2,
        corr_radius_fine=1,
        scale_backbone="cnn_lite",
        embed_dim=128,
        scale_grid_hw=(4, 6),
        motion_dim=128,
        temporal_depth=2,
        temporal_heads=4,
        temporal_window=4,
        depth_features=32,
    )
    model = RelVOE2E(cfg)
    # Perturb coarse_rot_head slightly from zero so Stage-2 derotation warp is non-identity too
    with torch.no_grad():
        model.coarse_rot_head[-1].weight.normal_(0.0, 0.01)
        model.rot_head[-1].weight.normal_(0.0, 0.01)
        model.trans_out[-1].weight.normal_(0.0, 0.01)

    criterion = RelVOCompositeLoss(RelVOLossConfig(horizons=[1, 2, 4]))

    # 1) Multi-resolution forward + backward gradient flow check
    for H, W in [(196, 336), (252, 448)]:
        x = torch.randn(2, 6, 5, H, W)
        # Ensure channels 3:5 are valid monotonic pinhole ray maps
        intr = torch.tensor([[200.0, 200.0, W / 2.0, H / 2.0]], dtype=torch.float32)
        ray = build_ray_map(H, W, intr)[0]
        x[:, :, 3:5] = ray.unsqueeze(0).unsqueeze(0)

        out = model(x, run_depth=True)
        assert out["delta_T"].shape == (2, 5, 4, 4)
        assert out["T_pred"].shape == (2, 6, 4, 4)
        assert out["pose9d"].shape == (2, 6, 9)
        assert out["depth"].shape == (2, 6, H // 4, W // 4)

        dT_gt = se3_from_t_so3(torch.randn(2, 5, 3) * 0.1, torch.randn(2, 5, 3) * 0.05)
        T_gt = compose_relative_se3(dT_gt)
        batch = {
            "pose_c2w_metric": T_gt,
            "depth_metric": torch.full((2, 6, H // 4, W // 4), 3.0),
            "depth_conf": torch.full((2, 6, H // 4, W // 4), 2.5),
            "scale_valid": torch.tensor([True, True]),
        }
        losses = criterion(out, batch)
        assert torch.isfinite(losses["loss_total"])
        assert float(losses["loss_rot_deg"]) > 0.0
        losses["loss_total"].backward()

        # Verify key modules received finite non-zero gradients
        for mod_name, param in [
            ("motion_stem", next(model.motion_stem.parameters())),
            ("coarse_rot_head", model.coarse_rot_head[-1].weight),
            ("fine_encoder", next(model.fine_encoder.parameters())),
            ("rot_head", model.rot_head[-1].weight),
            ("trans_out", model.trans_out[-1].weight),
            ("backbone", next(model.backbone.parameters())),
        ]:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"bad grad in {mod_name}"
        model.zero_grad(set_to_none=True)

    # 2) Exact batch forward() vs O(1) StreamingVO equivalence across > 3x temporal_window
    model.eval()
    S = 14  # > 3 * temporal_window (4), exercising FIFO KV ring eviction
    H, W = 196, 336
    clip = torch.randn(1, S, 5, H, W)
    ray = build_ray_map(H, W, torch.tensor([[180.0, 180.0, W / 2.0, H / 2.0]]))[0]
    clip[:, :, 3:5] = ray.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        batch_out = model(clip, run_depth=False)
        T_batch = batch_out["T_pred"][0].cpu().numpy()

    vo = StreamingVO(
        model,
        StreamingConfig(mode="incremental", hw=(H, W), use_bf16=False, run_depth=False),
        device="cpu",
    )
    for t in range(S):
        emitted = vo.push_encoded(clip[0, t])
        assert emitted == 1
    assert vo.flush() == 0
    assert vo.segments == 1
    T_stream = vo.poses

    assert T_stream.shape == (S, 4, 4)
    max_diff = float(np.max(np.abs(T_batch - T_stream)))
    assert max_diff < 1e-4, f"StreamingVO drifted from batch forward: max_diff={max_diff}"


def test_dataset_pure_rotation_and_virtual_rotation_augmentations(tmp_path: Path) -> None:
    S, H, W = 16, 112, 112
    rng = np.random.default_rng(42)
    poses = np.tile(np.eye(4, dtype=np.float32), (S, 1, 1))
    for i in range(1, S):
        poses[i, :3, 3] = [0.0, 0.0, 0.2 * i]

    shard = tmp_path / "tg_mock_p1.npz"
    np.savez_compressed(
        shard,
        images=rng.integers(10, 240, size=(S, H, W, 3), dtype=np.uint8),
        intrinsics=np.tile(np.array([[60.0, 60.0, W / 2.0, H / 2.0]], np.float32), (S, 1)),
        pose_c2w_metric=poses,
        depth_metric=np.full((S, H // 4, W // 4), 4.0, np.float16),
        depth_conf=np.full((S, H // 4, W // 4), 3.0, np.float16),
        scale_valid=np.array(True),
    )
    build_manifest(tmp_path, out_dir=tmp_path, val_ratio=0.0)

    # Mode A: 100% pure in-place quadruped spin -> translations must be identically 0!
    ds_spin = FoldbackSequenceDataset(
        tmp_path / "train_manifest.json",
        seq_len=8,
        target_hw=(56, 112),
        is_train=True,
        augment_cfg={"pure_rot_prob": 1.0, "inplane_roll_deg": 0.0},
        seed=123,
    )
    item_spin = ds_spin[0]
    p_spin = item_spin["pose_c2w_metric"]
    assert float(p_spin[:, :3, 3].abs().max()) < 1e-6
    rot_angles = geodesic_rotation_error(p_spin[:-1, :3, :3], p_spin[1:, :3, :3])
    assert float(rot_angles.max()) > math.radians(1.0)  # genuinely spinning!

    # Mode B: 100% virtual rotation on moving sequence -> non-zero translation AND added rotation!
    ds_virt = FoldbackSequenceDataset(
        tmp_path / "train_manifest.json",
        seq_len=8,
        target_hw=(56, 112),
        strides=(1,),
        is_train=True,
        augment_cfg={"pure_rot_prob": 0.0, "virtual_rot_aug_prob": 1.0, "hard_turn_prob": 1.0},
        seed=456,
    )
    item_virt = ds_virt[0]
    p_virt = item_virt["pose_c2w_metric"]
    assert float(p_virt[-1, :3, 3].norm()) > 0.1
    assert float(geodesic_rotation_error(p_virt[0, :3, :3], p_virt[-1, :3, :3])) > math.radians(1.0)


def test_relvo_configs_trainer_dispatch_and_colab_notebook() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "train" / "run"))
    import train_distill as td  # noqa: E402

    m_cfg = copy.deepcopy(
        yaml.safe_load((REPO_ROOT / "configs" / "model_relvo_e2e.yaml").read_text(encoding="utf-8"))
    )
    t_cfg = yaml.safe_load((REPO_ROOT / "configs" / "train_relvo_a100.yaml").read_text(encoding="utf-8"))
    # Use cnn_lite in unit test so offline CI without the 88 MB DINOv2 file still passes
    m_cfg["model"]["backbone"]["scale_backbone"] = "cnn_lite"
    m_cfg["model"]["backbone"]["pretrained_path"] = None

    model = td.build_model_from_yaml(m_cfg, t_cfg)
    criterion = td.build_loss_from_yaml(m_cfg, t_cfg)
    assert isinstance(model, RelVOE2E)
    assert isinstance(criterion, RelVOCompositeLoss)

    # Pose-only validation selection & balanced resolution check
    assert td.resolve_best_val_metric(m_cfg, t_cfg) == "pose"
    assert td.resolve_val_hw(m_cfg, t_cfg, [(196, 336), (252, 448), (280, 504)]) == (252, 448)
    fake_metrics = {"loss_total": 0.2503, "loss_abs_pose": 0.0197, "loss_rel_pose": 0.0961, "loss_depth": 0.3362}
    assert abs(td.compute_val_selection_score(fake_metrics, "pose") - (0.0197 + 0.0961)) < 1e-6
    assert abs(td.compute_val_selection_score(fake_metrics, "total") - 0.2503) < 1e-6

    # Backwards-compatibility: v1 GCTSmallVO still defaults to 'total' and first bucket
    v1_m_cfg = {"model": {"name": "gct_small_vo"}}
    v1_t_cfg = {"checkpointing": {}}
    assert td.resolve_best_val_metric(v1_m_cfg, v1_t_cfg) == "total"
    assert td.resolve_val_hw(v1_m_cfg, v1_t_cfg, [(196, 336), (252, 448)]) == (196, 336)

    # colab_configure auto-boosts L4/A100 Stage 2 throughput for RelVO-E2E (4x2 eff=8, chunk>=96)
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "ops" / "deploy"))
    import colab_configure as cc  # noqa: E402

    l4_prof = cc.detect_hardware(mock_gpu="NVIDIA L4", mock_vram_gb=22.5, mock_cc="8.9", mock_ram_gb=53.0)
    l4_relvo_cfg, _ = cc.build_colab_config(t_cfg, l4_prof)
    assert l4_relvo_cfg["curriculum"]["stage2"]["batch_size"] == 4
    assert l4_relvo_cfg["curriculum"]["stage2"]["grad_accum_steps"] == 2
    assert l4_relvo_cfg["curriculum"]["stage2"]["backbone_frame_chunk_size"] == 96
    assert l4_relvo_cfg["checkpointing"]["best_metric"] == "pose"

    nb_path = REPO_ROOT / "notebooks" / "colab_train_relvo_e2e.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
    assert "configs/model_relvo_e2e.yaml" in code_text
    assert "configs/train_relvo_a100.yaml" in code_text
    assert "best_val_metric" in code_text
    assert '--curve "GT=' in code_text
