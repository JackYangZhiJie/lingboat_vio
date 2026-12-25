"""Regression tests for model-side throughput optimizations."""

from __future__ import annotations

import pytest
import torch

from lingbot_mono_vo.models.dinov2_vits import Attention


def test_dinov2_attention_sdpa_matches_manual_reference() -> None:
    torch.manual_seed(0)
    attn = Attention(dim=128, num_heads=2)
    x = torch.randn(2, 17, 128)
    out = attn(x)

    b, n, c = x.shape
    qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    scores = (q @ k.transpose(-2, -1)) * attn.scale
    probs = scores.softmax(dim=-1)
    ref = attn.proj((probs @ v).transpose(1, 2).reshape(b, n, c))
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)


def test_flex_block_mask_cache_reuses_identical_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    flex_attention = pytest.importorskip("torch.nn.attention.flex_attention")
    import lingbot_mono_vo.models.gca_mask as gm

    calls = {"n": 0}
    sentinel = object()

    def fake_create_block_mask(*args, **kwargs):
        calls["n"] += 1
        return sentinel

    monkeypatch.setattr(flex_attention, "create_block_mask", fake_create_block_mask)
    gm.clear_flex_mask_cache()
    try:
        m1 = gm.build_gca_flex_block_mask(4, 16, num_anchor=2, local_window=3, num_special=2, device="cpu")
        m2 = gm.build_gca_flex_block_mask(4, 16, num_anchor=2, local_window=3, num_special=2, device="cpu")
        m3 = gm.build_gca_flex_block_mask(4, 16, num_anchor=2, local_window=4, num_special=2, device="cpu")
        assert m1 is sentinel and m2 is sentinel and m3 is sentinel
        assert calls["n"] == 2  # same args reused; different local_window rebuilds
    finally:
        gm.clear_flex_mask_cache()


def test_rope_cache_does_not_change_model_outputs() -> None:
    from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig

    cfg = GCTSmallVOConfig(
        embed_dim=128,
        num_heads=2,
        depth=1,
        gca_grid_hw=(4, 6),
        anchor_frames=2,
        local_window=4,
        selected_idx=[0],
        camera_trunk_depth=1,
        camera_num_iterations=1,
        enable_highfreq_bypass=False,
        enable_depth_head=False,
        enable_distill_projector=False,
        use_flex_attention=False,
        use_gradient_checkpoint=False,
        enable_frame_rope=True,
        enable_video_rope=True,
        rope_max_frames=64,
    )
    model = GCTSmallVO(cfg).eval()
    x = torch.randn(2, 3, 5, 56, 84)
    with torch.no_grad():
        first = model(x, local_window=4, run_depth=False)["pose9d"]
        second = model(x, local_window=4, run_depth=False)["pose9d"]
    assert torch.allclose(first, second, atol=1e-6)
