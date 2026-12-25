"""Regression: camera-head streaming with a past KV and a multi-frame batch."""

from __future__ import annotations

import torch

from lingbot_mono_vo.models.gct_small_vo import CameraCausalHeadSmall


def test_camera_head_multi_frame_batch_with_past_kv() -> None:
    """A 3-frame flush after a 2-frame prefix must not double-pad the mask."""
    torch.manual_seed(0)
    head = CameraCausalHeadSmall(dim_in=64, trunk_depth=1, num_heads=4)
    head.eval()

    with torch.no_grad():
        first, past = head(torch.randn(1, 2, 64), return_kv=True)
        second, _ = head(torch.randn(1, 3, 64), past_kv=past, return_kv=True)

    assert isinstance(first, list) and isinstance(second, list)
    assert first[-1].shape == (1, 2, 9)
    assert second[-1].shape == (1, 3, 9)
