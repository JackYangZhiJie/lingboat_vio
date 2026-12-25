"""Geometric Context Attention (GCA) 3-tier structured causal mask for training.

Implements Figure 3(d) from LingBot-Map:
  - Anchor frames [0, num_anchor): full bidirectional attention among themselves.
  - Streaming frame f >= num_anchor attends to:
      1. Anchor context: all tokens of frames [0, num_anchor)
      2. Local pose-reference window: all tokens of frames [max(0, f - local_window + 1), f]
      3. Trajectory memory: ONLY the first `num_special` tokens of intermediate frames
         [num_anchor, f - local_window + 1)
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch

# create_block_mask is expensive (it evaluates mask_mod over block corners) and the
# trainer samples local_window every step, so without a cache the same few masks are
# rebuilt hundreds of times.  PyTorch's FlexAttention guidance explicitly recommends
# caching BlockMasks; changing sparsity does not require recompiling the kernel.
_FLEX_MASK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_FLEX_MASK_CACHE_MAX = 64


def clear_flex_mask_cache() -> None:
    _FLEX_MASK_CACHE.clear()


def build_gca_dense_mask(
    num_frames: int,
    tokens_per_frame: int,
    num_anchor: int = 4,
    local_window: int = 16,
    num_special: int = 6,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build boolean attention mask [S*P, S*P] where True means allowed to attend.

    Suitable for PyTorch SDPA (`attn_mask`) and unit testing on small/medium sequences.
    """
    total = num_frames * tokens_per_frame
    idx = torch.arange(total, device=device)
    frame_id = idx // tokens_per_frame
    token_id = idx % tokens_per_frame

    q_f = frame_id[:, None]  # [L, 1]
    k_f = frame_id[None, :]  # [1, L]
    k_tok = token_id[None, :]  # [1, L]

    # 1. Anchor frames attend bidirectionally to each other
    in_anchor_q = q_f < num_anchor
    in_anchor_k = k_f < num_anchor
    anchor_bidir = in_anchor_q & in_anchor_k

    # 2. Causal streaming frames (f >= num_anchor)
    is_causal = k_f <= q_f
    in_local_win = (q_f - k_f) < local_window
    is_special_k = k_tok < num_special

    streaming_ok = (~in_anchor_q) & is_causal & (in_anchor_k | in_local_win | is_special_k)
    return anchor_bidir | streaming_ok


def build_gca_flex_block_mask(
    num_frames: int,
    tokens_per_frame: int,
    num_anchor: int = 4,
    local_window: int = 16,
    num_special: int = 6,
    device: torch.device | str = "cuda",
):
    """Build PyTorch FlexAttention BlockMask for memory-efficient 128-frame training on 16GB GPUs.

    Requires PyTorch >= 2.5 with `torch.nn.attention.flex_attention`.
    """
    key = (num_frames, tokens_per_frame, num_anchor, local_window, num_special, str(device))
    cached = _FLEX_MASK_CACHE.get(key)
    if cached is not None:
        _FLEX_MASK_CACHE.move_to_end(key)
        return cached
    from torch.nn.attention.flex_attention import create_block_mask

    P = tokens_per_frame
    total = num_frames * P

    def gca_mask_mod(b, h, q_idx, kv_idx):
        q_f = q_idx // P
        k_f = kv_idx // P
        k_tok = kv_idx % P

        in_anchor_q = q_f < num_anchor
        in_anchor_k = k_f < num_anchor
        anchor_bidir = in_anchor_q & in_anchor_k

        is_causal = k_f <= q_f
        in_local_win = (q_f - k_f) < local_window
        is_special_k = k_tok < num_special
        streaming_ok = (~in_anchor_q) & is_causal & (in_anchor_k | in_local_win | is_special_k)
        return anchor_bidir | streaming_ok

    mask = create_block_mask(
        gca_mask_mod,
        B=None,
        H=None,
        Q_LEN=total,
        KV_LEN=total,
        device=device,
    )
    _FLEX_MASK_CACHE[key] = mask
    while len(_FLEX_MASK_CACHE) > _FLEX_MASK_CACHE_MAX:
        _FLEX_MASK_CACHE.popitem(last=False)
    return mask
