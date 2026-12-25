"""Fixed-capacity 3-tier Ring-Buffer KV Cache for static-shape TensorRT / OpenVINO deployment.

Memory layout (constant 5,112 slots per layer -> ~45 MB total in FP16 for 8 layers, 6 heads, D=64):
  - [0    : 408 ) : 4 Anchor frames * 102 tokens (never evicted)
  - [408  : 2040) : 16 Local Window keyframes * 102 tokens (FIFO ring buffer)
  - [2040 : 5112) : 512 Trajectory Memory keyframes * 6 special tokens (FIFO ring buffer)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RingKVConfig:
    num_layers: int = 8
    num_heads: int = 6
    head_dim: int = 64
    tokens_per_frame: int = 102
    num_special_tokens: int = 6
    anchor_frames: int = 4
    local_window: int = 16
    traj_memory: int = 512

    @property
    def anchor_slots(self) -> int:
        return self.anchor_frames * self.tokens_per_frame

    @property
    def window_slots(self) -> int:
        return self.local_window * self.tokens_per_frame

    @property
    def traj_slots(self) -> int:
        return self.traj_memory * self.num_special_tokens

    @property
    def total_slots(self) -> int:
        return self.anchor_slots + self.window_slots + self.traj_slots


class FixedRingKVCache:
    """Static-shape KV cache pool compatible with CUDA Graph, TensorRT, and OpenVINO."""

    def __init__(
        self,
        cfg: RingKVConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (cfg.num_layers, 1, cfg.num_heads, cfg.total_slots, cfg.head_dim)
        self.k_pool = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_pool = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.valid_mask = torch.zeros((cfg.total_slots,), device=self.device, dtype=torch.bool)

        self.anchor_count = 0
        self.win_ptr = 0
        self.traj_ptr = 0
        self.total_keyframes = 0

    def reset(self) -> None:
        self.k_pool.zero_()
        self.v_pool.zero_()
        self.valid_mask.zero_()
        self.anchor_count = 0
        self.win_ptr = 0
        self.traj_ptr = 0
        self.total_keyframes = 0

    def commit_keyframe(self, layer_idx: int, k_frame: torch.Tensor, v_frame: torch.Tensor) -> None:
        """Write one keyframe's KV [1, H, P, D] into the fixed ring buffer.

        Call for layer_idx = 0..num_layers-1, then call `advance_pointers()` once per keyframe.
        """
        P = self.cfg.tokens_per_frame
        S_tok = self.cfg.num_special_tokens

        if self.anchor_count < self.cfg.anchor_frames:
            start = self.anchor_count * P
            self.k_pool[layer_idx, :, :, start : start + P, :] = k_frame
            self.v_pool[layer_idx, :, :, start : start + P, :] = v_frame
            return

        # 1. Write full tokens into local window ring buffer.
        #    Note: valid_mask is only updated in advance_pointers() AFTER all layers
        #    commit, so layers 1..L-1 see the same pre-commit occupancy as layer 0.
        win_start = self.cfg.anchor_slots + self.win_ptr * P
        if self.valid_mask[win_start]:
            traj_start = self.cfg.anchor_slots + self.cfg.window_slots + self.traj_ptr * S_tok
            self.k_pool[layer_idx, :, :, traj_start : traj_start + S_tok, :] = self.k_pool[
                layer_idx, :, :, win_start : win_start + S_tok, :
            ]
            self.v_pool[layer_idx, :, :, traj_start : traj_start + S_tok, :] = self.v_pool[
                layer_idx, :, :, win_start : win_start + S_tok, :
            ]

        self.k_pool[layer_idx, :, :, win_start : win_start + P, :] = k_frame
        self.v_pool[layer_idx, :, :, win_start : win_start + P, :] = v_frame

    def advance_pointers(self) -> None:
        """Commit valid_mask and advance ring pointers after all layers finish."""
        P = self.cfg.tokens_per_frame
        S_tok = self.cfg.num_special_tokens
        if self.anchor_count < self.cfg.anchor_frames:
            start = self.anchor_count * P
            self.valid_mask[start : start + P] = True
            self.anchor_count += 1
        else:
            win_start = self.cfg.anchor_slots + self.win_ptr * P
            if self.valid_mask[win_start]:
                traj_start = self.cfg.anchor_slots + self.cfg.window_slots + self.traj_ptr * S_tok
                self.valid_mask[traj_start : traj_start + S_tok] = True
                self.traj_ptr = (self.traj_ptr + 1) % self.cfg.traj_memory
            self.valid_mask[win_start : win_start + P] = True
            self.win_ptr = (self.win_ptr + 1) % self.cfg.local_window
        self.total_keyframes += 1
