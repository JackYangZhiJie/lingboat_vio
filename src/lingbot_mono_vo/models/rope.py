"""Positional encodings for GCT-Small-VO: frame-local 2D RoPE + cross-frame 3D video RoPE.

Design reference
----------------
`docs/01_architecture_design.md` §3.3 specifies: keep ``head_dim = 64`` so the 3D
video RoPE can use the ``fhw_dim = [20, 22, 22]`` frequency split. LingBot-Map v1's
``lingbot_map/layers/rope.py`` (the file the design assumed we could reuse) is
retired, but the LingBot-Map 2.0 reference implementation
(``lingbot_map2/layers/rope.py``) still carries the same contract:

  * frame-local attention : 2D rotary, ``base = 100``, patch centres normalised by
    ``max(H, W)``, special tokens at ``(0, 0)`` left unrotated;
  * cross-frame attention : 3D rotary ``(frame, grid_h, grid_w)`` with
    ``attention_head_dim = 64``, ``fhw_dim = [20, 22, 22]``, ``theta = 10000`` and
    ``spatial_normalize_coords = "max"``.

This module re-implements that scheme here (no code copied from the CC BY-NC 4.0
2.0 tree) so the student carries the geometry the design asks for and stays
distribution-compatible with the teacher.

Both encoders are parameter-free and exportable (pure tensor math).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def _inv_freq(dim: int, theta: float, device: torch.device) -> torch.Tensor:
    """``theta ** (-2k/dim)`` for k in [0, dim/2) in float32 (ONNX/TensorRT-friendly)."""
    return 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device)[: dim // 2] / dim)
    )


def _angles(pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Outer product of positions ``[L]`` with inverse frequencies -> real angles ``[L, dim/2]``."""
    return torch.outer(pos.to(torch.float32), inv_freq.to(torch.float32))


def apply_rotary(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate paired Q/K channels using pure real cos/sin math (ONNX-exportable).

    ``x`` has shape ``[B, H, L, D]`` and ``freqs`` has shape ``[..., L, D/2]`` holding
    real rotation angles (radians). Also supports legacy complex phase tensors if passed.
    """
    if freqs.is_complex():
        f = freqs.to(device=x.device)
        cos, sin = f.real.float(), f.imag.float()
    else:
        f = freqs.to(device=x.device, dtype=torch.float32)
        cos, sin = torch.cos(f), torch.sin(f)
    xr = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
    return out.flatten(-2, -1).to(x.dtype)


class FrameRoPE2D(nn.Module):
    """Frame-local 2D rotary embedding (DINOv3-style axial RoPE).

    ``positions`` is ``[..., L, 2]`` holding ``(row, col)`` indices where ``1`` is the
    first patch; tokens at ``(0, 0)`` (camera / register / scale tokens) are not rotated.
    Coordinates are normalised by ``max(H, W)`` so the same weights behave consistently
    across the multi-resolution buckets.
    """

    def __init__(self, base: float = 100.0) -> None:
        super().__init__()
        self.base = float(base)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        dim = x.size(-1)
        if dim % 4:
            raise ValueError(f"2D RoPE needs head_dim % 4 == 0, got {dim}")
        if positions.shape[-1] != 2:
            raise ValueError(f"positions must end with 2 coords, got {tuple(positions.shape)}")

        is_patch = (positions > 0).all(dim=-1)  # [..., L]
        max_hw = positions.amax(dim=(-2, -1)).clamp(min=1).to(torch.float32)
        coords = 2.0 * (positions.to(torch.float32) - 0.5) / max_hw[..., None, None] - 1.0

        periods = self.base ** (
            2 * torch.arange(dim // 4, device=x.device, dtype=torch.float32) / (dim // 2)
        )
        angles = (2 * math.pi * coords[..., None] / periods).flatten(-2).tile(2)  # [..., L, dim]
        cos = torch.where(is_patch[..., None], angles.cos(), torch.ones_like(angles))
        sin = torch.where(is_patch[..., None], angles.sin(), torch.zeros_like(angles))
        cos = cos.unsqueeze(-3)
        sin = sin.unsqueeze(-3)

        x1, x2 = x.float().chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (x.float() * cos + rotated * sin).to(x.dtype)


class VideoRoPE3D(nn.Module):
    """Cross-frame 3D rotary embedding over ``(frame, grid_h, grid_w)``."""

    def __init__(
        self,
        head_dim: int = 64,
        fhw_dim: Tuple[int, int, int] = (20, 22, 22),
        max_seq_len: int = 1024,
        theta: float = 10000.0,
        normalize_spatial: str = "max",
        complex_dtype: torch.dtype = torch.complex64,
    ) -> None:
        super().__init__()
        if sum(fhw_dim) != head_dim:
            raise ValueError(f"sum(fhw_dim)={sum(fhw_dim)} must equal head_dim={head_dim}")
        if normalize_spatial not in ("none", "max"):
            raise ValueError("normalize_spatial must be 'none' or 'max'")

        self.fhw_dim = tuple(int(v) for v in fhw_dim)
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        self.normalize_spatial = normalize_spatial
        self.max_seq_len = int(max_seq_len)

        axis_freqs = []
        for d in self.fhw_dim:
            axis_freqs.append(_inv_freq(d, self.theta, torch.device("cpu")))
        # Registered as plain tensors (no grad); moved to device on use.
        self.register_buffer("inv_t", axis_freqs[0], persistent=False)
        self.register_buffer("inv_h", axis_freqs[1], persistent=False)
        self.register_buffer("inv_w", axis_freqs[2], persistent=False)
        self.complex_dtype = complex_dtype

    @torch.no_grad()
    def forward(
        self,
        frames: int,
        grid_h: int,
        grid_w: int,
        num_special: int,
        device: torch.device,
        f_start: int = 0,
    ) -> torch.Tensor:
        """Real angles ``[1, 1, frames * (num_special + grid_h * grid_w), head_dim/2]`` (float32)."""
        t_dim, h_dim, w_dim = self.fhw_dim
        f_end = f_start + frames
        if max(f_end, max(grid_h, grid_w) + num_special) > self.max_seq_len:
            raise RuntimeError(
                f"VideoRoPE3D: position exceeds max_seq_len={self.max_seq_len} "
                f"(frames={frames}, grid={grid_h}x{grid_w}, special={num_special})"
            )

        t_idx = torch.arange(f_start, f_end, device=device, dtype=torch.float32)
        freqs_t = _angles(t_idx, self.inv_t.to(device))  # [F, t_dim/2]

        if self.normalize_spatial == "max":
            hh = torch.arange(grid_h, device=device, dtype=torch.float32)
            ww = torch.arange(grid_w, device=device, dtype=torch.float32)
            hh = 2.0 * (hh + 0.5) / max(grid_h, grid_w) - 1.0
            ww = 2.0 * (ww + 0.5) / max(grid_h, grid_w) - 1.0
        else:
            hh = torch.arange(grid_h, device=device, dtype=torch.float32) + num_special
            ww = torch.arange(grid_w, device=device, dtype=torch.float32) + num_special

        freq_h_patch = _angles(hh, self.inv_h.to(device))  # [gh, h_dim/2]
        freq_w_patch = _angles(ww, self.inv_w.to(device))  # [gw, w_dim/2]

        # Special tokens keep indexed positions 0..num_special-1 on every axis except time.
        spec_idx = torch.arange(num_special, device=device, dtype=torch.float32)
        freq_h_spec = _angles(spec_idx, self.inv_h.to(device))[:num_special]
        freq_w_spec = _angles(spec_idx, self.inv_w.to(device))[:num_special]

        freq_spec = torch.cat(
            [
                freqs_t.reshape(frames, 1, -1).expand(frames, num_special, -1),
                freq_h_spec.reshape(1, num_special, -1).expand(frames, num_special, -1),
                freq_w_spec.reshape(1, num_special, -1).expand(frames, num_special, -1),
            ],
            dim=-1,
        )  # [F, ns, dim/2]

        freq_patch = torch.cat(
            [
                freqs_t.reshape(frames, 1, 1, -1).expand(frames, grid_h, grid_w, -1),
                freq_h_patch.reshape(1, grid_h, 1, -1).expand(frames, grid_h, grid_w, -1),
                freq_w_patch.reshape(1, 1, grid_w, -1).expand(frames, grid_h, grid_w, -1),
            ],
            dim=-1,
        ).reshape(frames, grid_h * grid_w, -1)

        return torch.cat([freq_spec, freq_patch], dim=1).reshape(1, 1, -1, self.head_dim // 2)


def frame_rope_positions(
    frames: int,
    grid_h: int,
    grid_w: int,
    num_special: int,
    device: torch.device,
) -> torch.Tensor:
    """Build ``[frames, num_special + gh*gw, 2]`` (row, col) positions; specials at (0, 0)."""
    rows = torch.arange(grid_h, device=device)
    cols = torch.arange(grid_w, device=device)
    grid = torch.stack(torch.meshgrid(rows, cols, indexing="ij"), dim=-1).reshape(-1, 2)
    grid = grid + 1  # 1-based patch centres
    pos = torch.zeros(frames, num_special + grid_h * grid_w, 2, dtype=torch.long, device=device)
    pos[:, num_special:] = grid
    return pos
