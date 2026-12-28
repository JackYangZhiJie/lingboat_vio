"""RelVO-E2E: Pure End-to-End Monocular Relative Metric Visual Odometry Network.

Key architectural differences from v1 ``GCTSmallVO``:
  1. **Strictly Frame-to-Frame Relative Pose (No Frame-0 Anchor)**:
     Predicts consecutive increments ``dT_t = inv(T_{t-1}) @ T_t`` parameterized in
     Lie algebra ``(dt in R^3 [meters], d_omega in so(3) [radians])``. World trajectory
     is integrated externally via ``T_t = T_{t-1} @ dT_t`` -> O(1) streaming state,
     infinite trajectory length, zero segment-reset jumps, 360/720-deg spin invariance.
  2. **2-Stage Differentiable Neural Correlation + Derotation Warp (100% GPU/NPU ops)**:
     - Stage 1 computes a 2-level local cosine correlation pyramid at 1/8 (r=4, ~1.6 deg/cell)
       and 1/16 (r=4, up to ~+-26 deg/frame) + normalized ray map ``[rx, ry]`` to regress
       coarse rotation ``d_omega_0``.
     - Stage 2 differentiably derotates frame ``t``'s 1/8 features into frame ``t-1``'s
       orientation via ``H = K @ exp(d_omega_0)^T @ K^{-1}`` (``homography_warp_by_ray``)
       and computes a fine ``5x5`` residual correlation volume. During pure quadruped
       in-place spins (``dt = 0``), residual flow vanishes identically, isolating fine
       sub-degree residual rotation ``delta_omega_1`` and eliminating false translation drift.
  3. **Dual-Stream Metric Scale Conditioning**:
     High-resolution GroupNorm CNN geometric stem (for sub-degree correlation) paired with
     DINOv2-ViT-S/14 (or lightweight CNN fallback) for monocular metric scale & auxiliary
     training-time metric depth supervision. Zero BatchNorm anywhere -> exact batch/stream parity.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..geometry.rotation6d import (
    compose_relative_se3,
    homography_warp_by_ray,
    mat_to_rot6d,
    se3_from_t_so3,
    so3_exp,
    so3_log,
)
from .dinov2_vits import build_dinov2_vits14_reg4, load_dinov2_state_dict


def _gn(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    g = max_groups
    while g > 1 and channels % g != 0:
        g //= 2
    return nn.GroupNorm(g, channels)


@dataclass
class RelVOConfig:
    in_chans: int = 5
    patch_size: int = 14
    stem_channels: Tuple[int, int, int] = (48, 96, 128)
    corr_dim: int = 128
    ctx_dim: int = 64
    corr_radius_coarse: int = 4
    corr_radius_fine: int = 2
    enable_derotation_refiner: bool = True
    scale_backbone: str = "dinov2"  # "dinov2" | "cnn_lite"
    embed_dim: int = 384
    scale_grid_hw: Tuple[int, int] = (8, 12)
    freeze_dino_blocks: int = 0
    motion_dim: int = 384
    temporal_depth: int = 4
    temporal_heads: int = 6
    temporal_window: int = 8
    mlp_ratio: float = 4.0
    enable_depth_head: bool = True
    depth_features: int = 64
    use_gradient_checkpoint: bool = False
    backbone_frame_chunk_size: int = 64


class ConvGNBlock(nn.Module):
    """Residual GroupNorm + GELU 3x3 conv block (batch-size & streaming invariant)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _gn(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _gn(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip: Optional[nn.Module] = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _gn(out_ch),
            )
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.skip is None else self.skip(x)
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + identity)


class HighResMotionStem(nn.Module):
    """Lightweight high-resolution geometric feature extractor at 1/8 and 1/16 scales."""

    def __init__(self, cfg: RelVOConfig) -> None:
        super().__init__()
        c1, c2, c3 = cfg.stem_channels
        self.s2 = nn.Sequential(
            nn.Conv2d(cfg.in_chans, c1, kernel_size=5, stride=2, padding=2, bias=False),
            _gn(c1),
            nn.GELU(),
        )
        self.s4 = ConvGNBlock(c1, c2, stride=2)
        self.s8 = nn.Sequential(
            ConvGNBlock(c2, c3, stride=2),
            ConvGNBlock(c3, c3, stride=1),
        )
        self.s16 = nn.Sequential(
            ConvGNBlock(c3, c3, stride=2),
            ConvGNBlock(c3, c3, stride=1),
        )
        self.corr8_proj = nn.Conv2d(c3, cfg.corr_dim, kernel_size=1, bias=True)
        self.ctx8_proj = nn.Sequential(
            nn.Conv2d(c3, cfg.ctx_dim, kernel_size=1, bias=False),
            _gn(cfg.ctx_dim),
            nn.GELU(),
        )
        self.corr16_proj = nn.Conv2d(c3, cfg.corr_dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [N, 5, H, W] -> (f8_norm [N,Cd,H8,W8], f8_ctx [N,Cc,H8,W8], f16_norm [N,Cd,H16,W16])."""
        h2 = self.s2(x)
        h4 = self.s4(h2)
        h8 = self.s8(h4)
        h16 = self.s16(h8)
        f8_norm = F.normalize(self.corr8_proj(h8).float(), dim=1, eps=1e-6).to(x.dtype)
        f8_ctx = self.ctx8_proj(h8)
        f16_norm = F.normalize(self.corr16_proj(h16).float(), dim=1, eps=1e-6).to(x.dtype)
        return f8_norm, f8_ctx, f16_norm


def local_correlation(f_prev: torch.Tensor, f_curr: torch.Tensor, radius: int) -> torch.Tensor:
    """Memory-lean ONNX-friendly local cosine correlation [P, (2r+1)^2, H, W].

    Uses shifted slices over ``F.pad(..., mode='replicate')`` instead of ``F.unfold``,
    avoiding the ``C x (2r+1)^2`` intermediate tensor (~128x lower peak VRAM).
    """
    if radius <= 0:
        return (f_prev * f_curr).sum(dim=1, keepdim=True)
    _, _, H, W = f_prev.shape
    padded = F.pad(f_curr, (radius, radius, radius, radius), mode="replicate")
    planes: List[torch.Tensor] = []
    for dy in range(-radius, radius + 1):
        y0 = radius + dy
        row_slice = padded[:, :, y0 : y0 + H, :]
        for dx in range(-radius, radius + 1):
            x0 = radius + dx
            shifted = row_slice[:, :, :, x0 : x0 + W]
            planes.append((f_prev * shifted).sum(dim=1))
    return torch.stack(planes, dim=1)


class MetricScaleBackbone(nn.Module):
    """DINOv2-ViT-S/14 (or lightweight CNN fallback) metric scale & scene context encoder."""

    def __init__(
        self,
        cfg: RelVOConfig,
        pretrained_path: Optional[str] = None,
        skip_pretrained_load: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid_hw = cfg.scale_grid_hw
        self.embed_dim = cfg.embed_dim
        self.dino_vit: Optional[nn.Module] = None
        self.cnn_fallback: Optional[nn.Module] = None

        use_dino = cfg.scale_backbone == "dinov2" and (bool(pretrained_path) or skip_pretrained_load)
        if use_dino:
            vit = build_dinov2_vits14_reg4(embed_dim=384, num_heads=6, depth=12)
            if not skip_pretrained_load:
                assert pretrained_path is not None
                if not os.path.isfile(pretrained_path):
                    raise FileNotFoundError(
                        f"DINOv2-S/14 pretrained weights not found: {pretrained_path}\n"
                        f"Run: python scripts/train/model/download_weights.py --weights-dir weights"
                    )
                unmatched = load_dinov2_state_dict(vit, pretrained_path)
                if unmatched:
                    raise RuntimeError(
                        f"DINOv2 checkpoint mismatch ({len(unmatched)} keys, first 5: {unmatched[:5]})."
                    )
            old_conv = vit.patch_embed.proj
            new_conv = nn.Conv2d(
                cfg.in_chans,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
            with torch.no_grad():
                new_conv.weight.zero_()
                new_conv.weight[:, :3].copy_(old_conv.weight)
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            vit.patch_embed.proj = new_conv
            self.dino_vit = vit
            self.set_frozen_dino_blocks(cfg.freeze_dino_blocks)
            in_proj_dim = 384
        else:
            self.cnn_fallback = nn.Sequential(
                ConvGNBlock(cfg.in_chans, 64, stride=2),
                ConvGNBlock(64, 128, stride=2),
                ConvGNBlock(128, 256, stride=2),
                ConvGNBlock(256, cfg.embed_dim, stride=2),
            )
            in_proj_dim = cfg.embed_dim

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(in_proj_dim, cfg.embed_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )
        self.spatial_norm = nn.LayerNorm(cfg.embed_dim)
        self.global_proj = nn.Sequential(
            nn.Linear(2 * cfg.embed_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.GELU(),
        )

    def set_frozen_dino_blocks(self, num_frozen: int) -> None:
        """Freeze the first ``num_frozen`` transformer blocks of DINOv2 (keep 5ch patch_embed trainable)."""
        if self.dino_vit is None:
            return
        n = max(0, int(num_frozen))
        blocks = getattr(self.dino_vit, "blocks", [])
        for idx, blk in enumerate(blocks):
            req = idx >= n
            for p in blk.parameters():
                p.requires_grad_(req)

    def _encode_chunk(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        N, _, H, W = x.shape
        if self.dino_vit is not None:
            pph, ppw = H // self.cfg.patch_size, W // self.cfg.patch_size
            out = self.dino_vit.forward_features(x)
            patch_tokens = out["x_norm_patchtokens"]
            feat_map = patch_tokens.transpose(1, 2).reshape(N, 384, pph, ppw)
        else:
            assert self.cnn_fallback is not None
            feat_map = self.cnn_fallback(x)

        pooled = F.interpolate(feat_map, size=self.grid_hw, mode="area")
        pooled = self.spatial_proj(pooled)  # [N, C, gh, gw]
        spatial_tokens = self.spatial_norm(pooled.flatten(2).transpose(1, 2))  # [N, gh*gw, C]
        g_mean = spatial_tokens.mean(dim=1)
        g_max = spatial_tokens.amax(dim=1)
        global_scale = self.global_proj(torch.cat([g_mean, g_max], dim=-1))  # [N, C]
        return spatial_tokens, global_scale

    def forward(self, x: torch.Tensor, chunk_size: int = 64, use_ckpt: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        N = x.shape[0]
        if self.training and use_ckpt and N > chunk_size:
            sp_list, gl_list = [], []
            for start in range(0, N, chunk_size):
                sp, gl = checkpoint(self._encode_chunk, x[start : start + chunk_size], use_reentrant=False)
                sp_list.append(sp)
                gl_list.append(gl)
            return torch.cat(sp_list, dim=0), torch.cat(gl_list, dim=0)
        return self._encode_chunk(x)


class MotionFieldEncoder(nn.Module):
    """Strided residual Conv + spatial attention pooling from [P, C_in, H8, W8] -> [P, D]."""

    def __init__(self, in_ch: int, out_dim: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, kernel_size=1, bias=False),
            _gn(128),
            nn.GELU(),
            ConvGNBlock(128, 192, stride=2),
            ConvGNBlock(192, 256, stride=2),
            ConvGNBlock(256, out_dim, stride=1),
        )
        self.attn_gate = nn.Conv2d(out_dim, 1, kernel_size=1, bias=True)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)  # [P, D, h, w]
        P, D, _, _ = feat.shape
        flat = feat.flatten(2)  # [P, D, L]
        weights = torch.softmax(self.attn_gate(feat).flatten(2).float(), dim=-1).to(feat.dtype)
        attn_pool = (flat * weights).sum(dim=-1)
        mean_pool = flat.mean(dim=-1)
        return self.out_proj(torch.cat([attn_pool, mean_pool], dim=-1))


class CausalRelWindowBlock(nn.Module):
    """Causal sliding-window self-attention with learned relative lag bias (no absolute frame IDs)."""

    def __init__(self, dim: int, num_heads: int, window: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window = max(1, int(window))
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        # Learned relative lag bias for lag = i - j in [0, window - 1]
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, self.window))
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run causal local-window attention on ``x`` [B, L, D].

        ``past_kv`` holds at most ``window - 1`` immediately preceding transitions
        ``([B, H, P_past, Dh], [B, H, P_past, Dh])``. Returns ``(out, updated_kv_trimmed)``.
        """
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.q_norm(q), self.k_norm(k)
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)

        if past_kv is not None and past_kv[0].shape[2] > 0:
            pk, pv = past_kv
            if pk.shape[0] != B:
                pk = pk.expand(B, -1, -1, -1)
                pv = pv.expand(B, -1, -1, -1)
            P_past = pk.shape[2]
            k_all = torch.cat([pk, k], dim=2)
            v_all = torch.cat([pv, v], dim=2)
        else:
            P_past = 0
            k_all, v_all = k, v

        K_len = k_all.shape[2]
        # Absolute positions inside [0 .. P_past + L - 1]
        q_pos = torch.arange(P_past, P_past + L, device=x.device)[:, None]  # [L, 1]
        k_pos = torch.arange(0, K_len, device=x.device)[None, :]  # [1, K_len]
        lag = q_pos - k_pos  # [L, K_len], valid iff 0 <= lag < window
        valid = (lag >= 0) & (lag < self.window)
        clamped_lag = lag.clamp(0, self.window - 1)
        bias = self.rel_bias[:, clamped_lag]  # [H, L, K_len]
        neg_inf = torch.finfo(torch.float32).min * 0.5
        attn_bias = torch.where(valid.unsqueeze(0), bias.float(), torch.full_like(bias.float(), neg_inf))

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k_all.float().transpose(-1, -2)) * scale + attn_bias.unsqueeze(0)
        probs = torch.softmax(scores, dim=-1).to(v_all.dtype)
        out = torch.matmul(probs, v_all).transpose(1, 2).reshape(B, L, D)

        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))

        keep = max(0, self.window - 1)
        if keep > 0:
            next_kv = (k_all[:, :, -keep:].detach(), v_all[:, :, -keep:].detach())
        else:
            next_kv = (k_all[:, :, :0].detach(), v_all[:, :, :0].detach())
        return x, next_kv


class ScaleDepthHead(nn.Module):
    """GroupNorm metric depth + confidence head (batch/stream invariant)."""

    def __init__(self, dim_in: int = 384, features: int = 64, grid_hw: Tuple[int, int] = (8, 12)) -> None:
        super().__init__()
        self.grid_hw = grid_hw
        self.proj = nn.Sequential(
            nn.Conv2d(dim_in, features, kernel_size=1, bias=False),
            _gn(features),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            _gn(features),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(features, max(8, features // 2), kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(8, features // 2), 2, kernel_size=1),
        )

    def forward(self, spatial_tokens: torch.Tensor, out_hw: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _, C = spatial_tokens.shape
        gh, gw = self.grid_hw
        feat = spatial_tokens.reshape(B * S, gh, gw, C).permute(0, 3, 1, 2)
        out = self.proj(feat)
        if out.shape[-2:] != out_hw:
            out = F.interpolate(out, size=out_hw, mode="bilinear", align_corners=False)
        depth = F.softplus(out[:, 0]).view(B, S, out_hw[0], out_hw[1]) + 1e-3
        conf = (torch.exp(out[:, 1].clamp(-6.0, 6.0)) + 1.0).view(B, S, out_hw[0], out_hw[1])
        return depth, conf


@dataclass
class RelVOStreamState:
    """Tiny O(1) streaming cache for :class:`RelVOE2E` (< 2 MB, zero frame-count limit)."""

    prev_f8_norm: Optional[torch.Tensor] = None
    prev_f8_ctx: Optional[torch.Tensor] = None
    prev_f16_norm: Optional[torch.Tensor] = None
    prev_ray8: Optional[torch.Tensor] = None
    prev_global_scale: Optional[torch.Tensor] = None
    temporal_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    frames_seen: int = 0


class RelVOE2E(nn.Module):
    """End-to-end relative frame-to-frame monocular metric visual odometry model."""

    is_relative_vo: bool = True

    def __init__(
        self,
        cfg: RelVOConfig,
        pretrained_dino_path: Optional[str] = None,
        skip_pretrained_load: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.motion_stem = HighResMotionStem(cfg)
        self.backbone = MetricScaleBackbone(
            cfg,
            pretrained_path=pretrained_dino_path,
            skip_pretrained_load=skip_pretrained_load,
        )

        c_coarse = (2 * cfg.corr_radius_coarse + 1) ** 2
        c_fine = (2 * cfg.corr_radius_fine + 1) ** 2
        coarse_in_ch = 2 * c_coarse + 2 + cfg.ctx_dim
        self.coarse_encoder = MotionFieldEncoder(coarse_in_ch, out_dim=cfg.motion_dim)
        self.coarse_rot_head = nn.Sequential(
            nn.LayerNorm(cfg.motion_dim),
            nn.Linear(cfg.motion_dim, cfg.motion_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.motion_dim // 2, 3),
        )
        nn.init.zeros_(self.coarse_rot_head[-1].weight)
        nn.init.zeros_(self.coarse_rot_head[-1].bias)

        if cfg.enable_derotation_refiner:
            fine_in_ch = c_fine + 2 + 2 * cfg.ctx_dim
            self.fine_encoder: Optional[MotionFieldEncoder] = MotionFieldEncoder(
                fine_in_ch, out_dim=cfg.motion_dim
            )
        else:
            self.fine_encoder = None

        self.scale_pair_proj = nn.Sequential(
            nn.Linear(3 * cfg.embed_dim, cfg.motion_dim),
            nn.LayerNorm(cfg.motion_dim),
            nn.GELU(),
        )
        self.joint_proj = nn.Sequential(
            nn.Linear(3 * cfg.motion_dim, cfg.motion_dim),
            nn.LayerNorm(cfg.motion_dim),
            nn.GELU(),
        )

        self.temporal_blocks = nn.ModuleList(
            [
                CausalRelWindowBlock(
                    dim=cfg.motion_dim,
                    num_heads=cfg.temporal_heads,
                    window=cfg.temporal_window,
                    mlp_ratio=cfg.mlp_ratio,
                )
                for _ in range(cfg.temporal_depth)
            ]
        )

        # Decoupled fine rotation residual head (direct skip from geometric motion features)
        self.rot_head = nn.Sequential(
            nn.LayerNorm(2 * cfg.motion_dim),
            nn.Linear(2 * cfg.motion_dim, cfg.motion_dim),
            nn.GELU(),
            nn.Linear(cfg.motion_dim, 3),
        )
        nn.init.zeros_(self.rot_head[-1].weight)
        nn.init.zeros_(self.rot_head[-1].bias)

        # Decoupled metric scale-modulated translation head (meters)
        self.scale_film = nn.Sequential(
            nn.LayerNorm(cfg.motion_dim),
            nn.SiLU(),
            nn.Linear(cfg.motion_dim, 2 * cfg.motion_dim),
        )
        nn.init.zeros_(self.scale_film[-1].weight)
        nn.init.zeros_(self.scale_film[-1].bias)

        self.trans_pre = nn.Sequential(
            nn.LayerNorm(2 * cfg.motion_dim),
            nn.Linear(2 * cfg.motion_dim, cfg.motion_dim),
            nn.GELU(),
        )
        self.trans_out = nn.Sequential(
            nn.LayerNorm(cfg.motion_dim),
            nn.GELU(),
            nn.Linear(cfg.motion_dim, 3),
        )
        nn.init.zeros_(self.trans_out[-1].weight)
        nn.init.zeros_(self.trans_out[-1].bias)

        self.depth_head = (
            ScaleDepthHead(dim_in=cfg.embed_dim, features=cfg.depth_features, grid_hw=cfg.scale_grid_hw)
            if cfg.enable_depth_head
            else None
        )

    def new_stream_state(self) -> RelVOStreamState:
        return RelVOStreamState(temporal_kv=None, frames_seen=0)

    def _encode_frames(
        self, frames_5ch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [N, 5, H, W] frames independently."""
        chunk = max(1, int(self.cfg.backbone_frame_chunk_size))
        use_ckpt = bool(self.training and self.cfg.use_gradient_checkpoint)
        if use_ckpt and frames_5ch.shape[0] > chunk:
            f8n_l, f8c_l, f16n_l = [], [], []
            for s in range(0, frames_5ch.shape[0], chunk):
                a, b, c = checkpoint(self.motion_stem, frames_5ch[s : s + chunk], use_reentrant=False)
                f8n_l.append(a)
                f8c_l.append(b)
                f16n_l.append(c)
            f8_norm = torch.cat(f8n_l, dim=0)
            f8_ctx = torch.cat(f8c_l, dim=0)
            f16_norm = torch.cat(f16n_l, dim=0)
        else:
            f8_norm, f8_ctx, f16_norm = self.motion_stem(frames_5ch)

        H8, W8 = f8_norm.shape[-2], f8_norm.shape[-1]
        ray_full = frames_5ch[:, 3:5]
        ray8 = F.interpolate(ray_full.float(), size=(H8, W8), mode="bilinear", align_corners=False).to(
            f8_norm.dtype
        )
        spatial_scale, global_scale = self.backbone(frames_5ch, chunk_size=chunk, use_ckpt=use_ckpt)
        return f8_norm, f8_ctx, f16_norm, ray8, spatial_scale, global_scale

    def _encode_pairs(
        self,
        f8_prev: torch.Tensor,
        f8_curr: torch.Tensor,
        ctx_prev: torch.Tensor,
        ctx_curr: torch.Tensor,
        f16_prev: torch.Tensor,
        f16_curr: torch.Tensor,
        ray8_prev: torch.Tensor,
        gscale_prev: torch.Tensor,
        gscale_curr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 2-stage derotated motion embeddings for P consecutive frame pairs."""
        H8, W8 = f8_prev.shape[-2], f8_prev.shape[-1]
        corr8 = local_correlation(f8_prev, f8_curr, self.cfg.corr_radius_coarse)
        corr16 = local_correlation(f16_prev, f16_curr, self.cfg.corr_radius_coarse)
        corr16_up = F.interpolate(corr16, size=(H8, W8), mode="bilinear", align_corners=False)

        coarse_in = torch.cat([corr8, corr16_up, ray8_prev, ctx_curr - ctx_prev], dim=1)
        m_coarse = self.coarse_encoder(coarse_in)

        with torch.amp.autocast("cuda", enabled=False):
            omega_0 = self.coarse_rot_head(m_coarse.float())  # [P, 3]
            dR_0 = so3_exp(omega_0)  # [P, 3, 3]

        if self.fine_encoder is not None:
            # Derotate frame t into frame t-1's orientation: r_t = dR_0^T @ r_{t-1}
            R_warp = dR_0.transpose(-1, -2)
            f8_curr_derot = homography_warp_by_ray(f8_curr, ray8_prev, R_warp)
            f8_curr_derot = F.normalize(f8_curr_derot.float(), dim=1, eps=1e-6).to(f8_prev.dtype)
            ctx_curr_derot = homography_warp_by_ray(ctx_curr, ray8_prev, R_warp)
            corr_fine = local_correlation(f8_prev, f8_curr_derot, self.cfg.corr_radius_fine)
            fine_in = torch.cat([corr_fine, ray8_prev, ctx_curr_derot - ctx_prev, ctx_prev], dim=1)
            m_fine = self.fine_encoder(fine_in)
        else:
            m_fine = m_coarse

        s_pair = self.scale_pair_proj(
            torch.cat([gscale_prev, gscale_curr, gscale_curr - gscale_prev], dim=-1)
        )
        m_rot_in = m_coarse + m_fine
        m_joint = self.joint_proj(torch.cat([m_coarse, m_fine, s_pair], dim=-1))
        return omega_0, m_rot_in, m_fine, s_pair, m_joint

    def _decode_motion_heads(
        self,
        omega_0: torch.Tensor,
        m_rot_in: torch.Tensor,
        m_fine: torch.Tensor,
        s_pair: torch.Tensor,
        h_temp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode FP32 relative rotation & metric translation from temporal motion features."""
        with torch.amp.autocast("cuda", enabled=False):
            rot_feat = torch.cat([m_rot_in.float(), h_temp.float()], dim=-1)
            delta_omega_1 = self.rot_head(rot_feat)
            dR_0 = so3_exp(omega_0.float())
            dR_1 = so3_exp(delta_omega_1)
            dR_total = torch.matmul(dR_0, dR_1)
            omega_total = so3_log(dR_total)

            trans_base = self.trans_pre(torch.cat([m_fine.float(), h_temp.float()], dim=-1))
            gamma, beta = self.scale_film(s_pair.float()).chunk(2, dim=-1)
            trans_mod = trans_base * (1.0 + gamma) + beta
            delta_t = self.trans_out(trans_mod)

            delta_T = torch.zeros((*delta_t.shape[:-1], 4, 4), device=delta_t.device, dtype=torch.float32)
            delta_T[..., :3, :3] = dR_total
            delta_T[..., :3, 3] = delta_t
            delta_T[..., 3, 3] = 1.0
        return delta_T, delta_t, omega_total, dR_0

    def forward(
        self,
        images_5ch: torch.Tensor,
        local_window: Optional[int] = None,
        run_depth: bool = True,
        depth_out_hw: Optional[Tuple[int, int]] = None,
        run_distill: bool = False,
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """Forward pass on a clip ``[B, S, 5, H, W]`` (``S >= 2``)."""
        del local_window, run_distill  # unused compatibility args with GCTSmallVO trainer
        B, S, C_in, H, W = images_5ch.shape
        if S < 2:
            raise ValueError(f"RelVOE2E.forward requires S >= 2 frames to form pairs, got S={S}")

        flat = images_5ch.reshape(B * S, C_in, H, W)
        f8_norm, f8_ctx, f16_norm, ray8, spatial_scale, global_scale = self._encode_frames(flat)

        _, Cd, H8, W8 = f8_norm.shape
        Cc = f8_ctx.shape[1]
        H16, W16 = f16_norm.shape[-2], f16_norm.shape[-1]
        f8_norm = f8_norm.view(B, S, Cd, H8, W8)
        f8_ctx = f8_ctx.view(B, S, Cc, H8, W8)
        f16_norm = f16_norm.view(B, S, Cd, H16, W16)
        ray8 = ray8.view(B, S, 2, H8, W8)
        spatial_scale = spatial_scale.view(B, S, -1, self.cfg.embed_dim)
        global_scale = global_scale.view(B, S, self.cfg.embed_dim)

        P = B * (S - 1)
        omega_0, m_rot_in, m_fine, s_pair, m_joint = self._encode_pairs(
            f8_norm[:, :-1].reshape(P, Cd, H8, W8),
            f8_norm[:, 1:].reshape(P, Cd, H8, W8),
            f8_ctx[:, :-1].reshape(P, Cc, H8, W8),
            f8_ctx[:, 1:].reshape(P, Cc, H8, W8),
            f16_norm[:, :-1].reshape(P, Cd, H16, W16),
            f16_norm[:, 1:].reshape(P, Cd, H16, W16),
            ray8[:, :-1].reshape(P, 2, H8, W8),
            global_scale[:, :-1].reshape(P, self.cfg.embed_dim),
            global_scale[:, 1:].reshape(P, self.cfg.embed_dim),
        )

        D = self.cfg.motion_dim
        omega_0 = omega_0.view(B, S - 1, 3)
        m_rot_in = m_rot_in.view(B, S - 1, D)
        m_fine = m_fine.view(B, S - 1, D)
        s_pair = s_pair.view(B, S - 1, D)
        h_temp = m_joint.view(B, S - 1, D)

        for blk in self.temporal_blocks:
            h_temp, _ = blk(h_temp, past_kv=None)

        delta_T, delta_t, omega_total, dR_0 = self._decode_motion_heads(
            omega_0, m_rot_in, m_fine, s_pair, h_temp
        )

        with torch.amp.autocast("cuda", enabled=False):
            T_pred = compose_relative_se3(delta_T)  # [B, S, 4, 4]
            pose9d = torch.cat([T_pred[..., :3, 3], mat_to_rot6d(T_pred[..., :3, :3])], dim=-1)

        outputs: Dict[str, torch.Tensor | List[torch.Tensor]] = {
            "delta_T": delta_T,              # [B, S-1, 4, 4]
            "delta_t": delta_t,              # [B, S-1, 3]
            "delta_omega": omega_total,      # [B, S-1, 3]
            "coarse_omega": omega_0,         # [B, S-1, 3]
            "coarse_dR": dR_0,               # [B, S-1, 3, 3]
            "T_pred": T_pred,                # [B, S, 4, 4]
            "pose9d": pose9d,                # [B, S, 9] (backwards compatibility)
            "pose9d_list": [pose9d],
        }

        if run_depth and self.depth_head is not None:
            d_hw = depth_out_hw or (H // 4, W // 4)
            with torch.amp.autocast("cuda", enabled=False):
                depth, depth_conf = self.depth_head(spatial_scale.float(), out_hw=d_hw)
            outputs["depth"] = depth
            outputs["depth_conf"] = depth_conf

        return outputs

    @torch.no_grad()
    def step_stream(
        self,
        state: RelVOStreamState,
        frame_5ch: torch.Tensor,
        *,
        run_depth: bool = False,
        depth_out_hw: Optional[Tuple[int, int]] = None,
        commit_state: bool = True,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Process a single streaming frame ``[5, H, W]`` or ``[1, 5, H, W]`` in O(1) memory.

        Frame 0 initializes ``state`` and emits ``delta_T = I``. Subsequent frames emit
        ``delta_T = inv(T_{t-1}) @ T_t`` numerically identical to ``forward()``.
        """
        if frame_5ch.ndim == 3:
            x = frame_5ch.unsqueeze(0)
        elif frame_5ch.ndim == 4 and frame_5ch.shape[0] == 1:
            x = frame_5ch
        else:
            raise ValueError(f"step_stream expects [5,H,W] or [1,5,H,W], got {tuple(frame_5ch.shape)}")

        _, _, H, W = x.shape
        f8_norm, f8_ctx, f16_norm, ray8, spatial_scale, global_scale = self._encode_frames(x)

        depth_t: Optional[torch.Tensor] = None
        conf_t: Optional[torch.Tensor] = None
        if run_depth and self.depth_head is not None:
            d_hw = depth_out_hw or (H // 4, W // 4)
            with torch.amp.autocast("cuda", enabled=False):
                d_out, c_out = self.depth_head(spatial_scale.unsqueeze(1).float(), out_hw=d_hw)
            depth_t = d_out[0, 0]
            conf_t = c_out[0, 0]

        if state.prev_f8_norm is None:
            if commit_state:
                state.prev_f8_norm = f8_norm
                state.prev_f8_ctx = f8_ctx
                state.prev_f16_norm = f16_norm
                state.prev_ray8 = ray8
                state.prev_global_scale = global_scale
                state.temporal_kv = None
                state.frames_seen = 1
            eye = torch.eye(4, device=x.device, dtype=torch.float32)
            return {"delta_T": eye, "depth": depth_t, "depth_conf": conf_t}

        assert state.prev_f8_ctx is not None
        assert state.prev_f16_norm is not None
        assert state.prev_ray8 is not None
        assert state.prev_global_scale is not None

        omega_0, m_rot_in, m_fine, s_pair, m_joint = self._encode_pairs(
            state.prev_f8_norm,
            f8_norm,
            state.prev_f8_ctx,
            f8_ctx,
            state.prev_f16_norm,
            f16_norm,
            state.prev_ray8,
            state.prev_global_scale,
            global_scale,
        )

        h_temp = m_joint.unsqueeze(1)  # [1, 1, D]
        next_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.temporal_blocks):
            past = None if state.temporal_kv is None else state.temporal_kv[li]
            h_temp, updated_kv = blk(h_temp, past_kv=past)
            next_kvs.append(updated_kv)

        delta_T, _, _, _ = self._decode_motion_heads(
            omega_0.unsqueeze(1),
            m_rot_in.unsqueeze(1),
            m_fine.unsqueeze(1),
            s_pair.unsqueeze(1),
            h_temp,
        )

        if commit_state:
            state.prev_f8_norm = f8_norm
            state.prev_f8_ctx = f8_ctx
            state.prev_f16_norm = f16_norm
            state.prev_ray8 = ray8
            state.prev_global_scale = global_scale
            state.temporal_kv = next_kvs
            state.frames_seen += 1

        return {"delta_T": delta_T[0, 0], "depth": depth_t, "depth_conf": conf_t}
