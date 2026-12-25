"""Local DINOv2 ViT-S/14 implementation with register tokens.

Why this file exists
--------------------
``GCT-Small-VO`` used to initialise its backbone with::

    from lingbot_map.layers.vision_transformer import vit_small

i.e. it imported the *implementation* from the LingbotMap v1 source tree. That
source tree is now retired, so the student model must not depend on it. Only the
Apache-2.0 **weights** (``dinov2_vits14_reg4_pretrain.pth``) are still used.

This module re-implements the exact official DINOv2 ViT-S/14 architecture so the
published checkpoint loads with matching ``state_dict`` keys (verified: 0 missing
/ 0 unexpected keys). It is intentionally minimal — patch embed, blocks, final
norm — because the student only needs ``x_norm_patchtokens``.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Image -> patch tokens via a single strided convolution (key: ``patch_embed.proj``)."""

    def __init__(self, img_size: int = 518, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 384) -> None:
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    """Fused-QKV multi-head self-attention (official DINOv2 parameter layout)."""

    def __init__(self, dim: int, num_heads: int = 6, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Use fused SDPA (Flash / memory-efficient attention) instead of materialising
        # the [B, H, N, N] score matrix.  Mathematically identical to the manual
        # (q @ k^T * scale).softmax() @ v path, but faster and much lower memory for the
        # per-frame 336-patch sequences inside gradient checkpoint recomputation.
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1.0) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, init_values: float = 1.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim, init_values)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoViTS14(nn.Module):
    """DINOv2 ViT-S/14 (optionally with register tokens)."""

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        in_chans: int = 3,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        init_values: float = 1.0,
        num_register_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_register_tokens = num_register_tokens
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, init_values) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.num_register_tokens > 0:
            nn.init.trunc_normal_(self.register_tokens, std=0.02)

    def _interpolate_pos_encoding(self, gh: int, gw: int, dtype: torch.dtype) -> torch.Tensor:
        """Bicubic interpolation of the fixed-size pos embedding to any (gh, gw) grid."""
        pos = self.pos_embed
        n = pos.shape[1] - 1
        gh0 = gw0 = int(round(math.sqrt(n)))
        if (gh, gw) == (gh0, gw0):
            return pos.to(dtype)
        cls_pos, grid_pos = pos[:, :1], pos[:, 1:]
        grid_pos = grid_pos.reshape(1, gh0, gw0, -1).permute(0, 3, 1, 2)
        grid_pos = F.interpolate(
            grid_pos, size=(gh, gw), mode="bicubic", align_corners=False
        )
        grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)
        return torch.cat([cls_pos, grid_pos], dim=1).to(dtype)

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return normalised cls / register / patch tokens (DINOv2-compatible keys)."""
        b = x.shape[0]
        x = self.patch_embed(x)
        gh, gw = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2)

        prefix = [self.cls_token.expand(b, -1, -1)]
        if self.num_register_tokens > 0:
            prefix.append(self.register_tokens.expand(b, -1, -1))
        x = torch.cat([*prefix, x], dim=1)

        # Official DINOv2 applies the positional embedding to the CLS + patch tokens
        # only; register tokens intentionally have no positional encoding.
        pos = self._interpolate_pos_encoding(gh, gw, x.dtype)  # [1, 1 + gh*gw, C]
        if self.num_register_tokens > 0:
            reg_zeros = pos.new_zeros(1, self.num_register_tokens, pos.shape[-1])
            pos = torch.cat([pos[:, :1], reg_zeros, pos[:, 1:]], dim=1)
        x = x + pos

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        k = 1 + self.num_register_tokens
        return {
            "x_norm_clstoken": x[:, 0],
            "x_norm_regtokens": x[:, 1:k],
            "x_norm_patchtokens": x[:, k:],
        }


def build_dinov2_vits14_reg4(embed_dim: int = 384, num_heads: int = 6, depth: int = 12) -> DinoViTS14:
    """ViT-S/14 with 4 registers, matching ``dinov2_vits14_reg4_pretrain.pth``."""
    return DinoViTS14(
        img_size=518,
        patch_size=14,
        in_chans=3,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=4.0,
        init_values=1.0,
        num_register_tokens=4,
    )


def load_dinov2_state_dict(model: DinoViTS14, ckpt_path: str) -> List[str]:
    """Load the official checkpoint and return any unmatched keys (should be empty)."""
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 has no weights_only kwarg
        state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state and not any(k.startswith("blocks.") for k in state):
        state = state["model"]

    result = model.load_state_dict(state, strict=False)
    unmatched = list(result.missing_keys) + list(result.unexpected_keys)
    # `head.*` is the classification head and `mask_token` is the masked-image-modelling
    # token from pretraining; neither is used by the student backbone.
    ignored = ("head.", "mask_token")
    unmatched = [k for k in unmatched if not k.startswith(ignored)]
    return unmatched
