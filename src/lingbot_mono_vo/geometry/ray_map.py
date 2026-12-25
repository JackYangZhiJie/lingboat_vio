"""Normalized 5-channel RGB + Camera Ray Map builder for multi-resolution VO."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch


def resize_crop_with_intrinsics(
    image_rgb: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    target_hw: Tuple[int, int],
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Aspect-preserving resize + center crop to target_hw=(H_out, W_out) with exact intrinsics update.

    Args:
        image_rgb: Source image [H, W, 3] (uint8 or float32).
        intrinsics: (fx, fy, cx, cy) in source pixel coordinates.
        target_hw: Desired (H_out, W_out), both divisible by 14.

    Returns:
        (resized_cropped_image, (fx_new, fy_new, cx_new, cy_new))
    """
    h_in, w_in = image_rgb.shape[:2]
    h_out, w_out = target_hw
    fx, fy, cx, cy = intrinsics

    scale = max(w_out / float(w_in), h_out / float(h_in))
    w_scaled = int(round(w_in * scale))
    h_scaled = int(round(h_in * scale))

    resized = cv2.resize(image_rgb, (w_scaled, h_scaled), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    x0 = (w_scaled - w_out) // 2
    y0 = (h_scaled - h_out) // 2
    cropped = resized[y0 : y0 + h_out, x0 : x0 + w_out]

    sx = w_scaled / float(w_in)
    sy = h_scaled / float(h_in)
    fx_new = fx * sx
    fy_new = fy * sy
    cx_new = cx * sx - x0
    cy_new = cy * sy - y0
    return cropped, (fx_new, fy_new, cx_new, cy_new)


def build_ray_map(
    height: int,
    width: int,
    intrinsics: torch.Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build normalized camera ray direction map (rx, ry) = ((u - cx)/fx, (v - cy)/fy).

    Args:
        height: Image height H.
        width: Image width W.
        intrinsics: Tensor of shape [..., 4] storing (fx, fy, cx, cy).

    Returns:
        ray_map: Tensor of shape [..., 2, H, W].
    """
    dev = device or intrinsics.device
    intr = intrinsics.to(device=dev, dtype=dtype)
    fx = intr[..., 0].unsqueeze(-1).unsqueeze(-1).clamp(min=1e-4)
    fy = intr[..., 1].unsqueeze(-1).unsqueeze(-1).clamp(min=1e-4)
    cx = intr[..., 2].unsqueeze(-1).unsqueeze(-1)
    cy = intr[..., 3].unsqueeze(-1).unsqueeze(-1)

    u = torch.arange(width, device=dev, dtype=dtype).view(1, width).expand(height, width)
    v = torch.arange(height, device=dev, dtype=dtype).view(height, 1).expand(height, width)

    rx = (u - cx) / fx
    ry = (v - cy) / fy
    return torch.stack([rx, ry], dim=-3)


def concat_rgb_ray_map(images_rgb: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Concatenate RGB [..., 3, H, W] with normalized ray map [..., 2, H, W] -> [..., 5, H, W]."""
    H, W = images_rgb.shape[-2], images_rgb.shape[-1]
    ray_map = build_ray_map(H, W, intrinsics, device=images_rgb.device, dtype=images_rgb.dtype)
    return torch.cat([images_rgb, ray_map], dim=-3)
