"""Continuous 6D rotation representation and differentiable SE(3) utilities.

Follows Zhou et al. (CVPR 2019) "On the Continuity of Rotation Representations in Neural Networks"
to avoid quaternion double-cover ambiguity (q vs -q) in camera pose regression.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rot6d_to_mat(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D continuous rotation [..., 6] to 3x3 rotation matrix [..., 3, 3]."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]

    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)

    return torch.stack([b1, b2, b3], dim=-1)


def mat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrix [..., 3, 3] to 6D representation [..., 6] (first two columns)."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def geodesic_rotation_error(R_pred: torch.Tensor, R_gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute geodesic angular error in radians between rotation matrices [..., 3, 3].

    Uses the numerically stable ``atan2`` form instead of ``acos((tr-1)/2)``.
    Near identity (which dominates frame-to-frame VO supervision in fp32) the
    ``acos`` form loses all precision: ``tr - 1 ~ 1e-8`` while fp32 resolution
    around ``tr ~ 3`` is ``~1.2e-7``, so tiny true errors get amplified to
    ``~1e-3`` rad. The ``atan2(||skew||, cos)`` form stays exact near 0 and pi.
    """
    R_rel = torch.matmul(R_pred.transpose(-1, -2), R_gt)
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + eps, 1.0 - eps)
    sin_vec = 0.5 * torch.stack(
        [
            R_rel[..., 2, 1] - R_rel[..., 1, 2],
            R_rel[..., 0, 2] - R_rel[..., 2, 0],
            R_rel[..., 1, 0] - R_rel[..., 0, 1],
        ],
        dim=-1,
    )
    sin_theta = sin_vec.norm(dim=-1)
    return torch.atan2(sin_theta, cos_theta)


def se3_from_t_rot6d(pose9d: torch.Tensor) -> torch.Tensor:
    """Build 4x4 C2W SE(3) matrix [..., 4, 4] from 9D encoding [tx, ty, tz, rot6d]."""
    t = pose9d[..., :3]
    R = rot6d_to_mat(pose9d[..., 3:9])
    T = torch.zeros((*pose9d.shape[:-1], 4, 4), device=pose9d.device, dtype=pose9d.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """Closed-form SE(3) inverse for rigid 4x4 transforms [..., 4, 4]."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    R_inv = R.transpose(-1, -2)
    t_inv = -torch.matmul(R_inv, t)
    T_inv = torch.zeros_like(T)
    T_inv[..., :3, :3] = R_inv
    T_inv[..., :3, 3:4] = t_inv
    T_inv[..., 3, 3] = 1.0
    return T_inv


def relative_se3(T_i: torch.Tensor, T_j: torch.Tensor) -> torch.Tensor:
    """Compute relative transform T_ij = inv(T_i) @ T_j for C2W poses."""
    return torch.matmul(se3_inverse(T_i), T_j)
