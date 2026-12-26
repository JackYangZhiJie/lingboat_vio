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


def _skew_symmetric(omega: torch.Tensor) -> torch.Tensor:
    """Build 3x3 skew-symmetric matrix [omega]_x from [..., 3] vector."""
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    zero = torch.zeros_like(wx)
    row0 = torch.stack([zero, -wz, wy], dim=-1)
    row1 = torch.stack([wz, zero, -wx], dim=-1)
    row2 = torch.stack([-wy, wx, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues exponential map so(3) [..., 3] -> SO(3) [..., 3, 3].

    Uses 4th-order Taylor series for ||omega|| < 1e-3 and clamps the norm input
    before ``sqrt`` so both forward values and backward gradients are exact and
    NaN-free at ``omega = 0``.
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)  # [..., 1]
    safe_theta = torch.sqrt(theta_sq.clamp(min=1e-12))
    small = theta_sq < 1e-6

    t4 = theta_sq * theta_sq
    a_taylor = 1.0 - theta_sq / 6.0 + t4 / 120.0
    b_taylor = 0.5 - theta_sq / 24.0 + t4 / 720.0

    a_exact = torch.sin(safe_theta) / safe_theta
    b_exact = (1.0 - torch.cos(safe_theta)) / theta_sq.clamp(min=1e-12)

    a = torch.where(small, a_taylor, a_exact).unsqueeze(-1)
    b = torch.where(small, b_taylor, b_exact).unsqueeze(-1)

    K = _skew_symmetric(omega)
    K2 = torch.matmul(K, K)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand(*K.shape)
    return eye + a * K + b * K2


def so3_log(R: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable logarithmic map SO(3) [..., 3, 3] -> so(3) [..., 3] (radians)."""
    skew_vec = 0.5 * torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    sin_sq = (skew_vec * skew_vec).sum(dim=-1, keepdim=True)
    sin_theta = torch.sqrt(sin_sq.clamp(min=1e-16))
    trace = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).unsqueeze(-1)
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.atan2(sin_theta, cos_theta)

    small = sin_sq < 1e-8
    scale_taylor = 1.0 + (theta * theta) / 6.0
    scale_exact = theta / sin_theta.clamp(min=1e-8)
    scale = torch.where(small, scale_taylor, scale_exact)
    return scale * skew_vec


def se3_from_t_so3(t: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Build 4x4 SE(3) matrix [..., 4, 4] from translation [..., 3] and axis-angle [..., 3]."""
    R = so3_exp(omega)
    T = torch.zeros((*t.shape[:-1], 4, 4), device=t.device, dtype=t.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def compose_relative_se3(delta_T: torch.Tensor) -> torch.Tensor:
    """Integrate frame-to-frame increments ``delta_T`` [B, S-1, 4, 4] into C2W poses [B, S, 4, 4].

    ``delta_T[:, k - 1]`` is ``inv(T_{k-1}) @ T_k`` (motion of camera ``k`` in camera ``k-1`` frame),
    and ``T_0 = I``. Fully differentiable across the trajectory horizon.
    """
    B, steps, _, _ = delta_T.shape
    eye = torch.eye(4, device=delta_T.device, dtype=delta_T.dtype).unsqueeze(0).expand(B, -1, -1)
    poses = [eye]
    cur = eye
    for k in range(steps):
        cur = torch.matmul(cur, delta_T[:, k])
        poses.append(cur)
    return torch.stack(poses, dim=1)


def homography_warp_by_ray(
    feat: torch.Tensor,
    ray_map: torch.Tensor,
    R_rel: torch.Tensor,
    *,
    mode: str = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """Differentiably warp ``feat`` [N, C, H, W] under pure camera rotation ``R_rel`` [N, 3, 3].

    For each destination cell with normalized ray ``r_dst = [rx, ry, 1]^T`` (given by
    ``ray_map`` [N, 2, H, W]), samples the source tensor at ``r_src = R_rel @ r_dst``.

    Application — Stage-2 derotation inside RelVO-E2E:
      Camera ``t`` obeys ``p_{t-1} = dR_t @ p_t + dt_t``. When ``dt_t = 0`` (pure spin),
      a ray ``r_{t-1}`` in camera ``t-1`` projects onto camera ``t`` along
      ``r_t = dR_t^T @ r_{t-1}``. Passing ``feat = F_t``, ``ray_map = ray_{t-1}``,
      ``R_rel = dR_t^T`` aligns ``F_t`` into frame ``t-1``'s orientation so residual
      rotational optical flow vanishes identically.
    """
    N, _, H, W = feat.shape
    orig_dtype = feat.dtype
    ray = ray_map.float()
    R = R_rel.float()

    ones = torch.ones((N, 1, H, W), device=feat.device, dtype=torch.float32)
    r_dst = torch.cat([ray, ones], dim=1).reshape(N, 3, H * W)
    r_src = torch.bmm(R, r_dst)  # [N, 3, H*W]
    z_src = r_src[:, 2:3, :].clamp(min=1e-3)
    rx_src = (r_src[:, 0:1, :] / z_src).view(N, H, W)
    ry_src = (r_src[:, 1:2, :] / z_src).view(N, H, W)

    if W > 1:
        rx_min = ray[:, 0, :1, :1]
        rx_max = ray[:, 0, :1, -1:]
        den_x = (rx_max - rx_min).clamp(min=1e-6)
        gx = 2.0 * (rx_src - rx_min) / den_x - 1.0
    else:
        gx = torch.zeros_like(rx_src)

    if H > 1:
        ry_min = ray[:, 1, :1, :1]
        ry_max = ray[:, 1, -1:, :1]
        den_y = (ry_max - ry_min).clamp(min=1e-6)
        gy = 2.0 * (ry_src - ry_min) / den_y - 1.0
    else:
        gy = torch.zeros_like(ry_src)

    grid = torch.stack([gx, gy], dim=-1)  # [N, H, W, 2]
    warped = F.grid_sample(
        feat.float(),
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    )
    return warped.to(orig_dtype)
