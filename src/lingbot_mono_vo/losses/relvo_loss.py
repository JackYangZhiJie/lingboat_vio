"""Multi-horizon composed SE(3) relative loss for RelVO-E2E.

Designed specifically to eliminate the rotation under-estimation and pure-spin drift
observed in v1 ``GCTSmallVO``:
  1. **Physical-Unit Balanced Rotation Supervision**:
     1-step and multi-horizon (``k in {1, 2, 4, 8}``) composed geodesic rotation error
     weighted by ``w_rot = 15.0`` (~0.26 per degree, matching ~0.20 m translation gradient)
     + direct ``so(3)`` axis-angle vector Huber loss + Stage-1 coarse rotation loss.
  2. **Multi-Horizon Drift Suppression (Without Frame-0 Anchoring)**:
     Composes predicted increments ``dT_{i->i+k} = dT_{i+1} @ ... @ dT_{i+k}`` across all
     valid pairs ``(i, i+k)`` inside the clip so systematic turn-rate shrinkage (e.g. 56%)
     is amplified ``k``-fold and eliminated directly by gradient descent.
  3. **Quadruped Pure-Rotation Zero-Translation Constraint**:
     Applies ``pure_rot_trans_weight`` (default 5x) on false predicted translation whenever
     ground-truth step translation ``< pure_rot_thresh_m`` (in-place quadruped spins).
  4. **Confidence-Weighted Auxiliary Metric Depth Loss**:
     Anchors the DINOv2 scale stream to real metric depth (meters).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.rotation6d import geodesic_rotation_error, relative_se3, so3_log


@dataclass
class RelVOLossConfig:
    w_rot: float = 15.0
    w_so3_vec: float = 5.0
    w_coarse_rot: float = 5.0
    w_trans: float = 1.0
    w_trans_dir: float = 0.25
    horizons: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    horizon_weights: List[float] = field(default_factory=lambda: [1.0, 0.7, 0.5, 0.35])
    pure_rot_trans_weight: float = 5.0
    pure_rot_thresh_m: float = 0.015
    trans_huber_delta: float = 0.05
    lambda_depth: float = 0.4
    max_depth_m: float = 50.0
    use_log_depth: bool = True


def _spatial_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return dx, dy


class RelVOCompositeLoss(nn.Module):
    def __init__(self, cfg: RelVOLossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def _conf_depth_loss(
        self,
        depth_pred: torch.Tensor,
        depth_gt: torch.Tensor,
        teacher_conf: torch.Tensor,
        scale_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = (teacher_conf - 1.0).clamp(0.0, 5.0)
        valid = torch.isfinite(depth_gt) & torch.isfinite(depth_pred) & (depth_gt > 1e-3) & (w > 1e-4)
        if self.cfg.max_depth_m > 0:
            valid = valid & (depth_gt <= self.cfg.max_depth_m)
        if scale_valid is not None:
            sv = scale_valid.view(-1, *([1] * (depth_gt.ndim - 1)))
            valid = valid & sv
        fill_val = 1.0 if self.cfg.use_log_depth else 0.0
        safe_gt = torch.where(valid, depth_gt, torch.full_like(depth_gt, fill_val))
        safe_pred = torch.where(valid, depth_pred, torch.full_like(depth_pred, fill_val))
        w = w * valid.to(w.dtype)
        if float(w.sum().item()) < 1e-6:
            return depth_pred.new_tensor(0.0)
        denom = w.sum().clamp(min=1.0)

        if self.cfg.use_log_depth:
            pred_repr = torch.log(safe_pred.clamp(min=1e-3))
            gt_repr = torch.log(safe_gt.clamp(min=1e-3))
        else:
            pred_repr = safe_pred
            gt_repr = safe_gt

        l_val = (w * (pred_repr - gt_repr).abs()).sum() / denom
        dx_p, dy_p = _spatial_grad(pred_repr)
        dx_g, dy_g = _spatial_grad(gt_repr)
        wx = w[..., :, 1:] * w[..., :, :-1]
        wy = w[..., 1:, :] * w[..., :-1, :]
        l_grad = (wx * (dx_p - dx_g).abs()).sum() / wx.sum().clamp(min=1.0) + (
            wy * (dy_p - dy_g).abs()
        ).sum() / wy.sum().clamp(min=1.0)
        return l_val + 0.5 * l_grad

    def forward(
        self,
        outputs: Dict[str, torch.Tensor | List[torch.Tensor]],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        T_gt = batch["pose_c2w_metric"].float()  # [B, S, 4, 4]
        scale_valid = batch.get("scale_valid")
        B, S, _, _ = T_gt.shape

        T_pred = outputs["T_pred"]
        delta_T_pred = outputs["delta_T"]
        delta_omega_pred = outputs["delta_omega"]
        coarse_dR = outputs.get("coarse_dR")
        assert isinstance(T_pred, torch.Tensor)
        assert isinstance(delta_T_pred, torch.Tensor)
        assert isinstance(delta_omega_pred, torch.Tensor)

        T_pred = T_pred.float()
        delta_T_pred = delta_T_pred.float()
        delta_omega_pred = delta_omega_pred.float()

        # 1-step ground-truth relative pose dT_gt[:, t] = inv(T_gt[:, t]) @ T_gt[:, t+1]
        dT_gt_1 = relative_se3(T_gt[:, :-1], T_gt[:, 1:])  # [B, S-1, 4, 4]
        dR_gt_1 = dT_gt_1[..., :3, :3]
        omega_gt_1 = so3_log(dR_gt_1)

        # Direct 1-step axis-angle vector Huber loss + 1-step geodesic monitoring
        l_so3_vec = F.huber_loss(delta_omega_pred, omega_gt_1, delta=0.02)
        rot_err_1_rad = geodesic_rotation_error(delta_T_pred[..., :3, :3], dR_gt_1)
        rot_err_1_deg = rot_err_1_rad.mean() * (180.0 / math.pi)

        # Stage-1 coarse derotation head supervision
        if isinstance(coarse_dR, torch.Tensor):
            l_coarse_rot = geodesic_rotation_error(coarse_dR.float(), dR_gt_1).mean()
        else:
            l_coarse_rot = T_gt.new_tensor(0.0)

        # Multi-horizon composed relative rotation & metric translation supervision
        l_rot_mh = T_gt.new_tensor(0.0)
        l_trans_mh = T_gt.new_tensor(0.0)
        l_dir_mh = T_gt.new_tensor(0.0)
        weight_sum = 0.0

        for idx_h, k in enumerate(self.cfg.horizons):
            k_int = int(k)
            if k_int <= 0 or k_int >= S:
                continue
            hw = (
                float(self.cfg.horizon_weights[idx_h])
                if idx_h < len(self.cfg.horizon_weights)
                else 0.35
            )
            if k_int == 1:
                rel_pred_k = delta_T_pred
                rel_gt_k = dT_gt_1
            else:
                rel_pred_k = relative_se3(T_pred[:, :-k_int], T_pred[:, k_int:])
                rel_gt_k = relative_se3(T_gt[:, :-k_int], T_gt[:, k_int:])

            # Normalize by horizon k so multi-step errors have uniform per-step scale
            rot_k = geodesic_rotation_error(rel_pred_k[..., :3, :3], rel_gt_k[..., :3, :3]) / float(k_int)
            l_rot_mh = l_rot_mh + hw * rot_k.mean()

            tp = rel_pred_k[..., :3, 3]
            tg = rel_gt_k[..., :3, 3]

            if scale_valid is not None and not bool(scale_valid.all()):
                sp = tp.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp(min=1e-4)
                sg = tg.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp(min=1e-4)
                sv_mask = scale_valid.view(B, 1, 1)
                tp_eff = torch.where(sv_mask, tp, tp / sp)
                tg_eff = torch.where(sv_mask, tg, tg / sg)
            else:
                tp_eff, tg_eff = tp, tg

            gt_dist = tg.norm(dim=-1)  # [B, S-k]
            is_pure_rot = gt_dist < (self.cfg.pure_rot_thresh_m * math.sqrt(float(k_int)))
            if scale_valid is not None:
                is_pure_rot = is_pure_rot & scale_valid.view(B, 1)

            per_elem_huber = F.huber_loss(
                tp_eff / float(k_int),
                tg_eff / float(k_int),
                delta=self.cfg.trans_huber_delta,
                reduction="none",
            ).sum(dim=-1)
            trans_w = torch.where(
                is_pure_rot,
                torch.full_like(gt_dist, self.cfg.pure_rot_trans_weight),
                torch.ones_like(gt_dist),
            )
            l_trans_mh = l_trans_mh + hw * (trans_w * per_elem_huber).mean()

            # Translation direction cosine loss on genuinely moving pairs (> 5 cm * sqrt(k))
            moving = gt_dist > (0.05 * math.sqrt(float(k_int)))
            if bool(moving.any()):
                cos_dir = F.cosine_similarity(tp_eff[moving], tg_eff[moving], dim=-1, eps=1e-6)
                l_dir_mh = l_dir_mh + hw * (1.0 - cos_dir).mean()

            weight_sum += hw

        denom = max(weight_sum, 1e-6)
        l_rot_mh = l_rot_mh / denom
        l_trans_mh = l_trans_mh / denom
        l_dir_mh = l_dir_mh / denom

        rot_term = (
            self.cfg.w_rot * l_rot_mh
            + self.cfg.w_so3_vec * l_so3_vec
            + self.cfg.w_coarse_rot * l_coarse_rot
        )
        trans_term = self.cfg.w_trans * l_trans_mh + self.cfg.w_trans_dir * l_dir_mh
        total = rot_term + trans_term

        metrics: Dict[str, torch.Tensor] = {
            "loss_rot": l_rot_mh.detach(),
            "loss_rot_deg": rot_err_1_deg.detach(),
            "loss_coarse_rot": l_coarse_rot.detach(),
            "loss_trans": l_trans_mh.detach(),
            # Keep backwards-compatible keys populated for existing trainer/val summaries
            "loss_rel_pose": rot_term.detach(),
            "loss_abs_pose": trans_term.detach(),
        }

        if self.cfg.lambda_depth > 0.0 and "depth" in outputs and "depth_metric" in batch:
            depth_gt = batch["depth_metric"].float()
            conf_gt = batch.get("depth_conf", torch.full_like(depth_gt, 2.0)).float()
            l_depth = self._conf_depth_loss(outputs["depth"].float(), depth_gt, conf_gt, scale_valid)
            total = total + self.cfg.lambda_depth * l_depth
            metrics["loss_depth"] = l_depth.detach()

        metrics["loss_total"] = total
        return metrics
