"""Four-term composite distillation & metric VO loss (see docs/03_training_and_distillation.md).

Terms:
  1. L_abs_pose     : Metric C2W translation Huber + Frobenius rotation error across iterations.
  2. L_rel_pose     : All-pairs sliding-window geodesic rotation + L1 translation error
                      (with 3x zero-translation penalty on pure in-place rotations).
  3. L_conf_depth   : Teacher confidence-weighted metric depth + gradient loss.
  4. L_token_distill: Cosine similarity distillation on the 6 special context tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lingbot_mono_vo.geometry.rotation6d import (
    geodesic_rotation_error,
    relative_se3,
    se3_from_t_rot6d,
)


@dataclass
class VOLossConfig:
    lambda_abs_pose: float = 1.0
    lambda_rel_pose: float = 2.0
    lambda_rel_trans: float = 1.0
    pure_rot_trans_weight: float = 3.0
    pure_rot_thresh_m: float = 0.01
    lambda_depth: float = 0.5
    max_depth_m: float = 50.0
    use_log_depth: bool = True
    lambda_token_distill: float = 0.2
    local_window: int = 16
    iter_weights: List[float] = field(default_factory=lambda: [0.5, 1.0])


def _spatial_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    return dx, dy


class CompositeVOLoss(nn.Module):
    def __init__(self, cfg: VOLossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def _abs_pose_loss(
        self,
        T_pred: torch.Tensor,
        T_gt: torch.Tensor,
        scale_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        t_pred, R_pred = T_pred[..., :3, 3], T_pred[..., :3, :3]
        t_gt, R_gt = T_gt[..., :3, 3], T_gt[..., :3, :3]

        # If a sequence lacks calibrated metric scale, normalize translations per-sequence
        if scale_valid is not None and not bool(scale_valid.all()):
            norm_pred = t_pred.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-4)
            norm_gt = t_gt.norm(dim=-1, keepdim=True).mean(dim=-2, keepdim=True).clamp(min=1e-4)
            mask = scale_valid.view(-1, 1, 1)
            t_pred = torch.where(mask, t_pred, t_pred / norm_pred)
            t_gt = torch.where(mask, t_gt, t_gt / norm_gt)

        l_t = F.huber_loss(t_pred, t_gt, delta=0.1)
        l_R = (R_pred - R_gt).pow(2).sum(dim=(-1, -2)).add(1e-8).sqrt().mean()
        return l_t + l_R

    def _pairwise_rel_pose_loss(
        self,
        T_pred: torch.Tensor,
        T_gt: torch.Tensor,
        scale_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute pairwise relative pose loss over all pairs (i, j) within local_window."""
        B, S, _, _ = T_pred.shape
        win = min(self.cfg.local_window, S)

        # Pairwise matrices: [B, S, S, 4, 4]
        T_pred_rel = relative_se3(T_pred.unsqueeze(2), T_pred.unsqueeze(1))
        T_gt_rel = relative_se3(T_gt.unsqueeze(2), T_gt.unsqueeze(1))

        idx = torch.arange(S, device=T_pred.device)
        diff = (idx[:, None] - idx[None, :]).abs()
        pair_mask = (diff > 0) & (diff < win)  # [S, S]
        if not pair_mask.any():
            return T_pred.new_tensor(0.0)

        t_pred_rel = T_pred_rel[..., :3, 3]
        t_gt_rel = T_gt_rel[..., :3, 3]
        mask_f = pair_mask.unsqueeze(0).expand(B, -1, -1)

        # Normalize relative translations per sequence when metric scale is unavailable
        if scale_valid is not None and not bool(scale_valid.all()):
            pm = pair_mask.unsqueeze(0).unsqueeze(-1).to(t_pred_rel.dtype)
            denom = pm.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
            s_pred = (t_pred_rel.norm(dim=-1, keepdim=True) * pm).sum(dim=(1, 2), keepdim=True) / denom
            s_gt = (t_gt_rel.norm(dim=-1, keepdim=True) * pm).sum(dim=(1, 2), keepdim=True) / denom
            sv = scale_valid.view(B, 1, 1, 1)
            t_pred_rel = torch.where(sv, t_pred_rel, t_pred_rel / s_pred.clamp(min=1e-4))
            t_gt_rel = torch.where(sv, t_gt_rel, t_gt_rel / s_gt.clamp(min=1e-4))

        rot_err = geodesic_rotation_error(T_pred_rel[..., :3, :3], T_gt_rel[..., :3, :3])  # [B, S, S]
        trans_err = (t_pred_rel - t_gt_rel).abs().sum(dim=-1)  # [B, S, S]

        # Extra penalty for false translation during pure in-place quadruped rotations
        gt_step = T_gt_rel[..., :3, 3].norm(dim=-1)
        is_pure_rot = gt_step < self.cfg.pure_rot_thresh_m
        if scale_valid is not None:
            is_pure_rot = is_pure_rot & scale_valid.view(B, 1, 1)
        trans_w = torch.where(
            is_pure_rot,
            torch.full_like(gt_step, self.cfg.pure_rot_trans_weight),
            torch.ones_like(gt_step),
        )

        pair_loss = rot_err + self.cfg.lambda_rel_trans * trans_w * trans_err
        return pair_loss[mask_f].mean()

    def _conf_depth_loss(
        self,
        depth_pred: torch.Tensor,
        depth_gt: torch.Tensor,
        teacher_conf: torch.Tensor,
        scale_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Mask out uncalibrated (non-metric) sequences and low-conf/invalid/NaN pixels
        # using torch.where so 0.0 * NaN never leaks into gradients or loss.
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
        T_gt = batch["pose_c2w_metric"].float()
        scale_valid = batch.get("scale_valid")
        pose_list = outputs["pose9d_list"]
        assert isinstance(pose_list, list)

        l_abs = T_gt.new_tensor(0.0)
        l_rel = T_gt.new_tensor(0.0)
        weights = self.cfg.iter_weights
        iter_w = [weights[i] if i < len(weights) else 1.0 for i in range(len(pose_list))]
        w_sum = max(sum(iter_w), 1e-8)

        for w_i, pose9d in zip(iter_w, pose_list):
            T_pred = se3_from_t_rot6d(pose9d.float())
            l_abs = l_abs + (w_i / w_sum) * self._abs_pose_loss(T_pred, T_gt, scale_valid)
            l_rel = l_rel + (w_i / w_sum) * self._pairwise_rel_pose_loss(T_pred, T_gt, scale_valid)

        total = self.cfg.lambda_abs_pose * l_abs + self.cfg.lambda_rel_pose * l_rel
        metrics: Dict[str, torch.Tensor] = {
            "loss_abs_pose": l_abs.detach(),
            "loss_rel_pose": l_rel.detach(),
        }

        if "depth" in outputs and "depth_metric" in batch:
            depth_gt = batch["depth_metric"].float()
            conf_gt = batch.get("depth_conf", torch.full_like(depth_gt, 2.0)).float()
            l_depth = self._conf_depth_loss(outputs["depth"].float(), depth_gt, conf_gt, scale_valid)
            total = total + self.cfg.lambda_depth * l_depth
            metrics["loss_depth"] = l_depth.detach()

        if (
            self.cfg.lambda_token_distill > 0.0
            and "student_special_proj" in outputs
            and "teacher_special" in batch
        ):
            stu = F.normalize(outputs["student_special_proj"].float(), dim=-1)
            tea = F.normalize(batch["teacher_special"].detach().float(), dim=-1)
            l_tok = (1.0 - (stu * tea).sum(dim=-1)).mean()
            total = total + self.cfg.lambda_token_distill * l_tok
            metrics["loss_token_distill"] = l_tok.detach()

        metrics["loss_total"] = total
        return metrics
