# 14. 训练瓶颈排查与调优方案（简洁版）

针对「训练 33 万步，里程计仍远差真值」的实测代码审计结论（按优先级排序）：

## 1. 真正卡住精度的 4 个根因

| 级别 | 问题位置 | 现象与原因 | 推荐修复 |
|---|---|---|---|
| **P0** | `src/lingbot_mono_vo/data/dataset.py` + `vo_loss.py` | **位姿未重锚定到第 0 帧**：实测 shard 起点非原点（如 `t0=[-5.6, 0.4, 0.9]m`、NED 朝向、跨度 `>115m`），但 `empty_pose` 从原点单位阵出发，`L_abs_pose` 强迫单目网络猜不可观的绝对世界坐标，淹没真正可观的相对运动。 | 将每段 clip 的 `pose_t` 左乘 `inv(T[0])` 对齐首帧相机系（或短期先用调优配置将 `lambda_abs_pose` 降至 `0.2`、`lambda_rel_pose` 提至 `3.0`）。 |
| **P0** | `scripts/train/run/train_distill.py` | **无学习率退火（只有 warmup）**：warmup 后恒定高 LR 跑到 50 万步，导致 `best.pt` 停在 `194,400` 步后空转震荡。 | 短期用调优配置降 LR 切 `stage2` 续训；长期加 `CosineAnnealingLR`。 |
| **P0** | `scripts/train/run/train_distill.py`（版本风险） | `total_steps` 先被 `warmup_steps` 引用、后赋值（若服务器跑同版本会 `UnboundLocalError`）。 | 将 `total_steps = int(stage_cfg["steps"])` 上移到 `warmup_steps` 前。 |
| **P1** | `src/lingbot_mono_vo/losses/vo_loss.py` | **线性 L1 深度损失未截断**：实测 shard 含 `0~199.9m` 深度（中位数仅 `1.4m`），远景像素梯度权重是近景的百倍。 | 裁剪深度（如 `≤50m`）或改 log-depth L1；短期先将 `lambda_depth` 降至 `0.25`。 |
| **P1** | `train_resolutions` / `camera_calib.yaml` | 1:1 图像（`640×640`）被中心裁成 16:9 丢掉 ~44% 垂直视野；`camera_calib.yaml` 若仍是 `fx=615, h=0.32` 占位值也会严重失真。 | 增加近正方形分辨率桶；实车/视频推理前务必填写真实内参和离地高度。 |
| **P2** | `configs/train_distill.yaml` | `val_batches: 4` 噪声大；`lambda_token_distill: 0.2` 对 2.0 教师无效（无 token）。 | `val_batches` 提到 `16`；`lambda_token_distill` 置 `0.0`。 |

## 2. 立即可执行的 3 步调优方案

```bash
# 1) 一键诊断当前仓库、配置、日志与真实 shard
python scripts/train/monitor/diagnose_vo_bottleneck.py --stage stage1

# 2) 生成保守调优配置（不会覆盖原 configs/train_distill.yaml）
python scripts/train/monitor/diagnose_vo_bottleneck.py --stage stage1 --write-config configs/train_distill_tuned.yaml

# 3) 从现有 best.pt 低 LR 切 stage2 续训（先用 --eval-val 确认 best.pt 当前基线）
python scripts/train/run/train_distill.py --train-config configs/train_distill_tuned.yaml \
  --stage stage2 --resume outputs/gct_small_vo_v1/stage1/best.pt --log-file logs/stage2_tuned.log
```

> **提示**：如果你决定修复 P0（在 `dataset.py` 对 clip 做首帧对齐 `inv(T[0]) @ T`），因为监督目标坐标系变了，旧权重需要重新微调（建议低 LR 从 `best.pt` 温启动或从头快速跑 `2w~5w` 步验证收敛曲线是否骤降）。

## 3. WebUI 入口

打开 `python scripts/webui/backend/server.py --open` → **「2. 训练管理」** → **「瓶颈诊断与调优建议」** 卡片：
- 点击 **「一键诊断」**：秒级展示 P0/P1/P2 问题清单与修复建议
- 点击 **「终端运行完整诊断」**：在底部控制台查看 shard 抽检数值与 `abs / rel / depth` 拆解
- 点击 **「生成调优配置」**：自动输出 `configs/train_distill_tuned.yaml`（不覆盖原配置）
