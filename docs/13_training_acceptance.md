# 13. 训练验收标准（简洁版）

只看 **5 项指标**，用一条命令直接给出结论：`未达标 / 最低可用 / 正常可用 / 训练成功 / 需回滚`。

## 1. 判定表

| 指标 | 最低可用（能跑通） | 正常可用（可交付） | 训练成功（可停训） | 来源 |
|---|---|---|---|---|
| 训练步数 `step`（当前 / 最优） | `≥ 10,000` | `≥ 10,000` | `≥ 10,000` | 当前=`run_state.json`/`step_*.pt`/日志；最优=`best.pt` |
| 尺度误差 `scale_error_pct` | `< 20%` | **`< 5%`** | **`< 3%`** | `batch_summary.json` / `trajectory_summary.json` |
| 轨迹误差 `ATE / GT` | `< 15%` | **`< 5%`** | **`< 3%`** | 同上（严格 SE(3)，不做 Sim(3) 缩放） |
| 旋转误差 `rpe_rot_deg` | `< 2.0°` | **`< 0.5°`** | **`< 0.5°`** | 同上 |
| 稳定性 / 收敛 | 无 `NaN/Inf`、`skip=0`、`length_ratio ∈ [0.5, 2.0]` | 同左 | 同左 + 连续 `≥ 5` 次 `[val]` 未创新低（且跨度 `≥ 1,000` step） | `logs/<stage>.log` / `run_state.json` |

> 与仓库现有红线一致：`run_odometry.py` 硬门槛为 `scale < 5%`、`ATE/GT < 5%`、`rpe_rot < 0.5°`；`docs/03` 上线红线为 100m 连续行走尺度 `< 3%`。

## 2. 决策规则（3 句话）

- **回滚 / 排查**：出现 `NaN/Inf`、`skip > 0` 或验证集连续发散 → 回滚到上一个正常 `best.pt`，查脏 shard / OOM / 学习率。
- **继续 / 退火**：未达 **正常可用** 且还在下降 → 继续训；若 `stage1` 已平台化仍未达标 → 切 `stage2` 降 LR 退火（或查内参/标定/数据）。
- **停止训练**：已达 **训练成功**（或已达 **正常可用** 且进入平台期）→ 立即停训，锁定 `best.pt` 交付。

## 3. 一键命令

```bash
# 快速体检（秒级，读取现有 best.pt / run_state.json / logs / 已有验证报告）
python scripts/train/monitor/check_train_status.py --stage stage1

# 先跑独立验证集，再出正式结论（推荐里程碑验收时使用）
python scripts/train/monitor/check_train_status.py --stage stage1 --eval-val

# 输出 JSON（供脚本/CI/WebUI 使用）
python scripts/train/monitor/check_train_status.py --stage stage1 --json
```

退出码：`0` = **正常可用 / 训练成功**；`1` = **未达标 / 最低可用 / 待评测 / 需回滚**。

## 4. WebUI 使用

打开 `python scripts/webui/backend/server.py --open` → 进入 **「2. 训练管理」**：

- 页面会自动加载并显示当前阶段的 **训练验收判定卡片**（等级徽章、一句话建议、5 项指标表）。
- 点击 **「快速体检」** 秒级刷新判定；点击 **「跑验证集并判定」** 执行 `check_train_status.py --eval-val`，完成后自动更新卡片。

## 5. 补充提醒

- `lingbot-map-2.0` 不输出 token，`loss_token_distill` 自动跳过；**不要只看 `best_val`**（`val_batches=4` 噪声大），一定要用独立 `val_manifest.json` 跑 `--eval-val`。
- 若有真实真值测试源，可用 `scripts/test/eval/eval_se3_metric.py` 或 `scripts/test/plot/plot_route_map.py` 锚定教师上限；原地 360° 3 圈纯旋转建议抽查位移 `< 0.08m`、航向偏差 `< 3°`（详见 `docs/03`）。
