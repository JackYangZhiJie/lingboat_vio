# 06 · 真里程计运行时（Streaming Odometry）

> 目标产出：**一条连续、因果、米制的位姿流** $T^{w}_{k}\in SE(3)$，$k=0..N-1$，
> 可算速度、可画轨迹、可喂 `local_costmap`。
>
> 本文先给出「现有代码是否偏离该目标」的逐模块审计，再给出已实现的运行时与用法。

---

## 1. 审计结论（先说结果）

**现有代码没有偏离方向，但之前停在“产指标”而不是“产里程计”。** 三块拼图：

| 拼图 | 之前 | 现在 |
|---|---|---|
| 每帧 6DoF 米制位姿 | ✅ 网络已具备（9D head） | ✅ |
| **跨 clip 连续**（世界系不重置） | ❌ 每段 clip 原点归零 | ✅ **本次实现** |
| 因果性（只看过去帧） | ⚠️ 整段 forward，未约束 | ✅ **本次实现**（`stride=1` 严格可证） |
| 在线增量推理（`step()`） | ❌ | ✅ **P1 已完成**（KV 缓存，与整段前向数值等价） |
| 全模型 ONNX | ❌ 只导 backbone | ⏳ P2 |

### 1.1 逐模块审计

| 模块 | 现状 | 对真里程计的意义 | 判定 |
|---|---|---|---|
| `models/gct_small_vo.py` | 5 通道输入 → 102 token → 8 层 → `pose9d = [t(3,m), rot6d(6)]` | 每帧 6DoF **米制**位姿的唯一来源 | ✅ 必需且正确 |
| `models/gca_mask.py` | 三级因果：4 anchor 双向 / 16 帧滑窗 / 512 轨迹特殊 token | 因果性的结构基础（不看未来帧） | ✅ 正确 |
| `models/rope.py` | `FrameRoPE2D` + `VideoRoPE3D`（`max_frames=1024`） | 长流位置编码，支持长时间运行 | ✅ 正确 |
| `models/dinov2_vits.py` | DINOv2-S/14 + registers，pos_embed 插值 | 每帧特征提取 | ✅ 正确 |
| `data/dataset.py` | foldback 弹跳采样、roll 增广、多分辨率桶 | **仅训练期**有效；推理必须按 `stride=1` 顺序单帧推进 | ⚠️ 仅供训练，已隔离 |
| `losses/vo_loss.py` | abs + pairwise rel + pure-rot 惩罚 + conf 深度 + token 蒸馏 | 监督信号；`scale_valid=False` 时退化为相对几何 | ✅ 正确 |
| `scripts/train/run/train_distill.py` | 课程 / 三损失 / 验证 / best / 裁剪 / 续训 | 产出可用权重 | ✅ 正确 |
| `scripts/dataset/convert/convert_v2_npz.py` | 教师 npz → shard；**已知路线距离 / 米制深度对齐双模式定米制**（无地面高度假设） | 米制尺度的真正来源（$s$） | ✅ 关键环节 |
| `scripts/test/eval/infer_sequence.py` | 单 clip 导出 + GT 切片 | 出指标用，**不是**里程计 | ✅ 保留（改称“单段评测”） |
| `scripts/test/eval/eval_se3_metric.py` | 严格 SE(3) ATE / 尺度 / RPE，无 Sim(3) | 验收口径 | ✅ 正确 |
| `runtime/ring_kv_engine.py` | 三级槽位环形 KV（`[0:408)` anchor / `[408:2040)` 滑窗 / `[2040:5112)` 轨迹） | 增量推理的参考实现（单测覆盖） | ✅ 由 `models/incremental.py` 等价实现并接线 |
| `models/incremental.py` | `stream_step(..., commit_kv=False)` + `commit_step_kv`：支持**关键帧静止冻结 KV** | **吞吐主升 + 静止防冲刷**（P1） | ✅ 已实现并验证 |
| `geometry/metric_scale.py` | 视角无关米制标定（已知路程 / 米制深度中位数）+ 固定外参 `scale_factor` | 无地面假设的通用米制尺度 | ✅ 已重构 |
| `scripts/train/model/export_edge.py` | 只导 `model.backbone` | 上板缺 aggregator + pose head | ⚠️ 不完整 → P2 |
| `configs/camera_calib.yaml` | 内参 + `T_base_cam` + runtime 阈值 | 部署契约齐备（`T_base_cam` 尚未被使用） | ✅ 可用 |
| `docs/01~05` | 架构 / 数据 / 训练 / 部署 / 2.0 | 方向一致 | ✅ |

### 1.2 唯一“容易跑偏”的点（已在代码里规避）

教师的 `poses_c2w` 处在**每段序列各自任意**的世界系里（`scene_scale="arbitrary"`）。
如果直接把多段 clip 的预测位姿首尾相接，会在每个边界跳一次。

`StreamingVO` 用 `inv(T_local[0])` 消掉这个任意原点：

$$T^{w}_{i} = T^{w}_{s}\cdot \underbrace{\left(T^{\text{local}}_{0}\right)^{-1} T^{\text{local}}_{i-s}}_{\text{纯相对几何}}$$

其中 $s$ 是当前窗口起始帧，$T^w_s$ **在帧 $s$ 到达时就已求出**。因此轨迹是“累加上去”的，不会被重置。

---

## 2. 运行时数学

### 2.1 端锚定滑窗（end-anchored sliding window）

```mermaid
sequenceDiagram
    participant F as 帧流
    participant W as 窗口 [t-W+1 .. t]
    participant N as 网络
    participant T as 世界轨迹
    F->>W: 帧 t 到达
    W->>N: [1, S, 5, H, W]（末帧 = t）
    N->>W: pose9d[0..S-1]（窗口自身坐标系）
    W->>T: T_w[t] = T_w[s] · inv(T_l[0]) · T_l[t-s]
    Note over T: 帧 s 的世界位姿已知 → 直接续上，不重置原点
```

* 帧 0 锚定在单位阵（$T^w_0 = I$），与 `eval_se3_metric` 的“只对齐原点”口径一致。
* 每帧最多用过去 `window` 帧，**永远不看未来帧**。

### 2.2 因果性契约

| `stride` | 语义 | 因果性 | 计算量 |
|---|---|---|---|
| **1**（默认） | 每帧触发一次窗口，窗口末帧 = 当前帧 | **严格**：删掉未来帧，历史位姿逐位不变（单测已证） | 每帧 1 次 window forward |
| >1 | 攒 `stride` 帧再跑一次窗口 | 不偷看未来，但结果与分块边界有关 | 计算量 ÷ `stride` |

> 需要“可复现的里程计日志”就用 `stride=1`；需要吞吐（离线批处理长视频）再用 `stride=4/8`。

### 2.3 漂移是**累积**的（这是 VO 的正常属性）

单窗口误差 $\varepsilon$ 会随窗口数线性累加到 (RMS) $\approx \varepsilon\sqrt{K}$。
所以 `run_odometry.py` 除了总 ATE，还打印**漂移曲线**（25/50/75/100% 处 ATE），
用来区分“一开始就错”（尺度问题）与“越跑越偏”（累积漂移问题）。

---

## 3. 用法

### 3.1 有真值的 shard（出指标 + 轨迹）

```bash
python scripts/test/odometry/run_odometry.py \
    --ckpt  outputs/gct_small_vo_v1/stage2/best.pt \
    --shard data/processed/shard_0012.npz \
    --window 32 --stride 1 \
    --out-dir outputs/odom/shard_0012 --plot
```

### 3.2 只有图片（真实机器人 / 手机视频）

```bash
python scripts/test/odometry/run_odometry.py \
    --ckpt  outputs/gct_small_vo_v1/stage2/best.pt \
    --images ~/Program/lingbot_mono_vo/data/frames/seq_0000 \
    --calib configs/camera_calib.yaml --fps 10 \
    --window 32 --stride 1 \
    --out-dir outputs/odom/seq_0000 --plot
```

`--calib` 里的内参会按图片真实分辨率自动缩放（`fx·w/W`、`cx·w/W`），
所以同一份标定可以喂任意分辨率的帧。

### 3.3 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--window` | 32 | 每窗帧数。**不要超过训练时最长的 `seq_len_end`**（stage1=32，stage2=128） |
| `--stride` | 1 | 见 §2.2 |
| `--height/--width` | 配置中间桶（252×448） | 必须 14 与 4 的倍数 |
| `--depth` | off | 顺带解出新帧的米制深度（略增延迟） |
| `--max-frames` | 全部 | 先跑几十帧验证链路，再跑全量 |

### 3.4 性能参考（RTX 5070 Ti，252×448）

| mode | window | 每帧计算量 | 估算吞吐 | 备注 |
|---|---|---|---|---|
| `window` | 16 | 1 个 16 帧窗口 | ~8–12 fps | 基线 |
| `window` | 32 | 1 个 32 帧窗口 | ~4–6 fps | stage2 常用 |
| **`incremental`** | — | **1 帧 backbone + 1 帧 attention** | **~30–60 fps（估算）** | P1 新路径 |

CPU 代理实测（embed 384 / depth 8 / 102 token / window=8 / 84×140）：

```
window      :   1.50s  forwards=12  (8.00 frames/s)
incremental :   0.52s  forwards=11  (23.17 frames/s)
speedup     : 2.89x
```

窗口越大收益越大（`window=32` 理论接近 4–8×）：`window` 模式每帧重算整个窗口，
`incremental` 每帧只算自己。

### 3.5 两种模式怎么选

| 场景 | 用哪个 | 理由 |
|---|---|---|
| 交付/评测（要可复现） | `--mode incremental` | 与整段前向数值等价（单测 <1e-4），且最快 |
| 临时对照/旧结果复现 | `--mode window` | 保留旧行为，便于回归对齐 |
| 序列长于 `rope_max_frames`(默认 1024) | 两者均可 | `incremental` 会自动分段重锚，轨迹保持连续 |

---

## 4. 产物

`--out-dir` 下四个文件：

| 文件 | 内容 | 用途 |
|---|---|---|
| `trajectory.npz` | `pose_c2w_metric [N,4,4]` + `timestamps [N]` + `path_length_m`（开 `--t-base-cam` 时另有 `pose_base2world_metric`） | 直接喂 `scripts/test/eval/eval_se3_metric.py` 或 numpy 分析 |
| `trajectory.csv` | `frame,t,x,y,z,qx,qy,qz,qw,speed_mps` | Excel / 肉眼检查 / 速度分析 |
| `trajectory.tum` | `t tx ty tz qx qy qz qw`（相机系） | `evo`、SLAM benchmark 工具链 |
| `trajectory_base.tum` | 同上，但已乘 `inv(T_base_cam)` → base_link 系 | ROS `local_costmap`、导航 |
| `trajectory_summary.json` | 帧数、路径长度、window/stride、吞吐、`se3_metric`、`drift_curve`，以及 `ckpt_sha256_16` / `config_sha256_16` / `git_commit` | 写报告 / 回归对比 / 追责 |
| `trajectory.png` | 俯视 X–Z 轨迹（`--plot`） | 直观看漂移 |

批量生产用 `scripts/test/odometry/batch_odometry.py`（同一引擎 + 汇总表），完整执行清单见
**[00_simple_pipeline.md](./00_simple_pipeline.md)**。

终端输出示例（合成冒烟数据，权重只有 2 步，只看格式）：

```
[odom] device=cpu window=4 stride=1 hw=(84, 112)
[data] shard seq_000000.npz: 8 frames, canvas (84, 112)
[odom] 8 poses, 8 window forward(s), 0.09s (90.05 fps)

=== Strict SE(3) metric (no scale alignment) ===
  ATE RMSE        : 0.4309 m
  path length     : pred 1.505 m / gt 0.350 m
  scale error     : 330.13 %
  RPE trans / rot : 0.2292 m / 10.409 deg

=== Drift curve (ATE at trajectory fraction) ===
   25%  frames=   2  ATE=0.1287 m  scale=165.71 %
   50%  frames=   4  ATE=0.2377 m  scale=285.81 %
  100%  frames=   8  ATE=0.4309 m  scale=330.13 %
```

---

## 5. 验收标准

| 指标 | 阈值（架构师口径） | 含义 |
|---|---|---|
| `scale_error_pct` | **< 5%** | 米制尺度对齐（这是“真米制”的硬指标） |
| `ate_se3_m / gt_length_m` | **< 5%** | 不做 Sim(3) 缩放的位置误差 |
| `rpe_rot_deg` | **< 0.5°** | 帧间旋转精度（机械狗原地转 360° 的关键） |
| 漂移曲线斜率 | 后 25% 与前 25% ATE 增量接近线性 | 不出现“突然跳变”（跳变 = 拼接错） |

**出问题的典型症状**：

| 症状 | 病因 | 处置 |
|---|---|---|
| 轨迹整体缩小/放大比例恒定 | 尺度 $s$ 估错 | 查 `convert_v2_npz.py` 的 `[scale] valid/inlier` |
| 每 `window` 帧出现一次跳变 | 锚点接错 / `window` 超过训练长度 | 降 `window`，确认 `stride=1` |
| 越跑越偏、旋转单调累积 | 正常 VO 漂移 | 需回环或 IMU 融合，不是 bug |
| ATE 抖动剧烈但路径长度接近 | 单帧尺度噪声或 `max_segment_frames` 超过训练长度 | 设置 `--max-segment-frames 24`（匹配 Stage-1 训练长度）并检查相机内参 |

---

## 6. 代码位置与测试

| 文件 | 内容 |
|---|---|
| `src/lingbot_mono_vo/runtime/streaming_vo.py` | `StreamingVO`（端锚定滑窗 + 世界系累加）、`StreamingConfig` |
| `src/lingbot_mono_vo/runtime/trajectory.py` | 四元数转换、`path_length`、`speeds`、`save_trajectory`、`to_tum` |
| `scripts/test/odometry/run_odometry.py` | CLI：shard / images → 连续轨迹 + 指标 + 漂移曲线 |
| `tests/test_streaming_vo.py` | 用「回放型」假网络验证：与真值一致、边界无跳变、**截断不变性（因果性）**、stride 分块、配置校验 |

```bash
pytest tests -q          # 21 passed（含 10 项流式里程计单测）
```

> 单测里的假网络会精确回放一条合成圆周轨迹，因此测的是**流式数学本身**
> （锚点复合、世界系累加、因果性），与权重好坏无关——这是能定位 bug 的关键。

---

## 7. 待办（按优先级）

| # | 工作 | 收益 | 说明 |
|---|---|---|---|
| ~~P1~~ | ~~把 `FixedRingKVCache` 接入 `GCTSmallVO`~~ | ✅ **已完成** | 新增 `models/incremental.py`（`stream_step` + `StreamState`），`--mode incremental` 即用；与整段前向数值等价（`tests/test_incremental.py` 7 项，含相机头 trunk 的因果 KV） |
| **P1** | 接入 `GroundScaleLock` | 长时米制尺度不漂 | 已实现，只需在 `StreamingVO` 里对 `t` 乘 $\gamma$ |
| **P2** | 全模型 ONNX（backbone+aggregator+head，含 KV cache 输入输出） | 上 Orin / Ultra 5 | 依赖 incremental（已完成），可开始 |
| **P2** | ROS2 节点：`/odom` + `T_base_cam` 变换 | 直接接 `local_costmap` | `configs/camera_calib.yaml` 已备好外参 |

---

## 8. 一句话总结

> **`streaming_vo.py` 把“每段 clip 的位姿快照”变成了“一条连续米制位姿流”，
> 并用单测把因果性钉死；剩下的 P1/P2 是“更快”和“更省”，不是“对不对”。**
