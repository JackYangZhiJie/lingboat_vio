# 03. 知识蒸馏、损失函数与渐进式训练方案

## 1. Teacher 伪真值提取（LingBot-Map 2.0 流程）

> **2026-12 更新**：`LingbotMap` v1 源码树已作废，原方案中「在 `gct_base.py` 的 `forward()` 里挂钩子取 `aggregated_tokens_list[-1][:, :, :6]`」**已不可用**。

**当前流程（2.0 CLI → shard）**

1. 用 2.0 的 `infer.py` 跑视频/抽帧，得到 `outputs/<name>/*.npz` + `manifest.json`（位姿、深度、置信度）；
2. `python scripts/dataset/teacher/probe_v2_repo.py --npz outputs/<name>` 打印真实字段名与形状；
3. `python scripts/dataset/convert/convert_v2_npz.py ...` 转成本项目 shard（自动地面 RANSAC 定米制、深度 1/4 下采样）；
4. `python scripts/dataset/convert/build_manifest.py --npz-dir data/processed` 生成训练清单。

**关于 token 蒸馏**：2.0 推理产物不含 6×2048 聚合 token，故 $\mathcal{L}_{\text{token}}$ 默认关闭（`lambda_token_distill: 0`）。若 `probe_v2_repo.py` 显示 2.0 仓库同时提供可导入的模型包（能挂钩子），则可恢复该项。

**仍然有效的工程细节**
- 天空区域 `depth_conf` 置零：若 2.0 未输出置信度，`convert_v2_npz.py` 会填常数 2.0（等效均匀权重），此时对室外场景建议先跑 sky mask。
- 长视频以重叠窗口（`window≈256, overlap=32`）多次推理，避免显存峰值。
- 所有落盘 shard 均经过 `scale_valid` 门控（RANSAC 内点率 ≥0.25、光心高度 std/median ≤0.08）。

---

## 2. 四项复合蒸馏损失函数

严格遵循 [lingbot-map_paper.pdf](file:///home/yangzhijie/Program/LingbotMap/lingbot-map_paper.pdf) 第 3.3 节验证过的 **C2W 位姿解耦原则**（避免 W2C 下旋转误差放大平移梯度），结合不确定度加权深度与特征蒸馏，总损失定义为：

$$\mathcal{L}_{\text{total}} = \lambda_{\text{abs}}\mathcal{L}_{\text{abs-pose}} + \lambda_{\text{rel}}\mathcal{L}_{\text{rel-pose}} + \lambda_{\text{depth}}\mathcal{L}_{\text{conf-depth}} + \lambda_{\text{token}}\mathcal{L}_{\text{token-distill}}$$

推荐默认权重：$\lambda_{\text{abs}} = 1.0,\ \lambda_{\text{rel}} = 2.0,\ \lambda_{\text{depth}} = 0.5,\ \lambda_{\text{token}} = 0.2$。

> **2.0 路线注意**：teacher 不产出 6×2048 token，训练时该项自动跳过；请在 `configs/train_distill.yaml` 显式设 `lambda_token_distill: 0`，实际生效为**三项损失**（abs-pose / rel-pose / conf-depth）。

### 2.1 C2W 绝对米制位姿损失 $\mathcal{L}_{\text{abs-pose}}$
对序列内每帧 $i \in \{1, \dots, N\}$，当 `scale_valid == True` 时直接监督真实米制光心坐标 $\mathbf{c}_i \in \mathbb{R}^3$ 与连续旋转表示（6D 旋转或单位四元数 $\mathbf{q}_i$）（且对 [CameraCausalHead](file:///home/yangzhijie/Program/LingbotMap/lingbot_map/heads/camera_head.py) 的 2 次迭代输出按 $0.5, 1.0$ 加权监督）：
$$\mathcal{L}_{\text{abs-pose}} = \frac{1}{N}\sum_{i=1}^{N} \left( \|\hat{\mathbf{c}}_i - \mathbf{c}_i^{\text{metric}}\|_{\text{Huber}} + \|\hat{\mathbf{R}}_i - \mathbf{R}_i\|_F \right)$$
*(若某手机采集片段 `scale_valid == False`，则先将预测与真值各自除以序列均方根步长做无尺度归一化后再计算该项。)*

### 2.2 局部滑窗全成对相对位姿损失 $\mathcal{L}_{\text{rel-pose}}$（核心抗漂移项）
论文消融实验（Table 6）证明，去掉滑窗成对相对约束会导致帧间旋转误差恶化 `2.4 倍`。在局部因果滑窗 $k=16$ 内遍历所有帧对 $(i, j)$，令相对变换 $\mathbf{T}_{ij} = \mathbf{T}_i^{-1}\mathbf{T}_j$：
$$\mathcal{L}_{\text{rel-pose}} = \frac{1}{k(k-1)} \sum_{\substack{i \neq j \\ i,j \in \mathcal{W}_k}} \Bigl( \arccos\frac{\text{tr}(\hat{\mathbf{R}}_{ij}^\top \mathbf{R}_{ij}) - 1}{2} + \beta_{\text{trans}} \|\hat{\mathbf{t}}_{ij} - \mathbf{t}_{ij}^{\text{metric}}\|_1 \Bigr)$$
对于机械狗**原地纯旋转片段**（$\|\mathbf{t}_{ij}^{\text{metric}}\|_2 < 0.01\text{ m}$），额外给平移项乘以 $3\times$ 惩罚系数，迫使网络在零视差急转弯时平移输出严格收敛至 `0`。

### 2.3 Teacher 置信度加权米制深度损失 $\mathcal{L}_{\text{conf-depth}}$
利用 Teacher 给出的置信度图 $W_i = \text{clip}(\Sigma_i^{\text{teacher}} - 1.0, 0, 5.0)$ 作为像素级软掩码（自动过滤天空、玻璃反光、运动残影与遮挡边缘）：
$$\mathcal{L}_{\text{conf-depth}} = \frac{1}{\sum W_i + \epsilon} \sum_{i, u, v} W_i(u,v) \Bigl( |\hat{D}_i - D_i^{\text{metric}}| + |\nabla \hat{D}_i - \nabla D_i^{\text{metric}}| \Bigr)$$

### 2.4 特殊上下文 Token 余弦蒸馏损失 $\mathcal{L}_{\text{token-distill}}$
在学生模型的 6 个特殊 Token $\mathbf{Z}_i^{\text{stu}} \in \mathbb{R}^{6 \times 384}$（最后一层拼接后为 `768` 维）上挂载一个**仅训练期存在、部署时丢弃**的线性投影头 $\phi: \mathbb{R}^{768} \to \mathbb{R}^{2048}$，对齐 Teacher 的全局几何运动状态：
$$\mathcal{L}_{\text{token-distill}} = \frac{1}{6N} \sum_{i=1}^{N} \sum_{m=1}^{6} \left( 1 - \cos\bigl(\phi(\mathbf{Z}_{i,m}^{\text{stu}}),\ \text{sg}(\mathbf{Z}_{i,m}^{\text{teacher}})\bigr) \right)$$

---

## 3. 训练课程与机械狗专项数据增广

### 3.1 权重初始化与训练后端
- **训练注意力后端**：训练时启用 `GCTStream(..., use_sdpa=True, use_gradient_checkpoint=True)`（FlashInfer 分页缓存仅用于 `no_grad` 推理，PyTorch 原生 `SDPA` / `CausalAttention` 支持完整反向传播与 `bf16` 混合精度）。
- **权重初始化**：`patch_embed`（3→5 通道扩展）由官方 `dinov2_vits14_reg4_pretrain.pth` 初始化，已用 `scripts/train/model/verify_backbone.py` 验证 **0 缺失**；`AggregatorStream` 的 `frame_blocks` / `global_blocks` 为随机初始化（原「从 teacher 继承聚合器权重」的做法随 v1 源码树退役而不可用）。

### 3.2 两阶段渐进序列长度课程（Progressive View Curriculum）
直接在百帧序列上从零训位姿头容易因早期帧误差传递导致梯度发散，采用两阶段课程（单台 24GB RTX 3090/4090 即可训练）：

| 阶段 | 序列长度 $S$ | 数据组成 | 学习率 (`AdamW`) | 训练目标 |
| :--- | :---: | :--- | :---: | :--- |
| **Stage 1：广域短程预热** | `16 帧` $\to$ `32 帧` | 80% 手机多分辨率 + 10% 公开集 + 10% 真狗 | 主干 `5e-5`，其余 `2e-4` | 快速收敛双帧/短窗视差、6D 旋转、Ray Map 焦距解耦与米制深度 |
| **Stage 2：长程抗漂移与真狗定标** | 线性拉长 `32` $\to$ **`128 帧`**（局部窗 $k \in [8, 16]$ 随机采样） | 40% 手机低视角 + **50% 真狗实采** + 10% 公开集 | 整体余弦退火 `1e-4` $\to$ `1e-6` | 训练 Trajectory Memory + 3D Video RoPE 长程记忆，精准锁定狗端米制尺度 |

### 3.3 采样与机械狗退化模拟增广
1. **多尺度随机分辨率训练（Multi-Scale Random Resolution）**：每个训练 Batch 随机从多档分辨率桶（`336×196`、`448×252`、`504×280`、`672×392`）中抽取一个尺寸并同步重算 5 通道 Ray Map，使训练出的单一权重在部署时可按硬件算力无缝切换分辨率档位。
2. **Foldback 正反向变步长采样器**：采样步长在 `stride ∈ {1, 2, 3, 4}`（对应 60Hz 视频的 60/30/20/15 FPS 运动速度）间随机抽取；触及片段末尾时反向并换新步长折返，彻底消除“永远向前走”的运动先验偏置。
3. **光度与共抖动（Co-Jittering）**：30% 概率整段序列共享同一组亮度/对比度/色温剧变，70% 概率逐帧独立随机曝光扰动（模拟机械狗从阳光室外冲进昏暗楼道时相机自动曝光 AE 跳变）。
4. **踏步冲击模糊模拟**：以 25% 概率在随机单帧施加 `5~11 px` 方向性线性运动模糊核（Motion Blur）+ 随机面内小角度滚转微扰（`±5°` 同步旋转图像、Ray Map 与真值 C2W 外参），提升落脚冲击帧的鲁棒性。

---

### 3.4 验证与检查点策略（`scripts/train/run/train_distill.py`）

- **验证**：每 `checkpointing.val_every_steps` 步，在 `data.val_manifest` 上跑 `checkpointing.val_batches` 个 batch（固定 `seq_len_start` + 首个分辨率桶，保证各次可比），输出 `abs / rel / depth / total` 四项。
- **最优权重**：验证 `loss_total` 创新低时写 `best.pt`（含 `model / step / best_val`）。
- **滚动存档**：每 `save_every_steps` 步写 `latest.pt` 与 `step_XXXXXXX.pt`，并按 `keep_last_k` 删除最旧的 step 档；`latest.pt` 与 `best.pt` **永不删除**。
- **续训**：`--resume` 会恢复 optimizer、`step` 与 `best_val`，不会把最优记录清零。
- **上 GPU 前的冒烟**：`python scripts/dataset/convert/make_smoke_shard.py && python scripts/train/run/train_distill.py --model-config configs/model_smoke.yaml --train-config configs/train_smoke.yaml --stage stage1`（CPU 约 1 分钟，已验证 11 项单测 + 2 步训练通过）。

---

## 4. 严苛米制评测标准（`scripts/test/eval/eval_se3_metric.py`）

v1 的 `LingbotMap/benchmark` 已随源码树退役，评测改为本仓库自带的 **`scripts/test/eval/eval_se3_metric.py`**，口径与原设计一致：
- **强制 `correct_scale=False`**：仅做起始原点 `SE(3)` 刚体对齐，禁止 `Sim(3)` 事后缩放作弊；
- 直接输出 ATE(SE3)、里程尺度误差 %、RPE 平移/旋转。

```bash
python scripts/test/eval/eval_se3_metric.py \
    --pred-npz outputs/eval/pred.npz \
    --gt-npz   data/processed/gt.npz
```
- **上线验收红线指标**：
  1. **尺度误差（Scale Error）**：100 米连续行走真实里程与预测里程总长偏差 **$< 3\%$**；
  2. **相对位姿误差（RPE @ 1m）**：平移误差 **$< 2.5\%$**，旋转误差 **$< 0.8^\circ/\text{m}$**；
  3. **原地 360° 纯旋转测试**：连续旋转 3 圈后，累计航向角偏差 **$< 3^\circ$**，虚假平移漂移 **$< 0.08\text{ m}$**；
  4. **推理帧率与内存**：Orin Nano / Core Ultra 5 335 上稳定 **$\ge 30\text{ Hz}$**，总内存占用 **$< 400\text{ MB}$**。
