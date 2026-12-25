# 01. 系统与模型详细架构设计（`GCT-Small-VO`）

## 1. 架构选型依据

针对目标硬件 **Jetson Orin（Nano / NX）** 与 **Intel Core Ultra 5 335（Panther Lake Xe3 核显 + 47 TOPS NPU）**：
1. **为何不直接运行原版 `LingbotMap`（`ViT-L/14`）**：原版参数量约 `1.1B`（BF16 权重 `~2.2 GB`），`518×378` 下单帧计算量约 `1,400 GFLOPs`，显存峰值 `13.2 GB`（见 [benchmark_log.md](file:///home/yangzhijie/Program/LingbotMap/results/benchmark_log.md)）。受限于嵌入式端 `68 ~ 110 GB/s` 的内存带宽，原版仅能运行在 `2~6 FPS` 且耗尽内存。
2. **为何采用同构缩小版 `GCT-Small-VO`**：Orin 与 Ultra 5 335 均原生支持高性能 **FP16 矩阵计算与标准 `ScaledDotProductAttention`（SDPA）**。无需阉割成纯 CNN 或做有损 INT8 位姿量化，直接以**官方 DINOv2-ViT-S/14（Apache-2.0 权重）**为视觉主干、在本仓库内实现同构缩小的 **`GCT-Small-VO`**（`src/lingbot_mono_vo/models/dinov2_vits.py`），既能继承 DINOv2 官方预训练视觉泛化能力，又能保留完整的三级空间记忆与 3D Video RoPE 抗漂移能力。

> **v1 源码已退役（2026-12）**：原方案打算直接复用 `LingbotMap/lingbot_map` 的实现（含 `layers/rope.py`），该源码树已作废，本仓库不再 `import lingbot_map`。学生侧 DINOv2 主干已改为本地实现，并通过「官方权重 0 缺失加载」校验（`scripts/train/model/verify_backbone.py`）。其余条目的落地情况见 **§4 实现清单**，其中 **RoPE 仍需重新落地**。

---

## 2. 端到端数据流与网络结构（一套权重支持多档分辨率）

```text
任意分辨率原始图像 (H_raw × W_raw, RGB) + 相机内参 (fx, fy, cx, cy) [手机可由Teacher估计]
       │
       ▼ 缩放裁剪至多档可选输入分辨率 (336×196 / 448×252 / 504×280 / 672×392) + 拼接归一化相机射线图
输入张量 I'_t: [B, 1, 5, H_in, W_in]  (通道: R, G, B, rx, ry; H_in, W_in 均为 14 的整数倍)
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 模块 1: 多分辨率视觉编码主干 DINOv2-ViT-S/14 (带 4 Registers)            │
│  - patch_size = 14, embed_dim = 384, depth = 12, num_heads = 6          │
│  - pos_embed 支持双三次插值，天然适配多档分辨率 (输出 M = H_p × W_p Tokens)│
│  - [可选 XFeat 式高频旁路]: 3层浅层卷积 (<1.5 GFLOPs) 提取高清角点/边缘细节│
│  - 自适应空间池化 AdaptiveAvgPool2d((8, 12)) + Conv1x1                   │
│    ──► 统一压缩为固定 12×8 = 96 个紧凑空间 Tokens [B, 1, 96, 384]        │
└─────────────────────────────────────────────────────────────────────────┘
       │ 拼接 6 个可学习特殊上下文 Tokens: 1 camera + 4 register + 1 scale
       ▼ 每帧恒定 P = 102 个 Tokens [B, 1, 102, 384] (与输入分辨率完全解耦!)
┌─────────────────────────────────────────────────────────────────────────┐
│ 模块 2: 流式几何上下文聚合器 AggregatorStream-Small (8 组交替注意力)      │
│  - 每组包含:                                                             │
│    1) FrameBlock (帧内双向自注意力 + 2D RoPE, D=384, 6 Heads, head_dim=64)│
│    2) GlobalGCABlock (跨帧因果几何注意力 + 3D Video RoPE, D=384, 6 Heads) │
│    ※ 2D/3D RoPE 已按 2.0 参考实现落地（models/rope.py），见 §4.2          │
│  - 三级固定容量 KV Cache 结构 (显存恒定 ~45 MB):                          │
│    * Anchor Context: 前 4 帧完整 Tokens (4 × 102 = 408, 永不驱逐)        │
│    * Local Window:   最近 16 个关键帧完整 Tokens (16 × 102 = 1632, FIFO) │
│    * Traj Memory:    历史 512 个关键帧仅保留 6 特殊 Tokens (512 × 6 = 3072)│
│  - 非关键帧策略: _skip_append = True (只读取 KV 计算当前位姿，不写入缓存) │
└─────────────────────────────────────────────────────────────────────────┘
       │ 提取第 [1, 3, 5, 7] 组拼接特征 (2*D = 768)
       ├──────────────────────────────────────────────┐
       ▼ (每帧必跑, 30~60 Hz)                          ▼ (仅关键帧按需跑, ~10 Hz)
┌──────────────────────────────┐        ┌─────────────────────────────────┐
│ 模块 3: CameraCausalHead-Small│        │ 模块 4: 轻量 DPTHead-Small       │
│  - 输入 camera_token [B,1,768]│        │  - features = 64 (轻量化融合层)   │
│  - 2 轮 AdaLN 残差迭代精化     │        │  - 输出米制深度 D_t 与置信度 Σ_t  │
│  - 输出 9D 米制 C2W 位姿编码   │        │  - 用途1: 地面高度在线锁死米制尺度 │
│    [tx,ty,tz(m), 6D连续旋转]   │        │  - 用途2: 反投影前向盲区避障点云  │
└──────────────────────────────┘        └─────────────────────────────────┘
```

---

## 3. 核心模块详细设计

### 3.1 跨设备焦距解耦：5 通道归一化相机射线图（Ray Map）
为了支持**手机多分辨率视频 + 机械狗广角相机**混合训练且不混淆物理米制尺度，在输入 RGB（ImageNet 均值方差归一化）后拼接 2 通道像素视线角切向坐标：
$$r_x(u, v) = \frac{u - c'_x}{f'_x}, \quad r_y(u, v) = \frac{v - c'_y}{f'_y}$$
其中 $(f'_x, f'_y, c'_x, c'_y)$ 为缩放裁剪到当前档位输入尺寸（如 `448×252` 或 `504×280`）后的等效内参。同一物理方向在任意分辨率档位下对应的 `(rx, ry)` 坐标完全一致，保证“一套权重跨分辨率推理”的几何不变性。
- **初始化兼容技巧**：将 `DINOv2-ViT-S/14` 第一层 `patch_embed.proj`（`Conv2d(3, 384, kernel_size=14, stride=14)`）扩展为 `Conv2d(5, 384, 14, 14)`——前 3 个输入通道直接复制官方 DINOv2 预训练权重，后 2 个输入通道（`rx, ry`）权重零初始化（Zero-Init），保证训练起点与预训练表征无缝衔接。

### 3.2 类 XFeat 多分辨率前端 + 固定网格自适应池化（Adaptive Spatial Pooling）
- `DINOv2-S/14` 支持任意 `14` 倍数分辨率输入（`pos_embed` 在本仓库 [dinov2_vits.py](../src/lingbot_mono_vo/models/dinov2_vits.py) 中按目标网格做双三次插值，已随 `196×336` / `252×448` 实测通过）。
- 为避免高分辨率（如 `504×280`、`672×392`）导致后端跨帧 GCA 的 KV Cache 与注意力呈 $O(N^2)$ 爆炸，在进入 `AggregatorStream` 前使用 **`AdaptiveAvgPool2d((8, 12))` + `Conv1x1`（+ LayerNorm）** 将任意前端分辨率统一汇聚为固定 **`12×8 = 96` 个空间 Token**（可并联一条 3 层深度可分离卷积高频旁路 `< 1.5 GFLOPs` 注入高清边缘/地砖接缝纹理）。
- **核心收益**：前端分辨率越高、特征越精细，而后端 8 层 GCA 的计算量（恒定 **`~12.5 GFLOPs`**）与 KV Cache 显存（恒定 **`~45 MB`**）与输入分辨率完全解耦！

### 3.3 保持 `head_dim = 64` 以零改动复用 3D Video RoPE
- 原版 `ViT-L` 配置为 `embed_dim = 1024, num_heads = 16` $\implies \text{head\_dim} = 64$。
- 学生版 `GCT-Small-VO` 配置为 `embed_dim = 384, num_heads = 6` $\implies \text{head\_dim} = 64$。
- 由于单头维度依然严格等于 `64`，原 v1 源码 [rope.py](file:///home/yangzhijie/Program/LingbotMap/lingbot_map/layers/rope.py#L279-L461) 中的 `WanRotaryPosEmbed` 可直接复用——**但该源码树已退役**。本仓库保留其接口规格（实数展开、`torch.compile`/ONNX 友好、`fhw_dim = [20, 22, 22]`），需按 §4.2 在本地重新实现。

### 3.4 多分辨率档位算力、显存与帧率核算（同一套 ~48.4M 权重，FP16 ~96.8 MB）

| 档位名称 | 输入分辨率 *(16:9 适配)* | DINOv2-S Patch 数 | 非关键帧总计算量 *(含固定 12.5G GCA)* | Orin NX (16GB) | Orin Nano (8GB) | Core Ultra 5 335 *(NPU+Xe3 GPU)* | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **极速档 (Fast)** | **`336 × 196`** | `24×14 = 336` | **~22 GFLOPs** | ~90 FPS | **~50 FPS** | **~60 FPS** | Orin Nano / 高速小跑 60Hz 追踪 |
| **主力档 (Balanced)** | **`448 × 252`** | `32×18 = 576` | **~31 GFLOPs** | **~65 FPS** | **~35 FPS** | **~45 FPS** | **最推荐日常主力**，兼顾细节与低占用 |
| **高清档 (High)** | **`504 × 280`** *(近原版 518)* | `36×20 = 720` | **~38 GFLOPs** | **~55 FPS** | ~28 FPS | **~35~40 FPS** | 室外大场景 / 远景弱纹理 / 10Hz 精细点云 |
| **超清档 (Ultra)** | **`672 × 392`** | `48×28 = 1344` | **~75 GFLOPs** | **~30 FPS** | ~15 FPS | ~20 FPS | 离线建图 / 复杂室外极限精度模式 |

*(注：所有档位共享同一份 FP16 权重 `~96.8 MB`，环形 KV Cache 恒定 `~45 MB`，整机运行峰值内存均 `< 450 MB`；关键帧触发轻量 `DPTHead-Small` 时额外增加约 `4 GFLOPs`。)*

---

## 4. 落地实现清单（v1 源码退役 → 基于 LingBot-Map 2.0）

原设计假定直接修改 `LingbotMap` v1 源码。该源码树已于 2026-12 作废，下表逐条给出当前落地方式。

### 4.1 已落地

| 原设计条目 | 当前实现 |
| :--- | :--- |
| `patch_embed="dinov2_vits14_reg"` + `dinov2_vits14_reg4_pretrain.pth` | `models/dinov2_vits.py::build_dinov2_vits14_reg4`，`scripts/train/model/verify_backbone.py` 验证 **unmatched params: 0** |
| 首层 conv 3 通道 → 5 通道、rx/ry 零初始化 | `MultiResBackbone5Ch._try_load_dinov2_small`（权重缺失时直接报错，不再静默退化为随机初始化） |
| `_aggregate_features` 的 `selected_idx=[4,11,17,23]` | `GCTSmallVOConfig.selected_idx=[1,3,5,7]`（`configs/model_gct_small.yaml`） |
| `CameraCausalHead` 输入 `dim_in=768`、`num_heads=12` | `CameraCausalHeadSmall(dim_in=2*embed_dim, num_heads=dim_out//64)` → head_dim=64 |
| 三级因果掩码（Anchor / 滑窗 / Traj 特殊 token） | `models/gca_mask.py`（dense + FlexAttention 两版），有单测覆盖 |

### 4.2 已落地：2D RoPE + 3D Video RoPE

> 2026-12：v1 源码退役后，按 **LingBot-Map 2.0 的参考实现**在本仓库重建（`src/lingbot_mono_vo/models/rope.py`）。
> 仅对齐数学规格，不复制 2.0 代码（2.0 代码与权重均为 CC BY-NC 4.0）。

| 组件 | 实现 | 关键参数 |
| :--- | :--- | :--- |
| 帧内 2D RoPE | `FrameRoPE2D` | `base=100`；坐标按 `max(H,W)` 归一化；特殊 token `(0,0)` 不旋转；作用于 `8×12` 池化网格 |
| 跨帧 3D Video RoPE | `VideoRoPE3D` + `apply_rotary` | `head_dim=64`；`fhw_dim=[20,22,22]`；`theta=10000`；`spatial_normalize_coords="max"`；`max_frames=1024` |

- **接入点**：`TransformerBlock` 新增 `pos`（2D）与 `freqs`（3D）入参；`GCTSmallVO.forward` 每步构造一次 3D 相位，逐帧构造 2D 位置（特殊 token 置 `(0,0)`）。
- **开关注入**：`configs/model_gct_small.yaml → model.aggregator.rope.{frame_2d, video_3d, fhw_dim, max_frames}`。
- **已验证**：`tests/test_core_contracts.py::test_rope_2d_and_video_3d_contracts`（形状、范数守恒、特殊 token 不旋转、时间相位差异），且原有前/反向多分辨率测试已默认开启 RoPE 通过。
- **与 teacher 的差异**：2.0 聚合器为 `1024 / 16 heads / 24 层`，学生为 `384 / 6 heads / 8 层`；但 `head_dim` 同为 64，相位构造可直接复用。
- **遗留**：学生没有在 teacher 权重上初始化聚合器（v1 路径已不可用），只能从头训。

### 4.3 Teacher 侧（已切换为 2.0 CLI）

| 原设计条目 | 当前实现 |
| :--- | :--- |
| 在 `gct_base.py` 的 `forward()` 挂钩子取 `aggregated_tokens_list[-1][:, :, :6]` | **不可用**；改为 2.0 `infer.py` 输出 `*.npz` → `scripts/dataset/convert/convert_v2_npz.py` 转 shard |
| `--mask_sky`（`sky_segmentation.py`） | 权重仍可从 `robbyant/lingbot-map` 下载（`skyseg_batch.onnx`），调用侧待 2.0 链路确认 |
| token 蒸馏 `[S, 6, 2048]` | 2.0 的特殊 token 实际是 **5 个 × 1024 维**（1 camera + 4 register，见 `lingbot_map2/aggregator/base.py`），且 `stream.online()` 只返回 `poses_c2w / intrinsics / pose_enc / depth / depth_conf`。要恢复该项需：① 用 shim 包住 `prepare_global` / `finish_global` 抓最后一层 special token；② shard 字段改为 `[S,5,1024]`；③ 改 `distill_projector` 输出维度。**当前默认关闭**（`lambda_token_distill: 0`），实际生效为三项损失。 |
