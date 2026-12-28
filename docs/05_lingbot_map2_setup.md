# 05. LingBot-Map 2.0 环境搭建与 Teacher 伪真值链路

> 核对时间：**2026-12-01**，依据 <https://github.com/Robbyant/lingbot-map-v2>（main 分支）的
> README 与仓库结构。仓库仍在高频更新，命令以官方 README 为准，本文只记录**本项目怎么用**。

---

## 0. 结论速览

| 项目 | 结论 |
| :--- | :--- |
| 2.0 源码是什么 | 仓库里的 **`lingbot_map2/`** Python 包 + `infer.py` / `demo.py` / `configs/` |
| 许可 | **代码与权重均为 CC BY-NC 4.0**（非商用）→ 只能做内部研发 / 精度对标 |
| 运行环境 | Python **3.11** + PyTorch **2.8（cu128）** + `flashinfer-python`；需 BF16 GPU |
| 我们要从它拿什么 | `poses_c2w` / `intrinsics` / `depth` / `depth_conf` → 训练 shard |
| 我们**拿不到**什么 | 6×2048 的聚合 token → `L_token-distill` 关闭 |
| 与 v1 的关系 | 包名不同（`lingbot_map` → `lingbot_map2`）、模型类不同（`GCTStream` → `GCRStream`）、API 不同（批式 → 逐帧流式）；**不能混用** |

---

## 1. 安装 2.0（服务器）

```bash
# 1) 独立环境（不要和 lingbot_mono_vo 的 .venv 混用）
conda create -n lingbot-map2 python=3.11 -y
conda activate lingbot-map2

# 2) PyTorch：2.0 要求 2.8+ / cu128（RTX 50 系 Blackwell 必需）
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# 3) 拉源码并安装（会声明 flashinfer 依赖）
#    注：当前 192.168.1.101 服务器实际路径为 ~/Program/lingbot/lingbot-map-v2
#    独立 conda 环境为 ~/Program/lingbot/envs/lingbot-map2
git clone https://github.com/Robbyant/lingbot-map-v2.git ~/Program/lingbot/lingbot-map-v2
cd ~/Program/lingbot/lingbot-map-v2
pip install -e .

# 如果镜像里没有 flashinfer：
# pip install --index-url https://pypi.org/simple flashinfer-python
# pip install -e .

# 4) 可选：可视化 / benchmark
# pip install -e ".[vis]"
# pip install -e ".[benchmark]"
```

### 1.1 验证安装

```bash
python -c "import lingbot_map2, torch; print(lingbot_map2.__file__); print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

---

## 2. 下载权重

```bash
cd ~/Program/lingbot-map-v2
python download_model.py --source hf --output checkpoints/base-streaming
# 或
python download_model.py --source modelscope --output checkpoints/base-streaming

ls checkpoints/base-streaming   # 应有 config.json + model_weights.pt
```

`download_model.py` 会校验 SHA-256。`config.json` 与 `model_weights.pt` **必须成对使用**。

> 注意：这与 v1 的 `lingbot-map.pt` 完全是两份权重。本项目的
> `scripts/train/model/download_weights.py` 默认**不再下载** v1 teacher（已退役）。

---

## 3. 推理

### 3.1 CLI（最省事）

```bash
cd ~/Program/lingbot-map-v2
python infer.py \
  --checkpoint checkpoints/base-streaming/model_weights.pt \
  --config     checkpoints/base-streaming/config.json \
  --images     /path/to/lingbot_mono_vo/data/frames \
  --output     outputs/seq001 \
  --keyframe-interval 4
```

常用参数：

| 参数 | 说明 |
| :--- | :--- |
| `--images` / `--image-list frames.json` | 文件夹（自然序）或显式顺序 |
| `--keyframe-interval N` | 前缀之后每 N 帧进持久记忆；默认 `ceil(N_frames/320)` |
| `--width` / `--height` | **必须是 16 的倍数**，默认 512×288 |
| `--depth` / `--no-depth` | 是否输出深度与置信度（我们要 depth，保持默认开启） |
| `--max-frames` | 持久记忆上限 |
| `--device cuda:0` | 推理设备 |

输出目录**必须是新的**（已存在会被拒绝，防止覆盖）。

### 3.2 Python API（逐帧流式，最贴合我们的"帧流"设想）

```python
from lingbot_map2 import load_model
from lingbot_map2.utils.load_fn import image_paths, uniform_keyframe_ids

model = load_model(
    "checkpoints/base-streaming/model_weights.pt",
    config="checkpoints/base-streaming/config.json",
)

paths = image_paths("path/to/rgb", None)
keyframes = set(uniform_keyframe_ids(len(paths), prefix=model.config.scale_frames))

with model.create_stream() as stream:
    for raw_id, path in enumerate(paths):
        pred = stream.online(path, persistent=raw_id in keyframes)
        if pred is not None:          # 前 7 次返回 None，第 8 次返回 8 帧前缀
            ...
```

- 前 8 帧为初始化前缀，**全部必须是关键帧**
- 非关键帧只出预测、不写持久 KV
- `stream` 不是线程安全的；关闭前务必读完前缀

### 3.3 输出字段（Python API 的字典）

| 键 | 形状 | 说明 |
| :--- | :--- | :--- |
| `poses_c2w` | `[N,4,4]` | 相机到世界位姿 |
| `intrinsics` | `[N,3,3]` | **处理画布**上的内参 |
| `pose_enc` | `[N,9]` | 平移 + 四元数 + FOV 编码 |
| `depth` | `[N,H,W,1]` | 深度（`--depth` 开启时） |
| `depth_conf` | `[N,H,W]` | 深度置信度 |
| `frame_indices` | `[N]` | 已提交的时钟位置 |

坐标系：x 右、y 下、z 前。**深度与平移都是任意尺度**（需要 §4 的地面定标）。

### 3.4 预处理画布（最容易踩的坑）

2.0 会把每帧 **cover-resize + 居中裁剪** 到配置画布（默认 **512×288**），
`depth` 与 `intrinsics` 都在这个画布上。

> ⚠️ 因此**不能**直接拿原图配它的 depth —— 必须用同一条规则裁剪图像。
> 本项目已在 `scripts/dataset/convert/convert_v2_npz.py::_cover_resize_crop` 里实现同样的规则，
> 用 `--images <原始帧目录>` 时会自动对齐（并以画布尺寸作为 shard 的图像尺寸）。

---

## 4. 转成本项目训练 shard

```bash
cd /path/to/lingbot_mono_vo

# ① 先看清 npz 里到底有哪些键（每次升级 2.0 都建议重跑）
python scripts/dataset/teacher/probe_v2_repo.py --npz ~/Program/lingbot-map-v2/outputs/seq001

# ② 转换：自动识别字段 → 地面 RANSAC 定米制尺度 → 1/4 深度落盘
python scripts/dataset/convert/convert_v2_npz.py \
    --npz ~/Program/lingbot-map-v2/outputs/seq001 \
    --images data/frames \
    --nominal-height 0.32 \
    --out data/processed/seq001.npz

# ③ 生成训练清单
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --out-dir data/processed
```

转换器会打印关键信息，逐条核对：

```
[keys]   ...                      # 实际用到的字段名
[depth]  (S,H,W) (teacher canvas 512x288)
[images] cover-resize + center-crop applied to match teacher canvas
[scale]  valid=True scale=2.31 ransac_inlier_ratio=0.61
[done]   data/processed/seq001.npz
```

若出现 `[note] scale_valid=False`，说明该段没找到可靠地面（坡道、开机遮挡），
只会用于相对几何损失——建议换一段起始平坦的素材重跑。

---

## 5. 与 v1 的差异（排错速查）

| 现象 | 原因 |
| :--- | :--- |
| `ModuleNotFoundError: lingbot_map` | 你在用 v1 的包名，2.0 是 `lingbot_map2` |
| `AttributeError: 'GCRStream' object has no attribute 'inference_streaming'` | 2.0 是 `create_stream()/online()` 逐帧接口 |
| `size must be divisible by 16` | 2.0 的画布约束（我们是 14 的倍数，两者独立） |
| `--max-frames must be at least N` | 关键帧进记忆的帧数超上限，调大 `--keyframe-interval` 或调大 `--max-frames` |
| depth 与图像对不上 | 没做 §3.4 的画布裁剪对齐 |
| 输出目录已存在 | 2.0 拒绝覆盖，换新目录 |

---

## 6. 已知限制与后续

1. **无 6×2048 聚合 token** → `configs/train_distill.yaml` 里保持 `lambda_token_distill: 0`；
   若后续确认 `lingbot_map2` 能在不 hack 的前提下导出中间张量，再恢复该项。
2. **尺度任意** → 必须走 `--nominal-height` 地面定标；公开数据集（TartanGround/GrandTour）
   自带米制真值，可在导入器里直接用它、跳过 RANSAC。
3. **多 npz 顺序** → CLI 每个预测组写一个 `.npz`（前缀 8 帧一个组，之后每帧一个组），
   转换器按文件名排序拼接；若文件名不是零填充，请用 `--image-list` 保证输入顺序。
4. **c2w / w2c 约定** → 转换器默认按 c2w 处理，若轨迹明显反向用 `--pose-convention w2c`。
5. **RoPE 调研**：2.0 是新的 `GCRStream`（DINOv3 / VGGT 血统）架构，
   **不要假设**它与 v1 的 `WanRotaryPosEmbed` 同构。先读 `lingbot_map2/` 里有无可复用的
   rotary 实现，再决定学生侧是移植还是自研（见 `docs/01_architecture_design.md` §4.2）。

---

## 7. 一页纸 Checklist

```bash
# 环境
python -c "import lingbot_map2, torch; print(torch.__version__, torch.cuda.is_available())"
ls ~/Program/lingbot/lingbot-map-v2/checkpoints/base-streaming/{config.json,model_weights.pt}

# 推理
python infer.py --checkpoint ... --config ... --images ... --output outputs/seq001 --keyframe-interval 4

# 转换 + 建清单
python scripts/dataset/teacher/probe_v2_repo.py --npz outputs/seq001
python scripts/dataset/convert/convert_v2_npz.py --npz outputs/seq001 --images data/frames \
    --nominal-height 0.32 --out data/processed/seq001.npz
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --out-dir data/processed

# 训练前置自检（先 CPU 端到端冒烟，再上 GPU）
python -m pytest tests -q
python scripts/dataset/convert/make_smoke_shard.py
python scripts/train/run/train_distill.py --model-config configs/model_smoke.yaml \
    --train-config configs/train_smoke.yaml --stage stage1
```
