# LingBot-Mono-VO (`lingbot_mono_vo`)

基于 **LingBot-Map 系列**（Geometric Context Transformer）知识蒸馏与同构轻量化设计的**纯单目、零外部传感器依赖、真实米制尺度（Metric-Scale）流式视觉里程计**项目方案，专为低算力四足机械狗（Jetson Orin / Intel Core Ultra 5 335）实时部署设计。

> **第一次接手、完全不了解代码？** 按你的目标直接选一条路线，文档里每一步都带验收标准：
>
> | 你的情况 | 看哪份文档 | 最终结果 |
> | :--- | :--- | :--- |
> | **不想手敲命令，想点按钮走完整个流程** | **`python scripts/webui/backend/server.py --open`** | 本地单页可视化工作台 `http://127.0.0.1:8765` |
> | **只想复制命令**（下载→教师→清单→训练→测试→单视频） | **[docs/QUICKSTART.md](docs/QUICKSTART.md)** | 全流程命令 + 产物目录 |
> | 手里是**已下载的数据集**（TartanGround / GrandTour） | **[datasets/README.md](datasets/README.md)** | `outputs/gct_small_vo_v1/stage1/best.pt` |
> | 手里是**自己拍的少量视频** | **[docs/08_flowB_own_videos_to_training.md](docs/08_flowB_own_videos_to_training.md)** | `outputs/gct_small_vo_v1/stage1/best.pt` |
> | 已有 `best.pt`，想**一个视频一键输出每帧里程计**（纯推理，不过教师） | **[docs/09_flowC_single_video_to_odometry.md](docs/09_flowC_single_video_to_odometry.md)** | `outputs/odom/<seq>/trajectory.*` |
> | 想**从零走完 下载→训练→测试→出图**（最省事的一份） | **[datasets/README.md](datasets/README.md)** | 全流程命令 + 验收标准 + 三线合一图 |
> | 想**管理数据集 / 画里程计对比图**（数据集 GT + 教师伪 GT + 模型） | **[docs/11_dataset_workspace.md](docs/11_dataset_workspace.md)** | `datasets/` 三区结构 + `datasets/plots/**` |
> | 想搞清楚**数据集里每个文件是什么**（`pose_*.txt` / 深度 / metadata） | **[docs/10_dataset_file_reference.md](docs/10_dataset_file_reference.md)** | 看懂数据、知道哪些能直接用 |
> | 想**验证数据集真值 vs 教师伪 GT**（含切片处理） | **[docs/12_annotation_consistency_check.md](docs/12_annotation_consistency_check.md)** | 原始 GT vs 教师输出 / shard 转换校对命令与 `--seq` 填法 |
>
> **TartanGround 现在可以不跑教师、不抽帧**：`scripts/dataset/convert/convert_tartan_gt.py` 直接用数据集自带的
> 真实深度 + 6-DoF 位姿生成训练 shard（全部帧、`scale_valid=True`、纯 CPU）。见 datasets/train/README.md §4.1。
>
> 想先看整体最短路径： [docs/00_simple_pipeline.md](docs/00_simple_pipeline.md)。

---

## 1. 核心设计目标与系统边界

| 维度 | 设计指标与约束 |
| :--- | :--- |
| **传感器输入** | **100% 纯单目 RGB 图像流**（**不依赖** IMU、**不依赖**机械狗关节/里程计话题、**不依赖**激光雷达） |
| **多源采集兼容** | 支持不同分辨率、不同长宽比设备（含智能手机、运动相机、机械狗广角相机）混合采集训练 |
| **输出物理量** | 30~60 Hz 实时 **6-DoF 真实米制（Metric, 单位 `m`）C2W 位姿** + 可选 10 Hz 前向补盲稠密米制点云 |
| **目标算力平台** | **Jetson Orin（Nano 8GB / NX 16GB）**、**Intel Core Ultra 5 335（Xe3 核显 + 47 TOPS NPU）** |
| **端侧资源预算** | 实际模型参数 **~81.7M（FP16 ~163 MB，含 DINOv2-S + 8 层 GCA + CameraHead）**；环形 KV 池 **~60 MiB (FP16)** |
| **开源合规基线** | 学生模型：**DINOv2-ViT-S/14（Apache-2.0）** + 本项目自研 GCT 聚合器；teacher 伪标签来自 **LingBot-Map 2.0（含 DINOv3，CC BY-NC 4.0，仅限内部研发）** |

---

## 2. 方案文档与工程代码目录

```text
/home/yangzhijie/Program/lingbot_mono_vo/
├── README.md                                  # 项目总览、快速开始与开发里程碑
├── pyproject.toml                             # Python 包依赖与 pytest 配置
├── configs/
│   ├── model_gct_small.yaml                   # GCT-Small-VO 多分辨率档位与记忆配置
│   ├── train_distill.yaml                     # RTX 5070 Ti 16GB 两阶段蒸馏训练配置
│   └── camera_calib.yaml                      # 机械狗单目相机标定、外参及 ROS2 接口配置
├── datasets/                                  # 数据集工作区：download（原文件）/ train（解压）/ test（测试源）/ plots（图）
│   ├── download/                              #   下载脚本 + 原始 zip/tar
│   ├── train/                                 #   解压后的训练数据 + 每数据集 README/plot_odometry.py
│   ├── test/                                  #   每个测试源：README + dataset.yaml + GT/模型绘图脚本
│   └── plots/                                 #   train（数据体检）/ test（验收）/ compare（手动对比）
├── scripts/                                   # 按「业务域 → 功能子类」两级模块化（详见 scripts/README.md）
│   ├── dataset/                               #   数据集全流程（24 个脚本）
│   │   ├── download/                          #     下载与原始数据体检（download_datasets / fetch_tum_samples / check_raw_datasets）
│   │   ├── frames/                            #     抽帧与帧切段（extract_dataset_frames / extract_frames / split_frames）
│   │   ├── convert/                           #     Shard 转换、清单与流水线（convert_* / manage_shards / build_manifest / prepare_all）
│   │   ├── teacher/                           #     教师伪 GT、探针与分片拼接（run_teacher / probe_v2_repo / stitch_trajectories）
│   │   └── validate/                          #     GT vs 教师校验、报告与训练区绘图（check_teacher_vs_dataset_gt / verify_*）
│   ├── train/                                 #   训练全流程（8 个脚本）
│   │   ├── run/                               #     蒸馏训练、显存探测与一键脚本（train_distill / train_vram_probe / convert_and_train.sh）
│   │   ├── monitor/                           #     训练验收与瓶颈诊断（check_train_status / diagnose_vo_bottleneck）
│   │   └── model/                             #     权重下载、主干校验与 ONNX 导出（download_weights / verify_backbone / export_edge）
│   ├── test/                                  #   测试、推理与可视化（11 个脚本）
│   │   ├── odometry/                          #     流式里程计与视频端到端（run_odometry / batch_odometry / video_to_odometry / auto_odometry）
│   │   ├── eval/                              #     序列推理与严格 SE(3) 评测（infer_sequence / eval_se3_metric）
│   │   └── plot/                              #     轨迹与总路线图绘制（plot_trajectory / plot_route_map / dataset_test_tools）
│   ├── webui/                                 #   本地 WebUI（前后端分离）
│   │   ├── backend/                           #     server.py / actions.py / workspace.py / jobs.py / config_io.py / common.py
│   │   └── frontend/                          #     index.html / styles.css / app.js
│   └── ops/                                   #   运维与部署（6 个脚本）
│       ├── check/                             #     环境与 GPU 自检（doctor / gpu_guard）
│       └── deploy/                            #     清理、打包与服务器同步（clean / pack_source / deploy_source）
├── data/                                      # 不入库：/data/ 已在 .gitignore
│   ├── videos/<seq>.mp4                       # 原始视频（按 seq 命名）
│   ├── frames/<seq>/000001.jpg…               # 抽帧结果（同一 seq 名）
│   ├── raw/                                   # 遗留回退目录（规范位置：datasets/download + datasets/train）
│   ├── processed/<seq>.npz                    # 训练 shard + train/val manifest
│   └── processed_smoke/                       # CPU 冒烟数据
├── src/lingbot_mono_vo/
│   ├── geometry/{rotation6d,ray_map,ground_scale}.py
│   ├── models/{gca_mask,gct_small_vo,dinov2_vits,rope,incremental}.py
│   ├── losses/vo_loss.py
│   ├── data/dataset.py
│   └── runtime/{ring_kv_engine,streaming_vo,trajectory}.py
├── tests/
│   ├── test_core_contracts.py                 # 核心几何/掩码/多分辨率前反向/环形缓存单测
│   ├── test_streaming_vo.py                   # 流式轨迹拼接与截断因果性
│   └── test_incremental.py                    # 增量(KV)推理 vs 整段前向数值等价
└── docs/
    ├── 00_simple_pipeline.md                  # 【最先看】极简全流程：视频→帧→教师→shard→训练→里程计→验收
    ├── 01_architecture_design.md              # 系统与 GCT-Small-VO 网络详细架构设计
    ├── 02_metric_scale_and_data_pipeline.md   # 纯视觉米制尺度标定、手机采集 SOP 与开源数据集
    ├── 03_training_and_distillation.md        # 离线伪真值提取、复合蒸馏损失、课程训练与评测标准
    ├── 04_edge_deployment_spec.md             # Jetson Orin 与 Core Ultra 5 335 部署与 ROS2 接口
    ├── 05_lingbot_map2_setup.md               # LingBot-Map 2.0 安装、推理与 shard 转换实操
    ├── 06_odometry_runtime.md                 # 真里程计运行时：审计结论、流式数学、产物与验收
    ├── 07_flowA_dataset_to_training.md        # 已并入 datasets/README.md（仅跳转页）
    ├── 08_flowB_own_videos_to_training.md     # 路线 B：自采视频 → 训练
    ├── 09_flowC_single_video_to_odometry.md   # 路线 C：单视频 → 每帧里程计
    ├── 10_dataset_file_reference.md           # 数据集逐文件说明（TartanGround / GrandTour）
    ├── 11_dataset_workspace.md                # 数据集工作区（download / train / test / plots）
    └── 12_annotation_consistency_check.md     # 数据集真值 vs 教师伪 GT / shard 一致性校验（脚本用法）
```

### 快速开始（服务器下载数据集与权重）

```bash
cd /home/yangzhijie/Program/lingbot_mono_vo
# 1) 依赖：torch 的 CUDA 号不是必须 cu124，要按 GPU 架构选（CUDA runtime 已打包在 wheel 里，
#    只需驱动足够新）：
#      RTX 50 系 (5070 Ti / 5080 / 5090, sm_120, Blackwell) -> cu128（torch >= 2.7）
#      RTX 40/30 系、A100 / H100                            -> cu126（torch>=2.7 已不再提供 cu124 wheel）
#      无 NVIDIA GPU                                        -> cpu
#    先装 torch，再装本项目，避免 pip 从 PyPI 拉一份不匹配的默认 CUDA 版：
CUDA_TAG=cu128
pip install torch --index-url https://download.pytorch.org/whl/${CUDA_TAG}
pip install -e ".[train,teacher,dev]"

# 1.1) 装完立刻验证（最后一行跑不通就说明 CUDA 版本装错了）
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); x=torch.randn(1024, device='cuda'); print((x@x).item())"

# 2) 先用 --dry-run 预览远程匹配到的文件列表并估算体积
#    TartanGround 单场景内含约 1000 个子序列，必须用 --max-sequences-per-scene 限流
python3 scripts/dataset/download/download_datasets.py --dataset tartanground grandtour \
    --preset smoke --max-sequences-per-scene 2 --hf-mirror --dry-run

# 3) 服务器后台一键下载（带体积上限保护，超限自动中止）
nohup env HF_MIRROR=1 PRESET=small MAX_SEQ_PER_SCENE=4 MAX_DOWNLOAD_GB=120 \
    DATASETS="tum_rgbd tartanground grandtour" \
    bash scripts/dataset/download/download_all_server.sh > logs/download.log 2>&1 &

# 4) 本地验证：单元测试 + CPU 端到端冒烟（约 1 分钟，上 GPU 前先跑这个）
pytest tests/test_core_contracts.py
python3 scripts/ops/check/doctor.py        # 环境/权重/数据一键体检，并自动创建 data/ logs/ outputs/ 目录骨架
python3 scripts/dataset/convert/make_smoke_shard.py
python3 scripts/train/run/train_distill.py --model-config configs/model_smoke.yaml \
    --train-config configs/train_smoke.yaml --stage stage1

# 5) 离线伪真值 → 训练清单（LingBot-Map 2.0 流程，v1 源码已退役）
#    第一条命令在 LingBot-Map 2.0 仓库目录内执行，其余在本仓库执行
cd /path/to/LingBot-Map-2.0
python3 infer.py --checkpoint checkpoints/base-streaming/model_weights.pt \
    --config checkpoints/base-streaming/config.json \
    --images /path/to/lingbot_mono_vo/data/frames --output outputs/test --keyframe-interval 4
cd /path/to/lingbot_mono_vo
python3 scripts/dataset/teacher/probe_v2_repo.py --npz outputs/test          # 先看清字段名
python3 scripts/dataset/convert/convert_v2_npz.py --npz outputs/test --images data/frames \
    --nominal-height 0.32 --out data/processed/xxx_001.npz
python3 scripts/dataset/convert/build_manifest.py --npz-dir data/processed --out-dir data/processed

# 6) 两阶段蒸馏训练
python3 scripts/train/run/train_distill.py --stage stage1
python3 scripts/train/run/train_distill.py --stage stage2 --resume outputs/gct_small_vo_v1/stage1/latest.pt

# 7) 严格 SE(3) 米制评测（不做 Sim(3) 缩放对齐）
python3 scripts/test/eval/infer_sequence.py --ckpt outputs/gct_small_vo_v1/stage2/best.pt \
    --shard data/processed/<val shard>.npz --out outputs/eval/pred.npz --max-frames 64
python3 scripts/test/eval/eval_se3_metric.py --pred-npz outputs/eval/pred.npz \
    --gt-npz outputs/eval/pred_gt.npz

# 8) 真里程计：图片/逐帧流 -> 一条连续米制轨迹（world frame 不重置）
#    --mode incremental = KV 缓存逐帧推理（每帧只算 1 帧，与整段前向数值等价）
python3 scripts/test/odometry/run_odometry.py --ckpt outputs/gct_small_vo_v1/stage2/best.pt \
    --shard data/processed/<val shard>.npz --mode incremental \
    --t-base-cam --out-dir outputs/odom/run0 --plot
# 产物：trajectory.npz / .csv / .tum / _base.tum / _summary.json（含 ATE、尺度、漂移曲线）

# 8.1) 纯推理：视频 → 里程计产物（不跑教师；内部调用 extract_frames + run_odometry，支持目录批量）
#      有 data/processed/<seq>.npz 时自动改走 --shard：图上 odometry + ground truth 两条线 + ATE
python3 scripts/test/odometry/video_to_odometry.py data/videos/seq_0001.mp4 \
    --ckpt outputs/gct_small_vo_v1/stage2/best.pt --t-base-cam --out-root outputs/odom

# 9) 批量生产 + 验收表（一个 split 一次跑完）
python3 scripts/test/odometry/batch_odometry.py --ckpt outputs/gct_small_vo_v1/stage2/best.pt \
    --manifest data/processed/val_manifest.json --mode incremental \
    --t-base-cam --out-root outputs/odom/stage2_val
# 详见 docs/00_simple_pipeline.md
```

- **[00_simple_pipeline.md](docs/00_simple_pipeline.md)**：**最先看**：视频 → 帧 → 教师 → shard → 训练 → 里程计 → 验收的极简全流程（含多视频）。
- **[01_architecture_design.md](file:///home/yangzhijie/Program/lingbot_mono_vo/docs/01_architecture_design.md)**：`GCT-Small-VO`（~48M 参数）完整网络结构、5 通道归一化相机射线图（Ray Map）输入、三级空间记忆（Anchor + 滑窗 + 轨迹记忆 + 3D Video RoPE）、FLOPs/显存账本，以及**从 v1 源码迁移到 LingBot-Map 2.0 的落地实现清单**（含 RoPE 待办与责任人）。
- **[02_metric_scale_and_data_pipeline.md](file:///home/yangzhijie/Program/lingbot_mono_vo/docs/02_metric_scale_and_data_pipeline.md)**：为什么原版单目模型没有“米”单位、如何零激光雷达用“镜头离地高度 + 地面平面拟合”标定真实米制比例尺 $s$、智能手机多分辨率采集的“四条铁律”及离线 `.npz` 数据格式规范。
- **[03_training_and_distillation.md](file:///home/yangzhijie/Program/lingbot_mono_vo/docs/03_training_and_distillation.md)**：Teacher 特征提取钩子、四项联合蒸馏损失函数、渐进式序列长度训练课程、针对机械狗踏步颠簸与原地 360° 纯旋转的数据增广，以及关闭 `Sim(3)` 缩放修正后的严苛 `SE(3)` 米制评测流程。
- **[04_edge_deployment_spec.md](file:///home/yangzhijie/Program/lingbot_mono_vo/docs/04_edge_deployment_spec.md)**：Orin（PyTorch CUDA Graph / TensorRT FP16）与 Core Ultra 5 335（OpenVINO NPU + Xe3 核显 Stateful 流水线）部署架构、ROS2 节点话题契约（无缝对接 `local_costmap`）与机械狗单目相机选型要求。
- **[05_lingbot_map2_setup.md](file:///home/yangzhijie/Program/lingbot_mono_vo/docs/05_lingbot_map2_setup.md)**：**LingBot-Map 2.0 的安装/权重/推理/字段规范**，以及与 v1 的差异、画布裁剪对齐、转换为训练 shard 的完整命令与排错表。
- **[06_odometry_runtime.md](file:///home/yangzhijie/Program/lingbot_mono_vo/docs/06_odometry_runtime.md)**：**真里程计**：逐模块审计现有代码是否偏离目标、端锚定滑窗的数学与因果性契约、`scripts/test/odometry/run_odometry.py` 用法与 `trajectory.npz/.csv/.tum` 产物格式、漂移曲线与验收口径，以及 P1/P2 待办（环形 KV 增量推理、全模型 ONNX、ROS2 节点）。
- **[07_flowA_dataset_to_training.md](docs/07_flowA_dataset_to_training.md)**：**已并入 [datasets/README.md](datasets/README.md)**，仅保留旧链接入口。
- **[08_flowB_own_videos_to_training.md](docs/08_flowB_own_videos_to_training.md)**：**路线 B 保姆级**：自己拍的少量视频从抽帧到训练，含采集要求、米制定标与 1~2 段数据的注意事项。
- **[09_flowC_single_video_to_odometry.md](docs/09_flowC_single_video_to_odometry.md)**：**路线 C 保姆级**：一个视频 + `best.pt` 一键输出每帧里程计数据。最终交付用 `video_to_odometry.py --source images`（**不过教师**）；要 ATE/`verdict` 才走教师诊断路径。
- **[10_dataset_file_reference.md](docs/10_dataset_file_reference.md)**：TartanGround / GrandTour 数据集逐文件说明与实测数字。
- **[11_dataset_workspace.md](docs/11_dataset_workspace.md)**：**数据集工作区**：`datasets/download`（原文件）→ `datasets/train`（解压）→ `datasets/test`（测试源），数据集自带 GT / 模型输出 / GT+教师+模型总线路图的绘制命令与坐标约定。
- **[12_annotation_consistency_check.md](docs/12_annotation_consistency_check.md)**：**数据集真值 vs 教师伪值校验**：`check_teacher_vs_dataset_gt.py`（Sim(3) 对齐 + 切片帧映射 + `--report-dir` 一键可视化报告）、`report_teacher_vs_gt.py`（离线重绘）与 `verify_annotation_consistency.py`（全链路审计）。
- **[datasets/README.md](datasets/README.md)**：**数据集主流程**（原 12 已并入）：快速开始 → §1 准备 → §2 测试 → §3 训练 → §4 出图；详细操作分别在 `datasets/download/README.md`、`datasets/train/README.md`、`datasets/test/README.md`。

---

## 3. 分阶段实施路线图（Milestones）

1. **M1：Teacher 验证与米制伪真值管线（Week 1）**
   - 用手机（关防抖、0.5x 超广角、离地 30cm）与机械狗相机采集典型场景视频；
   - 用 **LingBot-Map 2.0** 的 `infer.py` 生成伪真值（`*.npz` + `manifest.json`），经 `scripts/dataset/convert/convert_v2_npz.py` 结合地面 RANSAC 自动标定米制比例尺 $s$ 落成训练 shard；用 `scripts/dataset/teacher/probe_v2_repo.py` 先确认字段名。
2. **M2：`GCT-Small-VO` 模型构建与蒸馏训练（Week 2 - 3）**
   - 基于 `dinov2_vits14_reg` 实现 5 通道（RGB + RayMap）输入的 `GCT-Small-VO`；
   - 先在公开米制数据集（如 `TartanGround`）+ 手机多分辨率数据上做广域几何蒸馏，再在机械狗实采数据上完成米制尺度定标微调；
   - 在 `SE(3)`（不修正尺度）标准下验证长走廊、草地、原地旋转的 ATE / RPE 达标。
3. **M3：Orin 与 Core Ultra 5 335 边缘端部署上狗（Week 4）**
   - 在 Jetson Orin 上通过 FP16 + `torch.compile` / TensorRT 打通 30~60 Hz ROS2 独立里程计节点；
   - 在 Intel Core Ultra 5 335 上完成 OpenVINO `NPU (DINOv2-S)` + `GPU (GCA Stateful)` 异构加速移植与实机闭环测试。

---

## 4. 许可证与合规提醒

- **学生侧可商用**：本地实现的 DINOv2-ViT-S/14 主干使用官方 **Apache-2.0** 权重，可支撑商业化产品研发与微调。
- **Teacher 侧仅限内部**：`LingBot-Map 2.0`（`Robbyant/lingbot-map-v2`）的**代码与权重均为 CC BY-NC 4.0（非商用）**。因此**由 2.0 伪标签蒸馏出的学生权重不能直接作为商用版本交付**，需改用等价合法 teacher 或自采+公开合法数据重训后才能商用。
- **v1 源码已退役**：工作区 `LingbotMap/` 仅作历史参考，本仓库不再依赖它；`scripts/dataset/teacher/extract_teacher_gt.py` 仅保留为 LEGACY。
