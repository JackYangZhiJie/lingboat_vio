# datasets · 数据集工作区（下载 → 训练 → 测试 → 出图）

> **极简命令版**：[../docs/QUICKSTART.md](../docs/QUICKSTART.md)（只含命令 + 产物目录）
>
> **一句话**：原始数据进 `datasets/download/`，解压进 `datasets/train/`，训练只读 `data/processed/`
> 里的 shard；验收图和指标出到 `datasets/plots/test/`，训练区数据体检图在 `datasets/plots/train/`，
> 手动对比图在 `datasets/plots/compare/`。
>
> **主流程与验收点**：
> 详细操作见 [download](download/README.md) · [train](train/README.md) · [test](test/README.md)。
> 结构设计 → [11 · 数据集工作区](../docs/11_dataset_workspace.md)；教师安装 → [05 · LingBot-Map 2.0 setup](../docs/05_lingbot_map2_setup.md)；
> 数据集逐文件说明 → [10 · 数据集文件说明](../docs/10_dataset_file_reference.md)；路线总览 → [07 · 路线 A](../docs/07_flowA_dataset_to_training.md)。

## 0. 三区职责与全局图

### 三区职责

| 区 | 路径 | 存什么 | 谁写 | 谁读 |
|---|---|---|---|---|
| ① 下载区 | `datasets/download/` | 下载脚本 + **原封不动的原始文件**（zip/tar） | `download.py` | `datasets/train/stage.py` |
| ② 训练区 | `datasets/train/` | **解压后的训练数据**；每个数据集一个子目录（含 `README.md`） | `stage.py` | `convert_tartan_gt.py`、教师链路、`plot_odometry.py` |
| ③ 测试区 | `datasets/test/` | 每个子目录 = **一个独立测试源**（README + `dataset.yaml` + 2 个绘图脚本） | 人工维护数据卡 | `plot_gt_odometry.py`、`plot_model_odometry.py`、`plot_route_map.py` |
| 产物 | `datasets/plots/` | 全部轨迹 PNG 与指标 JSON（可随时重画，git 忽略） | 所有绘图脚本 | 人 / 报告 |

### 目录结构

```text
datasets/
├── download/   ① 原始文件（zip/tar） + download.py
├── train/      ② stage.py + <dataset>/（解压后）
├── test/       ③ 每个子目录一个测试源 + plot_route_map.py
└── plots/      ④ 所有 PNG / metrics.json
    ├── train/<dataset>/<seq>.png     # 训练区数据体检（每段一条数据集 GT）
    ├── test/<源>/*.png + *.json      # 测试源验收（GT / 模型 / 三线路线图 + 指标）
    └── compare/<自定义名>.png        # 手动多曲线对比（不参与验收）
```

> 三个子目录的分工见 [test/README.md](test/README.md) §0；速记：**train = 数据体检，test = 验收，compare = 手动对比**。

完整目录树与数据卡格式见 [docs/11 §0](../docs/11_dataset_workspace.md#0-一图看懂)。

### 数据流

```text
datasets/download/  --stage.py-->  datasets/train/
                                        |
              +-------------------------+--------------------------+
              |                                                    |
   TartanGround: convert_tartan_gt.py (CPU)          GrandTour: 抽帧→教师→convert_v2_npz (GPU)
              |                                                    |
              +----------------------> data/processed/*.npz <------+
                                        |
                                build_manifest.py
                                        |
                      train_manifest.json / val_manifest.json
                                        |
                                train_distill.py
                                        |
                      outputs/gct_small_vo_v1/stage1/best.pt
                                        |
               best.pt + datasets/test/<源> --> 图 + metrics.json
```

### 我的情况 → 直接跳到

| 我的情况 | 直接跳到 |
|---|---|
| 什么都没有 | §1.1 下载 → §1.3 解压 → §3 训练 |
| 已经有原始包（`upload_raw.tgz` 或 zip/tar） | §1.2 → §1.3 解压 → §3 训练 |
| **只有一段 / 只想用其中一段**（如 `.../AbandonedFactory2/Data_diff/P1000`） | [train/README.md](train/README.md) §4.0（单段：不解压直接转）→ §5 训练 |
| 已经有 `best.pt`，只想验收/出图 | §2 测试 → §4 出图 |

### 快速开始（下载 → 训练 → 出图）

```bash
# ① 下载（TG 必须限流；完整参数见 download/README.md §3）
python datasets/download/download.py --dataset tartanground \
  --scenes AbandonedCable AbandonedFactory --max-sequences-per-scene 2 \
  --max-download-gb 6 --hf-mirror
python datasets/download/download.py --dataset grandtour \
  --scenes 2024-10-01-11-29-55 --minimal --max-download-gb 3 --hf-mirror

# ② 解压 + 体检（只想要单段可跳过：见 train/README.md §4.0）
python datasets/train/stage.py --dataset all
python scripts/dataset/download/check_raw_datasets.py

# ③ 造 shard / 清单 / 训练（TG 示例；详见 train/README.md §4~§5）
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
  --seq tg_abandonedcable_p1000 --overwrite
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2
# 前台/tmux 里运行；Ctrl+C 后输入 y 确认会保存 latest.pt
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log

# ④ 画数据集自带 GT 里程计（可选）
python datasets/train/tartanground/plot_odometry.py
python datasets/train/grandtour/plot_odometry.py        # 需要 zarr + numcodecs

# ⑤ 单个测试源：GT 图 + 模型图 + 总线路图
python datasets/test/tartanground_p1000/plot_gt_odometry.py
python datasets/test/tartanground_p1000/plot_model_odometry.py --ckpt outputs/gct_small_vo_v1/stage1/best.pt
python datasets/test/plot_route_map.py tartanground_p1000 --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

> 服务器上先解压 `upload_raw.tgz` 到 `datasets/download/`，再跑 `stage.py`；
> 测试源数据卡只管路径引用，不拷贝大文件。
> 服务器操作手册见 **[docs/11 §10](../docs/11_dataset_workspace.md#10-服务器已有数据零迁移操作手册)**。

---

## 1. 准备数据集（两种情况）

### 1.1 情况 A：没有数据，直接下载

```bash
# 推荐：4 段 TG + GrandTour ETH-1（约 5 GB）
python datasets/download/download.py --dataset tartanground \
  --scenes AbandonedCable AbandonedFactory --max-sequences-per-scene 2 \
  --max-download-gb 6 --hf-mirror
python datasets/download/download.py --dataset grandtour \
  --scenes 2024-10-01-11-29-55 --minimal --max-download-gb 3 --hf-mirror

# 可选：TUM RGB-D（真实动捕 GT + 对齐深度，约 2 GB）
python datasets/download/download.py --dataset tum_rgbd --hf-mirror
```

> ⚠️ **TartanGround 必须写 `--max-sequences-per-scene`**：`--preset` 只限 scene 个数，
> 不加限流会匹配 2 个 scene 的全部子序列（实测 51.6 GB）。

- 参数表、磁盘/体积估算、增量补量、并行下载与 tmux：见 [download/README.md](download/README.md) §3。

### 1.2 情况 B：已经有数据

```bash
# upload_raw.tgz 的根目录 = grandtour/ + tartanground/
tar -xzf upload_raw.tgz -C datasets/download
```

- 原包只放**解压前**的 zip/tar；解压后的训练数据由 `stage.py` 生成。
- 重新打包/上传/手工目录结构：见 [download/README.md](download/README.md) §4。

### 1.3 必做：解压到训练区

```bash
python datasets/train/stage.py --dataset all          # 幂等：已解压的自动跳过
python datasets/train/stage.py --dataset all --dry-run

# 只需要其中一段：只解这一段（不要 --dataset all）
python datasets/train/stage.py --dataset tartanground --only AbandonedFactory2/Data_diff/P1000
```

- 原始 zip/tar 不会被删；TartanGround / GrandTour / TUM 的解压规则、`--only/--skip-images/--overwrite` 见 [train/README.md](train/README.md) §2。

### 1.4 体检（30 秒，强烈建议）

```bash
python scripts/dataset/download/check_raw_datasets.py
```

- 退出码 `0` = 可用；`2` = 有残缺序列（如 GrandTour `2024-10-01-11-47-44` 只有 metadata）。
- 下载/增量/磁盘排错：见 [download/README.md](download/README.md) §8。

---

## 2. 怎么测试

### 2.1 第一层：单元测试（证明代码没坏）

```bash
python -m pytest tests -q
```

Windows 没有激活 venv 时：`.venv\Scripts\python.exe -m pytest tests -q`。

### 2.2 第二层：用数据集验收模型（证明权重可用）

```bash
python scripts/test/odometry/run_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --shard data/processed/tg_abandonedcable_p1000.npz \
  --out-dir outputs/odom/tg_abandonedcable_p1000 --plot
```

PASS/FAIL 看 `trajectory_summary.json → verdict`：`scale_error_pct ≤5%`、`ATE/GT 长度 ≤5%`、`rpe_rot_deg ≤0.5°`。
产物格式、`ckpt_step` 冒烟权重警告、三线对比图：见 [test/README.md](test/README.md) §3。

---

## 3. 怎么训练

### 3.0 前提

- Linux GPU 服务器（RTX 5070 Ti 16 GB 档位），Windows 只负责传代码/数据；
- 仓库根目录执行，先激活 venv：

```bash
cd ~/Program/lingbot_mono_vo
source .venv/bin/activate
python scripts/ops/check/doctor.py          # exit 0 = 环境/权重/数据齐全；1 = 有阻塞项
```

### 3.1 造训练 shard（三选一或都跑）

> 先看**哪些序列还没有 shard、哪些 shard 没进清单**（可多选一键补转）：
> `python scripts/dataset/convert/manage_shards.py`（只看）→ `--select`（多选转换 + 自动重建清单），
> 详见 [train/README.md](train/README.md) §4.0.1。

**A. TartanGround（CPU，真值直出）**

```bash
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
  --seq tg_abandonedcable_p1000 --overwrite
```

4 段批量、超过 4 段的自动遍历、`scale_valid=True` 验收：见 [train/README.md](train/README.md) §4.1。
**只想要单段？** 不用解压/转换整个数据集：`--seq-dir` 直接指向 `datasets/download/tartanground/<Scene>/<Data_*>/<P####>`，
单段/几段/全量的区别见 [train/README.md](train/README.md) §4.0。

**A2. TUM RGB-D（CPU，真值直出）**

```bash
python scripts/dataset/convert/convert_tum.py \
  --seq-dir datasets/train/tum_rgbd/rgbd_dataset_freiburg2_pioneer_slam \
  --seq tum_pioneer_slam
```

参数与验收：见 [train/README.md](train/README.md) §4.2。

**B. GrandTour（GPU，教师伪 GT）**

> `hdr_front` 已是 JPEG 序列；`extract_dataset_frames.py` 只是解包/排序/重编号到 `data/frames`，默认全取，不是视频抽帧。

```bash
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
  --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
  --seq gt_20241001_112955 --overwrite
python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955 \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest
```

教师安装见 [05](../docs/05_lingbot_map2_setup.md)；续跑、整段重跑、验收：见 [train/README.md](train/README.md) §4.3。

### 3.2 建清单

```bash
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2
```

新增 shard 后必须重跑；产物与 shard 配比见 [train/README.md](train/README.md) §5.1。

### 3.3 冒烟（可选）

```bash
python scripts/dataset/convert/make_smoke_shard.py
python scripts/train/run/train_distill.py --model-config configs/model_smoke.yaml \
  --train-config configs/train_smoke.yaml --stage stage1
```

### 3.4 正式训练

```bash
# 前台运行（建议 tmux）；另开终端 tail -f logs/stage1.log；Ctrl+C 后输入 y 确认退出
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log
```

产物：`outputs/gct_small_vo_v1/stage1/best.pt` / `latest.pt` / `run_state.json`。
stage2、训练一跑就退、best.pt 诊断、清理与完整 runbook：见 [train/README.md](train/README.md) §5~§7。

### 3.5 一条龙：增量数据 → shard → 训练

```bash
bash scripts/train/run/convert_and_train.sh --select-file data/tg_60g_select.txt
```

选段清单每行一个序列目录（`datasets/download/tartanground/<Scene>/<Data>/<P####>`）。
**转换量 = 清单体积**：示例清单 ≈ 60GB，用 `du -sch $(cat data/tg_60g_select.txt) | tail -1` 核对；清单外的数据不扫描、不转换。
**之前转好的 shard 自动跳过**；被中断写坏的半截 npz 会先删除再重转，不会重复转换。
脚本自动：转 shard → 测试源 shard 暂挪出清单 → `build_manifest` → `gpu_guard` → stage1 训练；默认续训，`--fresh` 从头训、`--no-train` 只转+建清单、`--stage2` 接着 stage2。

**只有一段**：清单只写一行即可（单段/几段/全量怎么选见 [train/README.md](train/README.md) §4.0）。
注意脚本建清单扫的是整个 `data/processed`：目录里已有别的 shard 会被一起练进去；
要严格只练这一段，用 `build_manifest.py --pattern "tg_<scene>_<p####>*.npz"`（[train/README.md](train/README.md) §5.1）。

---

## 4. 出图：三条线，一张图

> **只记一句**：有 `best.pt` → 执行 §4.2 那条命令 → 得到 `route_map.png` + `route_map_metrics.json`。

### 4.0 输入从哪来、图出到哪（速查）

| 出图 | 输入 | 中间轨迹 | 最终产物 |
|---|---|---|---|
| 训练区数据集自带 GT | `datasets/train/<dataset>/...` | `datasets/train/<dataset>/_gt/<seq>/` | `datasets/plots/train/<dataset>/<seq>.png` |
| 测试源数据集自带 GT | `data.raw_dir`（或 `--raw-dir`） | `datasets/test/<源>/gt/` | `datasets/plots/test/<源>/gt_odometry.png` |
| 测试源模型推理 | `data.shard` ＞ `data.images` ＞ `data.images_archive` | `outputs/odom/<seq>/` | `datasets/plots/test/<源>/model_odometry.png` |
| 测试源三线路线图 | GT + `teacher.trajectory` + 模型轨迹 | 复用上面两条 | `datasets/plots/test/<源>/route_map.png` + `route_map_metrics.json`（有教师时另出 `teacher_odometry.png`） |
| 任意曲线手动对比 | 任意 `.npz/.tum/.csv` | — | `datasets/plots/compare/<名字>.png` |

- 输入路径优先级、`dataset.yaml` 各字段、`plots/compare` 的定位：见 [test/README.md](test/README.md) §0。
- 中间轨迹（`gt/`、`model/`、`outputs/odom/`）都可以复用；删掉只会触发重算，不会丢原始数据。

### 4.1 先认三条线

| 线 | 颜色 | 是什么 | 什么时候有 |
|---|---|---|---|
| **dataset GT** | 黑实线 | 数据集自带真值（TartanGround 位姿 / TUM 动捕 / GrandTour Novatel IE） | 每个测试源都有 |
| **teacher pseudo-GT** | 橙虚线 | LingBot-Map 2.0 教师转出的 shard | 只对跑过教师的源（GrandTour / 自拍视频）；**TartanGround 不建议跑教师** |
| **model inference** | 蓝实线 | 学生模型 `run_odometry` 输出 | 有 `best.pt` 且推理过才有 |

> `--align auto`（默认）：先按第 0 帧对齐（GT 与锚定教师用 GT 第 0 帧 `inv(T0_gt) @ T`，模型 / 未锚定教师
> 用各自第 0 帧 `inv(T0) @ T`，与单图一致；否则 TartanGround 这类 NED 世界系按原始 x/z 投影会把路线
> 压成一条直线），再逐条线判断；只有长度比 `<0.3` 或 `>3`（明显任意尺度）才做**仅显示**的 Sim(3)
> （图例标 `[display xN]`）；长度接近 GT 时不缩放（不掩盖真实漂移/抖动）；`--align none` 保留原生世界系
> （仅调试）。指标始终是严格 SE(3)，所以 `route_map_metrics.json` 里的 ATE / scale_error / RPE 不受显示对齐影响。

> ⚠️ 注意角色区分：**TartanGround 的 GT shard 里 `pose_c2w_metric` 是数据集真值，不是教师伪 GT**。
> 只有经 `convert_v2_npz.py` 从教师输出转出的 shard 才能标成 `teacher pseudo-GT`。
> 测试源的 `dataset.yaml` 里 `teacher.trajectory` 是显式配置项，避免张冠李戴。

### 4.2 一条命令出「路线图」（推荐）

```bash
# 单个测试源：GT + 教师（有就画）+ 模型
python datasets/test/plot_route_map.py grandtour_20241001_112955 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 所有测试源（缺数据的源会报错跳过）
python datasets/test/plot_route_map.py --all \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

产物：`datasets/plots/test/<源>/route_map.png` + `route_map_metrics.json`；该源有教师时还会写
`teacher_odometry.png`（教师单图；总图里教师与 GT 常重合，单图才看得清；`--no-teacher-plot` 关闭）。
`--strict/--no-plot/--align`、缺教师/模型时的行为：见 [test/README.md](test/README.md) §5.1。

### 4.3 单图 / 双图 / 三图（对比用）

- **单图**：GT / 模型用 `datasets/test/<源>/plot_*.py`；教师伪 GT 已由路线图自动写
  `plots/test/<源>/teacher_odometry.png`，自定义组合仍可用 `scripts/test/plot/plot_trajectory.py`；
- **双图**：GT + 教师用 `scripts/test/plot/plot_route_map.py --gt ... --teacher ...`；
- **三图**：`datasets/test/plot_route_map.py <源> --ckpt ...`；
- **完整命令行**（含每一条命令的输入、输出目录、`--align sim3`、`--metrics-json`）：
  见 [test/README.md](test/README.md) §0.5。

### 4.4 教师伪 GT 怎么上到图里

- 打开测试源 `dataset.yaml`，把 `teacher.trajectory` 指向教师轨迹。
- 教师被切成 p1..p5 时先拼成整条：`anchor-to-gt`、`pose-mode auto`、诊断口径见 [test/README.md](test/README.md) §5.3。
- TartanGround 只作对比的教师线：见 [test/README.md](test/README.md) §5.4。

### 4.5 全部图一次重画

```bash
python datasets/plot_all.py --ckpt outputs/gct_small_vo_v1/stage1/best.pt --with-route
python datasets/plot_all.py --skip-model        # 没权重：只画数据集 GT
```

---

## 5. 服务器一页跑完

完整复制粘贴版见 [train/README.md](train/README.md) §6；最短链路就是 §0 的快速开始。

---

## 6. 常见问题

| 现象 | 去哪里看 |
|---|---|
| 下载体积/中断/增量/`--preset` 坑 | [download/README.md](download/README.md) §3 / §8 |
| 解压、shard、清单、训练一跑就退、best.pt | [train/README.md](train/README.md) §2 / §5 / §8 |
| 出图退出码 3、缺 ckpt、路线图只有一条线 | [test/README.md](test/README.md) §11 |
| 数据集本身不可用（如 ETH-2） | [download/README.md](download/README.md) §8 |

---

## 7. 清理与备份

- 先看占用：`python scripts/ops/deploy/clean.py`（默认只列不删）。
- 备份 `best.pt`、清理训练产物/中间数据/解压区的命令与后果：见 [train/README.md](train/README.md) §7。

---

## 8. 与 `data/` 的关系、依赖与合规

### 8.1 与 `data/` 目录的关系

- `datasets/download`、`datasets/train` 是**原始包与解压数据的唯一落点**；
- 下载脚本**拒绝** `--extract`：下载区只存原始文件，解压统一由 `stage.py` 完成；
- `data/frames`、`data/processed` 属于**派生数据**（抽帧 / shard），不在三区里重复存放；
- 同一个数据集只存一份，测试源通过 `dataset.yaml` 引用它，不拷贝字节。

### 8.2 依赖

```bash
pip install matplotlib                 # 出图（或 pip install -e ".[plot]"）
pip install "zarr>=2.18,<3" numcodecs  # 只有 GrandTour GT 需要（或 pip install -e ".[gt]"）
```

没有 matplotlib 时所有脚本仍可完成数据导出/指标计算（`--no-plot`），并给出安装提示。
结构设计、目录约定与数据卡格式见 **[docs/11_dataset_workspace.md](../docs/11_dataset_workspace.md)**。

### 8.3 合规提醒

- 学生主干 DINOv2-ViT-S/14：**Apache-2.0**；
- 教师 LingBot-Map 2.0 代码与权重：**CC BY-NC 4.0（非商用）** → 教师蒸馏出的学生权重不能直接商用交付；
- GT 路线（TartanGround CC BY 4.0 / GrandTour MIT）**不碰教师权重**，产物不受 NC 约束（保留数据集署名）；
- 必须用教师又要商用：换合法 teacher，或自采 + 合法数据重训。
