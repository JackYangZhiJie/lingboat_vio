# 11 · 数据集工作区与里程计对比图（download / train / test）

> 这份文档对应 `datasets/` 目录：**下载 → 解压 → 真值绘图 → 模型绘图 → 总线路图**。
> 目标不是再造一套数据流程，而是把已有能力（下载器、GT 解析、`run_odometry`、`eval_se3_metric`）
> 组织成企业级、可复现、每个数据集自带说明与脚本的结构。
>
> 只想照着做一遍、不想读结构设计 → 看 **[datasets/README.md](../datasets/README.md)**（下载→训练→测试→出图，每步带验收标准）。

## 0. 一图看懂

```text
datasets/
├── download/             ① 原始下载：脚本 + 原文件（zip/tar，不删不改）
│   ├── download.py           HF/直链数据集（TG / GrandTour / TUM）
│   └── <dataset>/            tartanground / grandtour / tum_rgbd
│
├── train/                ② 解压后的训练数据（每数据集一个子目录）
│   ├── stage.py              download -> train（解压/复制/校验）
│   ├── tartanground/
│   │   ├── README.md         来源 / 许可 / 目录 / 实测数字
│   │   └── plot_odometry.py  数据集自带 GT -> PNG
│   ├── grandtour/
│   │   ├── README.md
│   │   └── plot_odometry.py
│   └── tum_rgbd/
│       ├── README.md
│       └── plot_odometry.py  动捕 GT -> PNG
│
├── test/                 ③ 测试源（每子目录 = 独立数据源）
│   ├── tartanground_p1000/
│   ├── grandtour_20241001_112955/
│   ├── tum_pioneer_slam/
│   ├── _template/            新增测试源模板
│   └── plot_route_map.py     总线路图入口
│
└── plots/                所有图片 / 指标（可重画，git 忽略）
    ├── train/<dataset>/<seq>.png     # 训练区数据体检（每段一条数据集 GT）
    ├── test/<name>/*.png + *.json    # 测试源验收（GT / 模型 / 三线路线图 + 指标）
    └── compare/<自定义名>.png        # 手动多曲线对比（不参与验收）
```

## 1. 需求 → 命令对照

| 需求 | 命令 | 产物 |
|---|---|---|
| 下载数据集脚本 + `download` 存放原文件 | `python datasets/download/download.py --dataset tartanground grandtour --preset smoke --hf-mirror` | `datasets/download/<dataset>/` 原始 zip/tar |
| 训练数据集解压目录 + 每数据集 README | `python datasets/train/stage.py --dataset all` | `datasets/train/<dataset>/...` |
| 每数据集画自带里程计 | `python datasets/train/tartanground/plot_odometry.py` | `datasets/train/tartanground/_gt/<seq>/trajectory.*` + `datasets/plots/train/tartanground/<seq>.png` |
| 测试集每源 README | `datasets/test/<name>/README.md`（已写好 3 个） | 数据卡 `dataset.yaml` |
| 测试源自带里程计 → 图片 | `python datasets/test/<name>/plot_gt_odometry.py` | `<name>/gt/trajectory.*` + `plots/test/<name>/gt_odometry.png` |
| 模型输出里程计 → 图片 | `python datasets/test/<name>/plot_model_odometry.py --ckpt ...` | `outputs/odom/<seq>/trajectory.*` + `plots/test/<name>/model_odometry.png` |
| 教师伪 GT 单图 | `python scripts/test/plot/plot_trajectory.py --curve "teacher=..." --out ...` | `plots/compare/<name>_teacher.png` |
| GT + 教师双图 | `python scripts/test/plot/plot_route_map.py --gt ... --teacher ... --out ... --metrics-json ...` | `plots/compare/<name>_gt_vs_teacher.png` + `.json` |
| 总线路图（GT + 教师 + 模型） | `python datasets/test/plot_route_map.py <name> --ckpt ...` | `plots/test/<name>/route_map.png` + `route_map_metrics.json` |
| 任意曲线手动对比 | `python scripts/test/plot/plot_trajectory.py --curve ... --out ...` | `plots/compare/<自定义名>.png` |
| 一键重画全部 | `python datasets/plot_all.py --ckpt ... --with-route`（无权重时 `--skip-model`） | `datasets/plots/train/**` + `datasets/plots/test/**`（不含 `compare/`） |

### 1.1 plots 三个子目录（一句话）

| 目录 | 是什么 | 谁生成 | 是否参与验收 |
|---|---|---|---|
| `datasets/plots/train/` | 训练区**数据体检图**：每段一条数据集自带 GT | `datasets/train/*/plot_odometry.py` | 否 |
| `datasets/plots/test/` | 测试源**验收图**：GT / 模型 / 三线路线图 + 指标 | `datasets/test/<name>/plot_*.py`、`datasets/test/plot_route_map.py` | 是（看 `route_map_metrics.json` 与 `trajectory_summary.json → verdict`） |
| `datasets/plots/compare/` | **手动对比图**：任意多曲线组合，默认输出目录 | `scripts/test/plot/plot_trajectory.py` | 否 |

> 输入路径优先级与数据卡字段：见 [datasets/test/README.md](../datasets/test/README.md) §0。
> 速记：**train = 数据体检，test = 验收，compare = 手动对比**；三者都由 `.gitignore` 忽略，可随时重画。

## 2. ① 下载区

- `datasets/download/download.py` = `scripts/dataset/download/download_datasets.py` + 默认 `--output-dir datasets/download`；
- TUM 专用参数（`--to-shard/--make-videos/--only/--fps/...`）由 `download.py` 自动转给 `scripts/dataset/download/fetch_tum_samples.py`（默认 `--raw-dir datasets/download/tum_rgbd`）；
- 所有其余参数原样透传（`--preset/--minimal/--hf-mirror/--scenes/--max-sequences-per-scene/--dry-run/--yes`）；
- 原始文件**永不移动/删除**，`stage.py` 每次都可以从这里重新解压。

## 3. ② 训练区

```bash
python datasets/train/stage.py --dataset tartanground --dry-run
python datasets/train/stage.py --dataset all
```

默认源是 `datasets/download`（原始 zip/tar 的唯一落点）。
下载封装会拒绝 `--extract`，确保下载区只存原始文件。

规则：

1. TartanGround：解压 `image_*.zip`/`depth_*.zip` 到 `image_*/`、`depth_*/`；`metadata.zip` **原样复制**
   （位姿/内参直接读 zip，省一份盘）；
2. GrandTour：解压 `images/hdr_front.tar`，复制 `metadata/*.yaml` 与 `data/*.tar` GT；
3. TUM RGB-D：`*.tgz` 解压到 `tum_rgbd/<seq>/`；下载区已解压的目录直接复制；`--dataset all` 包含它；
4. 幂等：按压缩包**自身顶层目录**判断是否已解压，多个 zip 可以安全解到同一序列目录；
5. 安全：拒绝绝对路径与 `..` 穿越成员；
6. `plot_odometry.py` 在 `datasets/train` 下自动发现序列，每段一张图。

## 4. ③ 测试区

一个测试源 = 一个文件夹：

```text
datasets/test/<name>/
├── README.md               来源 / 许可 / 引用 / 实测数字 / 已知限制
├── dataset.yaml            机器可读数据卡
├── plot_gt_odometry.py     数据集自带里程计 -> PNG
├── plot_model_odometry.py  模型推理 -> PNG
├── gt/  model/  frames/    自动生成（gitignore）
```

`dataset.yaml` 关键字段：

```yaml
dataset: tartanground | grandtour | tum
data:
  raw_dir: ...            # 原始数据；可写列表，取第一个存在的（datasets/train 或 datasets/download）
  shard: ...              # 模型推理优先用 shard
  images: ...             # 没有 shard 时用帧目录
  images_archive: ...     # tar/zip 自动抽帧到 frames/（同样支持列表）
gt:
  kind: tartanground | tum | grandtour | shard | precomputed
  camera / fps / stride / stream / quat_order / orien
model:
  out_dir: outputs/odom/<seq>
teacher:
  trajectory: ""          # 教师伪 GT，没有就留空
```

临时换数据不用改 YAML：

```bash
plot_gt_odometry.py    --raw-dir <序列目录> [--camera lcam_front] [--stream cpt7_ie_tc_odometry]
plot_model_odometry.py --shard <npz> | --images <帧目录> | --images-archive <zip|tar>
```

新增测试源：`cp -r datasets/test/_template datasets/test/<new_name>`，改 YAML + README 即可。

## 5. 总线路图与指标

```bash
python datasets/test/plot_route_map.py tartanground_p1000 \
    --ckpt outputs/gct_small_vo_v1/stage1/best.pt
python datasets/test/plot_route_map.py --all --no-plot    # 只算指标
```

- 三条线：**dataset GT（黑实线）/ teacher pseudo-GT（橙虚线）/ model inference（蓝实线）**；
- `--align auto`（默认）：**逐条线判断**；只有长度比 `<0.3` 或 `>3`（明显任意尺度）才对该线做
  **仅显示**的 Sim(3) 拟合（图例标 `[display xN]`），长度接近 GT 时原样画（不掩盖真实误差）；
  帧对齐：GT 与锚定教师用 GT 第 0 帧 `inv(T0_gt) @ T`，模型/未锚定教师用各自第 0 帧 `inv(T0) @ T`
  （与单图一致）；`--align origin` 同帧对齐但不缩放，`--align none` 保留原生世界系；
  指标始终是严格 SE(3)，不受显示对齐影响；
- `route_map_metrics.json` 记录教师/模型 对 GT 的：`ate_se3_m`、`ate_position_m`、
  `scale_error_pct`、`rpe_trans_m`、`rpe_rot_deg`、`gt_length_m`、`pred_length_m`，
  以及每条线的输入路径/帧数/时长（`inputs`）和显示缩放因子（`display_scale`）；
- 路线图画的是相机中心：**教师线优先看 `ate_position_m`**（只比位置，不受教师旋转块约定影响）；
  `ate_se3_m` 是严格 SE(3) 值，教师旋转约定不同时会偏大；
- 默认 `auto` 保持真实米制偏差（教师可能比 GT 短）；想只看形状叠加可显式 `--align sim3`，
  图例会标 `[display xN]`，指标仍是原尺度；
- **视频只覆盖 GT 一段**时：新 `stitch_trajectories.py` 会把 `gt_window_start/end` 写进 teacher npz，
  `plot_route_map.py` 用它做**比较参考**（日志 `[window]`），图上仍画完整 GT 且保持 GT 第 0 帧坐标；
  旧 teacher 文件读同目录 `stitch_report.json`，都没有时可手工加 `--gt-window START END`；不想用内嵌窗口加
  `--no-gt-window`；锚定回退（`gt_anchor_fallback`）时不会写/用窗口；
- **帧率不同不能按索引硬比**：GrandTour GT 6961 帧 vs 教师 3387 帧时，
  会把两条线重采样到同一归一化时间网格再算 ATE/RPE；JSON 的 `frames` 是共同网格，
  `gt_frames` / `pred_frames` 才是原始帧数；
- `--strict`：缺教师或模型直接失败（默认是警告后画现有曲线）；
- 图例里的 `[display xN]` 是**显示缩放因子**，括号中的 `frames/length` 始终是原始文件的值；
  旧版把 Sim(3) 缩放后的长度写进图例，看起来会像换了一份教师数据。

> ⚠️ **角色不要标错**：TartanGround 的 GT shard（`convert_tartan_gt.py` 产出）里
> `pose_c2w_metric` 是**数据集真值**，不是教师伪 GT。只有 `convert_v2_npz.py`
> 从教师输出转出的 shard 才能填进 `teacher.trajectory`。

## 6. GT 导出工具（数据集 → 标准轨迹）

`scripts/dataset/convert/export_gt_trajectory.py` 把各数据集原生 GT 统一成
`trajectory.npz/.csv/.tum/_summary.json`（与运行时输出同 schema）。

| `--kind` | 输入 | 坐标系处理 |
|---|---|---|
| `tartanground` | `pose_<cam>.txt`（目录或 `metadata.zip`） | NED 相机轴旋转 -> OpenCV 相机轴；平移保留 NED 世界；绘图/指标第 0 帧对齐后与 shard 完全一致 |
| `tum` | `groundtruth.txt` | 已是 OpenCV 轴 c2w；时间戳归零 |
| `grandtour` | `cpt7_ie_tc_odometry`（zarr 目录或 `.tar`） | ENU -> OpenCV 世界（x east, y down, z north）；四元数默认 `xyzw`、body→ENU |
| `shard` | 任意 `.npz` shard | 直接复制 `pose_c2w_metric` |

示例：

```bash
python scripts/dataset/convert/export_gt_trajectory.py --kind tartanground \
    --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
    --out-dir datasets/test/tartanground_p1000/gt

python scripts/dataset/convert/export_gt_trajectory.py --kind grandtour \
    --mission-dir datasets/train/grandtour/2024-10-01-11-29-55 --stride 10 \
    --out-dir datasets/test/grandtour_20241001_112955/gt
```

> 在真实 P1000 上实测：609 帧、178.325 m，与 `P1000_metadata.json` 的路径长度 178.325 m 一致。

## 7. 通用绘图工具

```bash
# 任意轨迹文件（npz/tum/csv），支持多曲线 + 参考指标
python scripts/test/plot/plot_trajectory.py \
    --curve "dataset GT=datasets/test/tartanground_p1000/gt/trajectory.npz" \
    --curve "model=outputs/odom/tg_abandonedcable_p1000/trajectory.npz" \
    --reference "dataset GT" --metrics-json datasets/plots/compare/tartanground_p1000_metrics.json \
    --out datasets/plots/compare/tartanground_p1000_gt_vs_model.png
```

- 平面：`--plane xz|xy|yz`（默认 `xz`，相机轴 x 右 / y 下 / z 前，地面是 X-Z）；
- 对齐：`--align origin|none`（默认 origin）；
- 无 matplotlib 时：`--no-plot` 仍可导出/算指标；要出图会以退出码 3 提示安装。

## 8. 依赖与降级行为

```bash
pip install matplotlib                 # 或 pip install -e ".[plot]"
pip install "zarr>=2.18,<3" numcodecs  # 或 pip install -e ".[gt]"（仅 GrandTour GT）
```

| 缺依赖 | 行为 |
|---|---|
| matplotlib | 导出/指标正常（`--no-plot`）；画图命令退出码 3 + 安装提示 |
| zarr | GrandTour GT 导出退出码 3 + 安装提示；TartanGround/TUM/shard 不受影响 |

## 9. 常见问题

**Q：为什么教师、GT、模型帧数都不一样？**
这通常不是 bug：GrandTour GT 是 20 Hz 每 10 个样本导出（6961 帧），教师按视频帧输出（3387 帧），
模型可能再少几帧冷启动。总线路图会把两条线重采样到**同一归一化时间网格**再算 ATE/RPE，
所以 JSON 里 `frames` 是共同网格长度，`gt_frames` / `pred_frames` 才是原始帧数。

**Q：TartanGround 需要教师吗？**
不需要。自带真实深度 + 位姿，`convert_tartan_gt.py` 直接出 shard（`datasets/train/README.md` §4.1）。
也正因如此，**它的 GT shard 不是教师伪 GT**。

**Q：GrandTour 直接推理准吗？**
`hdr_front` 是等距鱼眼，学生模型按针孔训练；直接 `--images` 只适合看轨迹形状。
精度验收请用教师转出的 shard（内参/画布已对齐），见 `docs/05`。

**Q：本机没有 GPU / 没有 ckpt 能做什么？**
可以完成：下载、解压、GT 导出、GT 绘图、指标计算、模板校验。
模型图需要 `--ckpt`（或 `$LINGBOT_CKPT`）；脚本会给出三种提供权重的方式。

**Q：图片在哪里？**
全部在 `datasets/plots/`：

```text
datasets/plots/train/<dataset>/<seq>.png     # 训练区数据体检
datasets/plots/test/<name>/gt_odometry.png  # 测试源 GT
datasets/plots/test/<name>/model_odometry.png
datasets/plots/test/<name>/route_map.png
datasets/plots/test/<name>/route_map_metrics.json
datasets/plots/compare/<自定义名>.png       # 手动对比（plot_trajectory.py 默认输出目录）
```

`plots/train` 只用于确认数据/GT 解析正确，**不是模型预测**；验收看 `plots/test`。

> `run_odometry.py --plot` 写 `trajectory.png`（`video_to_odometry.py` 写 `model_odometry.png`；
> 教师诊断 `auto_odometry.py` 写 `outputs/odom_teacher/<seq>/teacher_vs_model.png`）
> 都是**运行时调试图**，与 `datasets/plots/` 的验收图不是同一套产物。

## 10. 服务器已有数据：零迁移操作手册

> 数据只有两处：`datasets/download/`（原始 zip/tar）和 `datasets/train/`（解压后）。
> 不需要移动、复制或重命名任何数据。

### 10.1 同步代码（只覆盖代码，不动数据）

Windows 侧（本机已装好打包/上传脚本）：

```powershell
cd d:\LeanwoProgram\lingbot\lingbot_mono_vo\scripts
.\deploy_source.ps1
```

或在服务器上 `git pull` / 解包源码。

### 10.2 安装可选依赖（服务器 venv）

```bash
cd ~/Program/lingbot_mono_vo
conda deactivate 2>/dev/null || true   # 先退出 conda，再激活项目 venv
source .venv/bin/activate

# 直接装三个包，避免重新解析 torch 依赖
pip install matplotlib 'zarr>=2.18,<3' numcodecs
python -c "import matplotlib, zarr, numcodecs; print('plot/gt deps OK')"
```

### 10.3 先体检现有数据

```bash
python scripts/dataset/download/check_raw_datasets.py          # 0=完整；2=有缺失
ls datasets/download/tartanground/*/*/*       # 原始 zip
ls datasets/train/tartanground/*/*/*          # 解压后（没解压先跑 stage.py）
ls -lh outputs/gct_small_vo_v1/stage*/best.pt # 找到 ckpt
```

### 10.4 直接用现有数据出 GT 图（推荐路径）

```bash
python datasets/train/tartanground/plot_odometry.py     # 所有 TG 序列
python datasets/train/grandtour/plot_odometry.py        # GrandTour GT（zarr）
python datasets/test/tartanground_p1000/plot_gt_odometry.py
python datasets/test/grandtour_20241001_112955/plot_gt_odometry.py
```

产物：`datasets/plots/train/...`、`datasets/plots/test/...`；手动对比图写到 `datasets/plots/compare/...`。

### 10.5 模型图与总线路图（服务器有 ckpt，直接跑）

```bash
CKPT=outputs/gct_small_vo_v1/stage1/best.pt

# 模型输出里程计（优先复用已有 trajectory.npz，否则运行 run_odometry）
python datasets/test/tartanground_p1000/plot_model_odometry.py --ckpt $CKPT
python datasets/test/tartanground_p1000/plot_model_odometry.py --ckpt $CKPT --with-gt

# 总线路图：GT + 教师伪 GT + 模型
# --teacher 可选；TartanGround 的 GT shard 不是教师，别填错
python datasets/test/plot_route_map.py tartanground_p1000 --ckpt $CKPT \
    --teacher data/processed/<教师转出的 npz 或 shard>

# GrandTour：dataset.yaml 已默认 teacher=data/processed/gt_20241001_112955_teacher.npz
# （由 gt_20241001_112955_p1..p5.npz 拼接得到；没跑过教师时这条线会自动跳过）
python datasets/test/plot_route_map.py grandtour_20241001_112955 --ckpt $CKPT
```

### 10.6 序列名/路径与内置测试源不一致时

不用改数据卡，先用命令行覆盖：

```bash
# GT：任意 TG 序列 / GrandTour mission
python datasets/test/tartanground_p1000/plot_gt_odometry.py \
    --raw-dir datasets/train/tartanground/<Scene>/<Data_*>/<P####> --refresh
python datasets/test/grandtour_20241001_112955/plot_gt_odometry.py \
    --raw-dir datasets/train/grandtour/<mission> --refresh

# 模型：任意 shard / 帧目录 / 压缩包
python datasets/test/tartanground_p1000/plot_model_odometry.py \
    --ckpt $CKPT --shard data/processed/<seq>.npz
python datasets/test/tartanground_p1000/plot_model_odometry.py \
    --ckpt $CKPT --images data/frames/<seq>
python datasets/test/tartanground_p1000/plot_model_odometry.py \
    --ckpt $CKPT --images-archive datasets/download/tartanground/<...>/image_lcam_front.zip
```

需要长期复用时：`cp -r datasets/test/_template datasets/test/<new_name>`，改 `dataset.yaml` 与 README。

### 10.7 可选：把数据解压到训练区（会多占一份盘）

`stage.py` 会把解压结果写入 `datasets/train`：

```bash
python datasets/train/stage.py --dataset all --dry-run      # 先看会做什么
python datasets/train/stage.py --dataset all                # TG 图像 1.5GB+，按需
python datasets/train/stage.py --dataset grandtour --skip-images  # 只复制 GT/metadata，几乎不占盘
```

不跑 `stage.py` 时，10.4/10.5 会因找不到 `datasets/train` 下的数据而失败；`stage.py` 只解压/复制，不会删 `datasets/download` 里的原包。

### 10.8 以后新下载的数据放哪

```bash
# 唯一规范落点
python datasets/download/download.py --dataset tartanground --preset small \
    --max-sequences-per-scene 2 --hf-mirror
```

### 10.9 不要做的事

- **不要** `python scripts/ops/deploy/clean.py --all --yes`（会删 `data/` 下的派生数据；`datasets/` 不受影响）。
- **不要** 用 `download.py --extract`（会被拒绝；解压统一走 `stage.py`）。
- `plot_all.py` 全量跑时，若缺 TUM 数据或 ckpt 会报告失败；服务器上按 10.4/10.5 按需跑，
  或先 `python datasets/plot_all.py --skip-model` 只画数据集 GT。
