# datasets/test · ③ 测试数据集区

> 每个子目录 = **一个独立数据源**（README 说明来源 + `dataset.yaml` 数据卡 +
> `plot_gt_odometry.py` + `plot_model_odometry.py`）。
> 测试源只写"配置"，不复制大文件：数据可以来自 `datasets/train/`、`datasets/download/` 或 `data/processed/`。
>
> `datasets/train/stage.py --select` / `--all-unextracted` 解压后会自动生成对应测试源；
> 手动复制 `_template` 只用于自定义数据卡。
> 自动生成的 TartanGround 测试源按具体路径命名：`tg_<scene>_<route>_<seq>`（省略 route 的 `Data_` 前缀），
> 例如 `tartanground/AbandonedSchool/Data_omni/P0002` → `datasets/test/tg_abandonedschool_omni_p0002/`；
> 仓库里已有的手工维护测试卡（如 `tartanground_p1000/`）保留原名。
>
> 主流程见 [datasets/README.md](../README.md) §2 / §4；本文是 **验收、三线图与出图排错** 的详细手册。

## 0. 输入从哪来、图出到哪（先看这张总表）

一次出图只有三样东西：**只读输入 → 可复用的中间轨迹 → 可重画的最终图片**。
输入路径全部写在测试源的 `dataset.yaml` 里，命令行参数可以临时覆盖。

> **中间轨迹是什么？** 画图前统一格式的位姿文件（`trajectory.npz` / `.csv` / `.tum`）。
> PNG 和 ATE/RPE 都从它生成，所以它只是“可复用、可重画”的源文件，**不是额外结果**。
> 只想要图片时可以不管它；只有要做双图/三图对比、或者不想重跑推理时，才需要它的路径。

### 0.1 一张总表

| 出图类型 | 运行脚本 | 输入（按优先级） | 中间轨迹（可复用 / 可重画） | 最终产物 |
|---|---|---|---|---|
| 训练区：数据集自带里程计 | `datasets/train/<dataset>/plot_odometry.py` | `datasets/train/<dataset>/...`（`data/raw/<dataset>` 仅遗留回退） | `datasets/train/<dataset>/_gt/<seq>/trajectory.{npz,csv,tum}` | `datasets/plots/train/<dataset>/<seq>.png` |
| 测试源：数据集自带里程计 | `datasets/test/<源>/plot_gt_odometry.py` | `--raw-dir` ＞ `gt.raw_dir` ＞ `data.raw_dir` | `datasets/test/<源>/gt/trajectory.*`（`gt.out_dir`） | `datasets/plots/test/<源>/gt_odometry.png` |
| 测试源：大模型输出里程计 | `datasets/test/<源>/plot_model_odometry.py --ckpt ...` | 已有 `model.out_dir/trajectory.npz` 就复用（`--rerun` 强制重跑）；否则 `data.shard` ＞ `data.images` ＞ `data.images_archive` | `outputs/odom/<seq>/trajectory.*` + `trajectory_summary.json`（`model.out_dir`） | `datasets/plots/test/<源>/model_odometry.png` |
| 测试源：总线路图（GT + 教师 + 模型） | `datasets/test/plot_route_map.py <源> --ckpt ...` | GT（同上）+ `teacher.trajectory`（可选）+ 模型轨迹（同上；没现成轨迹时会复用或推理） | 复用上面两条轨迹，不新写轨迹 | `datasets/plots/test/<源>/route_map.png` + `route_map_metrics.json`；有教师时另出 `teacher_odometry.png` |
| 任意多曲线对比（手动） | `scripts/test/plot/plot_trajectory.py --curve ...` | 任意 `.npz` / `.tum` / `.csv` | — | `datasets/plots/compare/<自定义名>.png`（默认 `trajectory.png`） |

> 口诀：**raw_dir 找数据，shard 最优先；有轨迹就复用，`--rerun` 才重跑；teacher 只认教师转换出的伪 GT。**

### 0.2 `datasets/plots/` 的三个子目录

```text
datasets/plots/
├── train/<dataset>/<seq>.png              # ① 训练区数据体检图（每段一条 GT，无模型/教师）
├── test/<源>/gt_odometry.png              # ② 测试源：数据集 GT
├── test/<源>/model_odometry.png           # ③ 测试源：模型推理
├── test/<源>/route_map.png                # ④ 测试源：GT + 教师 + 模型 三线合一
├── test/<源>/route_map_metrics.json       # ④ 测试源：严格 SE(3) 指标
├── test/<源>/teacher_odometry.png         # ④ 测试源：教师伪 GT 单图（有教师时自动产出）
└── compare/<自定义名>.png                 # ⑤ 手动多曲线对比（不参与验收）
```

- **`plots/train/`**：训练区的**数据体检图**，用来确认“解压后的数据 / GT 解析正确”。
  每段序列一张，只有数据集自带 GT；**不是模型预测**，不参与 PASS/FAIL。
- **`plots/test/`**：**验收区**。每个测试源固定四件套（GT 图 / 模型图 / 三线路线图 / 教师单图），
  外加 `route_map_metrics.json`。`python datasets/plot_all.py --with-route` 写的就是这里。
- **`plots/compare/`**：**临时对比区**，给 `scripts/test/plot/plot_trajectory.py` 手动组合曲线用；
  `plot_all.py` **不会**写它，也不参与验收结论。想留档就自己命名成有意义的文件名。

> `plots/train/` 和 `plots/test/` 里可能都有同一段数据的 GT 图（例如 TartanGround P1000）：
> 前者是训练区批量体检，后者是固定测试源的验收基线，**重复是正常的**，看文件名和目录即可区分。
> 测试源 `datasets/test/<源>/gt/` 是**中间轨迹**（npz/csv/tum），不是图片；图片都在 `datasets/plots/`。
>
> 文件名规则：`plots/train/` 用序列路径 slug（小写、非字母数字转 `_`），例如
> `tartanground/abandonedcable_data_diff_p1000.png`、`grandtour/2024_10_01_11_29_55.png`；
> `plots/test/<源>/` 文件名固定为 `gt_odometry.png` / `model_odometry.png` / `route_map.png` /
> `teacher_odometry.png`（仅该源有教师时）。

> 另有 `run_odometry.py --plot` 在 `outputs/odom/<seq>/` 里写的 `trajectory.png`
> （`video_to_odometry.py` 写 `model_odometry.png`；教师诊断 `auto_odometry.py` 写
> `outputs/odom_teacher/<seq>/teacher_vs_model.png`）：那是**运行时调试图**，不属于
> `datasets/plots/` 的三类验收产物；验收请以 `plots/test/<源>/model_odometry.png` /
> `route_map.png` 和 `route_map_metrics.json` 为准。
>
> ⚠️ 路线图图例里的 `[display xN]` 表示该线为了显示做了 Sim(3) 缩放；
> 括号里的 `frames / length` 始终是**原始文件**的值。`--align auto` 现在是**逐条线判断**：
> 只有长度比 `<0.3` 或 `>3` 的任意尺度线才做显示拟合；长度接近 GT 的线原样画（不掩盖漂移/抖动）。
> 帧对齐：GT 与锚定教师用 `inv(T0_gt) @ T`；模型 / 未锚定教师用各自第 0 帧 `inv(T0) @ T`（与单图一致）。

### 0.3 输入路径优先级（排错先看这里）

| 用途 | 命令行覆盖 | 数据卡字段 | 找不到时 |
|---|---|---|---|
| GT 原始目录 | `plot_gt_odometry.py --raw-dir` | `gt.raw_dir` → `data.raw_dir` | 直接报错（退出码 2），并打印已尝试的路径 |
| GT 读取方式 | — | `gt.kind` | 必须是 `tartanground / tum / grandtour / shard / precomputed` |
| 模型输入 | `--shard` / `--images` / `--images-archive` | `data.shard` → `data.images` → `data.images_archive` | 三者都没有时报错；archive 会自动解到 `datasets/test/<源>/frames/` |
| 模型轨迹复用 | `--trajectory` / `--rerun` / `--out-dir` | `model.out_dir` | 没有 `trajectory.npz` 才运行 `run_odometry.py` |
| 模型权重 | `--ckpt` | `model.ckpt` | 最后读 `$LINGBOT_CKPT`；都没有时报错 |
| 教师伪 GT | `plot_route_map.py --teacher` | `teacher.trajectory` | 只画 GT + 模型；加 `--strict` 才失败 |
| 图片输出 | `--out` | `plots.dir` | 默认 `datasets/plots/test/<源>/` |

> 只有 `gt.kind=precomputed`（直接给 `gt.trajectory`）和 `gt.kind=shard`（直接给 `gt.shard`）
> 不读 `raw_dir`；其他 kind 才走 `raw_dir`。
> `--shard/--images/--images-archive` 三者互斥，命令行给哪个就只读哪个（其余字段会被临时清空）。
>
> ⚠️ **GrandTour 现有两套 seq 命名，不要按名字猜目录**：
> `data/processed/*` 用下划线 `gt_20241001_112955`（转换时的 `--seq`），
> `outputs/odom/*` 用连字符 `gt_2024-10-01-11-29-55`（mission 原名，写在 `model.out_dir`）。
>
> ⚠️ **shard 里的 GT 可能是教师伪 GT**（GrandTour 的 p1..p5）：用它做模型输入没问题
> （提供图像/内参），但 `outputs/odom/<seq>/trajectory_summary.json` 里的 ATE/RPE 是对
> **教师伪 GT** 算的；对**数据集真值**的验收结论以 `plots/test/<源>/route_map_metrics.json` 为准。

### 0.4 只验证不画图

```bash
# 只导出测试源 GT（写 gt/trajectory.*），不生成 PNG
python datasets/test/<源>/plot_gt_odometry.py --no-plot

# 只确认模型输入/轨迹（写 outputs/odom/<seq>/trajectory.*），不生成 PNG
python datasets/test/<源>/plot_model_odometry.py --ckpt <best.pt> --no-plot

# 只算三线指标（写 route_map_metrics.json），不生成 PNG
python datasets/test/plot_route_map.py <源> --ckpt <best.pt> --no-plot
```

### 0.5 对比出图：单图 / 双图 / 三图

> 以 `grandtour_20241001_112955` 为例（它同时有 GT、教师伪 GT、模型三种线）。
> TartanGround 默认没有教师线；要看 TG 的教师只能按 §5.4 额外造一份，仅作对比。
> 以下命令都在**仓库根目录**执行（先激活项目 venv；Windows 是 `.venv\Scripts\activate`）。

#### ① 单图：只看一条线

```bash
# ①-1 只看数据集真值
python datasets/test/grandtour_20241001_112955/plot_gt_odometry.py

# 最终图片：
#   datasets/plots/test/grandtour_20241001_112955/gt_odometry.png
# 可复用的中间轨迹（可忽略；下一节 GT+教师 会用到）：
#   datasets/test/grandtour_20241001_112955/gt/trajectory.npz


# ①-2 只看教师伪 GT（推荐：route map 会自动写 teacher_odometry.png）
python datasets/test/plot_route_map.py <源> --no-model   # 只 GT + 教师，图更干净
# 产物：datasets/plots/test/<源>/teacher_odometry.png

# 或手动用通用绘图（可自定义 out/颜色）
python scripts/test/plot/plot_trajectory.py \
  --curve "teacher pseudo-GT=data/processed/gt_20241001_112955_teacher.npz" \
  --out datasets/plots/compare/grandtour_teacher.png

# 输入：data/processed/gt_20241001_112955_teacher.npz
# 最终图片：datasets/plots/compare/grandtour_teacher.png


# ①-3 只看模型推理
python datasets/test/grandtour_20241001_112955/plot_model_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 最终图片：
#   datasets/plots/test/grandtour_20241001_112955/model_odometry.png
# 可复用的中间轨迹（可忽略；已有 trajectory.npz 会复用，--rerun 才重跑）：
#   outputs/odom/gt_2024-10-01-11-29-55/trajectory.npz
```

- 教师单图：测试源入口 `plot_route_map.py` 会**自动**写 `teacher_odometry.png`（不想写加 `--no-teacher-plot`）；
  只想手动组合时仍可用 `scripts/test/plot/plot_trajectory.py`；
- **坐标统一到相机第 0 帧**再画：GT 与锚定教师都用 GT 第 0 帧（`inv(T0_gt) @ T`，保持相对位置）；
  模型 / 未锚定教师用各自第 0 帧（`inv(T0) @ T`），与 `plot_model_odometry.py` / `run_odometry --plot`
  完全同一约定（数据集世界系不一定是相机系：TartanGround 是 NED，z 轴朝下，直接按原始 `x/z`
  投影会把整条路线压成一条直线）；所以路线图和单图的坐标/朝向/尺度一致；
- `--align none` 保留原始世界系，仅供调试（日志会警告“投影几乎是直线”）；
- 中间轨迹目录里还有 `trajectory_summary.json`：画图不需要它，但**验收 PASS/FAIL 要看它**（§3）；
- 教师是任意尺度时，图上的“米”只是教师自己的单位，**只看形状，不看绝对长度**；
- 教师还没拼成整条时，可把 `..._teacher.npz` 临时换成 `..._p1.npz`，但那只覆盖前 1/5，不能当全段结论。

#### ② 双图：数据集真值 + 教师伪 GT

```bash
# 先生成测试源的 GT 中间轨迹（已存在会复用）
python datasets/test/grandtour_20241001_112955/plot_gt_odometry.py --no-plot

# 中间轨迹（若不存在）：
#   datasets/test/grandtour_20241001_112955/gt/trajectory.npz
#   datasets/test/grandtour_20241001_112955/gt/trajectory.csv
#   datasets/test/grandtour_20241001_112955/gt/trajectory.tum
#   datasets/test/grandtour_20241001_112955/gt/trajectory_summary.json

# 两条线：GT + 教师（不传 --pred；日志里 [warn] 缺少 pred 是正常的）
# 这里的 --gt 就是 ①-1 生成的中间轨迹
python scripts/test/plot/plot_route_map.py \
  --gt datasets/test/grandtour_20241001_112955/gt/trajectory.npz \
  --teacher data/processed/gt_20241001_112955_teacher.npz \
  --out datasets/plots/compare/grandtour_gt_vs_teacher.png \
  --metrics-json datasets/plots/compare/grandtour_gt_vs_teacher.json

# 产物：
#   datasets/plots/compare/grandtour_gt_vs_teacher.png
#   datasets/plots/compare/grandtour_gt_vs_teacher.json
```

- 教师世界系/尺度与 GT 不一致时，加 `--align sim3`（**只影响显示**，`metrics.json` 仍是严格 SE(3)）；
- 想同时看 GT + 模型：把 `--teacher ...` 换成 `--pred outputs/odom/gt_2024-10-01-11-29-55/trajectory.npz`；
- 也可以直接用 `plot_model_odometry.py --with-gt`，它会把 GT 叠加到
  `datasets/plots/test/grandtour_20241001_112955/model_odometry.png`（不额外写 `datasets/plots/compare/`）。

#### ③ 三图：数据集真值 + 教师伪 GT + 模型推理

```bash
python datasets/test/plot_route_map.py grandtour_20241001_112955 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 输入（已存在会复用）：
#   datasets/test/grandtour_20241001_112955/gt/trajectory.npz
#   data/processed/gt_20241001_112955_teacher.npz
#   outputs/odom/gt_2024-10-01-11-29-55/trajectory.npz
# 产物：
#   datasets/plots/test/grandtour_20241001_112955/route_map.png
#   datasets/plots/test/grandtour_20241001_112955/route_map_metrics.json
#   datasets/plots/test/grandtour_20241001_112955/teacher_odometry.png（有教师时）
```

- 教师路径默认读 `dataset.yaml → teacher.trajectory`；数据卡没配就加 `--teacher ...`；
- 缺教师或缺模型只 `[warn]`；要强制三线齐全加 `--strict`，只算指标加 `--no-plot`；
- **只想看 GT + 教师（不看模型）**：加 `--no-model`，不需要 `--ckpt`，图更干净。

#### ④ 其他组合：教师 + 模型（不含 GT）

```bash
python scripts/test/plot/plot_trajectory.py \
  --curve "teacher pseudo-GT=data/processed/gt_20241001_112955_teacher.npz" \
  --curve "model inference=outputs/odom/gt_2024-10-01-11-29-55/trajectory.npz" \
  --out datasets/plots/compare/grandtour_teacher_vs_model.png

# 产物：datasets/plots/compare/grandtour_teacher_vs_model.png
```

> `plot_trajectory.py` 默认只做第 0 帧对齐、不做 Sim(3)；两条线尺度差很大时只适合看形状。
> 以 GT 为参考的对比（`auto/sim3` 显示对齐 + 严格指标）统一用 `plot_route_map.py`。

## 1. 现有测试源

| 目录 | 来源 | 自带 GT | 适合测什么 |
|---|---|---|---|
| `tartanground_p1000/` | TartanGround（仿真，CC BY 4.0） | `pose_lcam_front.txt`（真实 6-DoF） | 域内基础精度（**训练集内**） |
| `tartanground_p0000/` | TartanGround（仿真，CC BY 4.0） | `pose_lcam_front.txt`（真实 6-DoF） | **留出验证**：AbandonedFactory / P0000，不在 train_manifest |
| `grandtour_20241001_112955/` | GrandTour ETH-1（真实野外，MIT） | Novatel IE 里程计（zarr） | 长距离/真实四足域 |
| `tum_pioneer_slam/` | TUM RGB-D（真实室内，CC BY 4.0） | 动捕 `groundtruth.txt` | 与训练集完全独立的第三方验证 |
| `_template/` | 模板 | — | 新增测试源时复制它 |

## 2. 每个测试源怎么用

```bash
cd /home/miji001/Program/lingbot_mono_vo
source .venv/bin/activate

# 1) 数据集自带里程计 -> datasets/test/<name>/gt/trajectory.* + plots/gt_odometry.png
python datasets/test/tartanground_p1000/plot_gt_odometry.py

# 2) 大模型输出里程计 -> outputs/odom/<seq>/trajectory.* + plots/model_odometry.png
python datasets/test/tartanground_p1000/plot_model_odometry.py \
    --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 3) 总线路图：数据集真值 + 教师伪 GT + 模型推理
python datasets/test/plot_route_map.py tartanground_p1000 \
    --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 全部测试源一次跑（每个源独立报告；缺数据/权重会给出原因）
python datasets/test/plot_route_map.py --all --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

各脚本常用参数：

- 通用：`--no-plot`（只导出/算指标，无需 matplotlib）、`--plane xz|xy|yz`（默认 xz）；
- GT 脚本：`--refresh` 强制重新导出；
- 模型脚本：`--ckpt` / 环境变量 `LINGBOT_CKPT`、`--rerun`、`--trajectory <已有轨迹>`、`--with-gt`；
- 总线路图：`--refresh-gt`、`--strict`（缺教师/模型直接失败）、`--ckpt`、`--no-model`（只看 GT + 教师）；`--all` 时每个源写到自己的 `plots.dir`。

## 3. 数据集验收（单模型轨迹）

**只出一条模型轨迹 + 指标**（最直接）：

```bash
python scripts/test/odometry/run_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --shard data/processed/tg_abandonedcable_p1000.npz \
  --out-dir outputs/odom/tg_abandonedcable_p1000 \
  --plot
```

产物 `outputs/odom/tg_abandonedcable_p1000/`：

| 文件 | 内容 |
|---|---|
| `trajectory.npz` | `pose_c2w_metric [N,4,4]` + `timestamps` + `path_length_m` |
| `trajectory_summary.json` | 帧数、路径长度、ATE/RPE、`verdict`、`ckpt_step` |
| `*.png` | 俯视轨迹图（`--plot`） |

**PASS/FAIL 判据**（`trajectory_summary.json → verdict`）：

| 指标 | 通过阈值 |
|---|---|
| `scale_error_pct` | ≤ 5 % |
| `ATE / GT 长度` | ≤ 5 % |
| `rpe_rot_deg` | ≤ 0.5° |

> `ckpt_step < 10000` 会打印"冒烟权重"警告：2000 步的权重**不能**用来验收。

## 4. 三条线怎么看

| 线 | 颜色 | 是什么 | 什么时候有 |
|---|---|---|---|
| **dataset GT** | 黑实线 | 数据集自带真值（TartanGround 位姿 / TUM 动捕 / GrandTour Novatel IE） | 每个测试源都有 |
| **teacher pseudo-GT** | 橙虚线 | LingBot-Map 2.0 教师转出的 shard | 只对跑过教师的源（GrandTour / 自拍视频）；**TartanGround 不建议跑教师** |
| **model inference** | 蓝实线 | 学生模型 `run_odometry` 输出 | 有 `best.pt` 且推理过才有 |

> `--align auto`（默认）：**逐条线**决定；只有长度比 `<0.3` 或 `>3`（明显任意尺度）才对这条线做
> **显示 Sim(3)**（图例标 `[display xN]`）；长度接近 GT 的线原样画，不掩盖漂移/抖动/形状误差。
> 帧对齐：GT 与锚定教师都用 `inv(T0_gt) @ T`（保持相对位置）；模型/未锚定教师用各自
> `inv(T0) @ T`（与 `plot_gt_odometry.py` / `plot_model_odometry.py` 同一相机系）。
> `--align origin` 同帧对齐但不做尺度拟合；`--align none` 保留原生世界系。
> 指标始终是严格 SE(3)，不受显示对齐影响。
>
> **帧数不同是正常的**：GrandTour 教师 3387 帧（按视频帧），GT 6961 帧（20 Hz 每 10 个样本），
> 模型可能再少几帧冷启动。指标计算前会按归一化时间重采样到同一网格，不再按帧索引硬比。

> ⚠️ 注意角色区分：**TartanGround 的 GT shard 里 `pose_c2w_metric` 是数据集真值，不是教师伪 GT**。
> 只有经 `convert_v2_npz.py` 从教师输出转出的 shard 才能标成 `teacher pseudo-GT`。
> 测试源的 `dataset.yaml` 里 `teacher.trajectory` 是显式配置项，避免张冠李戴。

## 5. 总线路图（GT + 教师 + 模型）

> **只记一句**：有 `best.pt` → 执行 §5.1 那条命令 → 得到 `route_map.png` + `route_map_metrics.json`。

### 5.1 一条命令出「路线图」（推荐）

```bash
# 单个测试源：GT + 教师（有就画）+ 模型 → 合成一张
python datasets/test/plot_route_map.py grandtour_20241001_112955 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 所有测试源（缺数据的源会报错跳过）
python datasets/test/plot_route_map.py --all \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

> **还没训练模型？** 去掉 `--ckpt` 直接跑同一条命令即可：会提示 `[warn] 模型轨迹不可用`，
> 但图照常输出，只是只有 GT（和已配置的教师线）。

产物：

```text
datasets/plots/test/<源名>/route_map.png            ← 三条线在一张图
datasets/plots/test/<源名>/route_map_metrics.json   ← 严格 SE(3) 指标
datasets/plots/test/<源名>/teacher_odometry.png     ← 教师伪 GT 单图（该源有教师时自动产出）
```

- 缺教师或缺模型只打印 `[warn]`，图照画；要求三条线必须齐全：加 `--strict`；
- 只想要指标不要图：加 `--no-plot`（教师单图也不写）；不想写教师单图：加 `--no-teacher-plot`；
- **开工前先把每条曲线对齐到相机第 0 帧**（日志 `[align] frame: gt, teacher -> GT frame 0 ...;
  pred -> own frame 0 ...`）：GT 与锚定教师共享 `inv(T0_gt) @ T`，模型 / 未锚定教师用各自的
  `inv(T0) @ T`（模型绝不能套 GT 的 T0，否则会被 GT 相机朝向转 90° 且坐标/方向与单图不一致）；
  数据集世界系不一定是相机系（TartanGround 是 NED，z 轴朝下），直接按原始 `x/z` 投影
  会把整条路线压成**一条直线**（长度/指标都对，只有图不对）；
- 日志会逐条打印 `[align] auto ... -> none/sim3`：长度接近 GT 的线一律 `none`；
  只有长度比 `<0.3` 或 `>3` 的任意尺度线才单独做 `sim3`（只影响显示）；
- 图例里的 `[display xN]` 只影响显示；`route_map_metrics.json → display_scale` 有记录；
- **想看教师和 GT 的形状叠加（允许显示缩放）**：默认 `auto` 已经会按需拟合；
  也可显式加 `--align sim3` 强制所有非 GT 线都做显示拟合；
- **想看原生世界系/米制偏差**：加 `--align none`，不做任何显示调整（日志会警告
  “投影几乎是直线”类退化——那只说明世界系不是相机系，不是数据坏了）；
- `route_map_metrics.json` 同时给 `ate_se3_m`（严格 SE(3)）和 `ate_position_m`
  （只比相机中心，**教师线看这个**，因为教师旋转块约定不同）；
- 诊断三个位置误差一起看：`ate_position_m`（严格）、`ate_position_sim3_m`
  （全局 Sim(3) 后的位置误差，仅诊断）和 `ate_position_arclength_m`
  （按弧长归一化后的形状误差）。严格和 Sim(3) 都大、弧长也大 → 教师**局部形状**
  走错（抄近路/漏弯）；严格大但 Sim(3) 很小 → 主要是全局尺度/旋转；
  严格大但弧长很小 → 形状对，速度/时间映射不一致；
- **教师线为什么方向完全不对？** 教师 2.0 输出在自己的一套世界坐标系里（可能旋转/翻转）。
  默认 `--align auto` **逐条线判断**：已锚定的教师保持原样（通常 `none`），
  任意尺度/世界系不一致的线才单独切 `sim3`，不会再因为模型尺度异常把教师一起缩放；
  也可显式用 `--align sim3` 看形状叠加（按弧长重采样后拟合 Sim(3)：旋转+缩放+平移；
  **指标仍是严格 SE(3)**）。`--align scale` 只缩放不旋转，仅适合"方向一致、只有尺度差"的情况。
  `--align origin` 只做 GT 第 0 帧对齐（与单图一致，不缩放不旋转额外拟合）。

### 5.2 teacher 只改 `dataset.yaml`

只有 GrandTour / 自拍视频有教师。打开对应测试源的 `dataset.yaml`，填一行即可：

```yaml
# datasets/test/grandtour_20241001_112955/dataset.yaml
teacher:
  trajectory: data/processed/gt_20241001_112955_teacher.npz
```

> ⚠️ TartanGround 的 GT shard 是**真值**，不是教师，不要填进 `teacher`。

### 5.3 教师被切成 p1..p5：拼接与锚定

> ⚠️ **`--overlap` 必须等于切段时实际用的值**：
> - **新切段推荐 60 帧**（10 fps ≈ 6 s）；`prepare_all` / `extract_frames` 默认已是 60，
>   直接跑 `split_frames.py` 时要显式 `--overlap 60`；
> - 旧版 p1..p5 是 **8 帧**重叠，stitch 时必须显式 `--overlap 8`；
> - 要把 8 升级到 60，需要重新切段 + 重跑教师（见本节末尾）。

**教师线和 GT 对不上，先看 `route_map` 启动日志的这三行：**

1. `[input] teacher path=...`：必须是拼接后的 `..._teacher.npz`，不是 `p1.npz`、
   也不是旧的连字符文件（如 `gt_2024-10-01-11-29-55.npz`）；
2. `[input] teacher ... frames=3387 duration=348.0 s length=...`：
   GrandTour 锚定后通常约 **173.9 m vs GT 200.4 m**（约短 13%，教师自身低估，属正常）；
3. `[align] auto teacher ... -> none/sim3`：已锚定的教师应为 `none`；
   模型是单独判断的，不会再把教师一起缩放（图例会标 `[display xN]`）。

想直接看教师文件本身（帧数/路径长度/位姿约定）：

```bash
python scripts/dataset/teacher/inspect_teacher_poses.py \
  --inputs data/processed/gt_20241001_112955_teacher.npz \
  --gt datasets/test/grandtour_20241001_112955/gt/trajectory.npz
```

想知道是哪一段教师偏了，直接看逐段报告：

```bash
python - <<'PY'
import json
r = json.load(open("data/processed/stitch_report.json"))
print("pose_mode", r.get("pose_mode"), "smooth_window", r.get("smooth_window"))
print("path_length_ratio", r.get("path_length_ratio"), "gt_path", r.get("gt_path_length_m"))
for a in r.get("gt_anchors", []):
    print(
        f"GT[{a.get('window_start')}..{a.get('window_end')}] "
        f"teacher {a.get('teacher_length_m')} m vs GT {a.get('gt_length_m')} m  "
        f"scale {a.get('scale')}  rmse {a.get('trans_rmse_m')} m  "
        f"accepted={a.get('accepted')}"
    )
PY
```

某段 `teacher_length_m` 明显大于 `gt_length_m`、或 `accepted=False`，就重跑那段教师/重新 stitch，
而不是继续调画图。

> 如果 `teacher_length_m` 很小（例如 2.4 m vs GT 41 m）而 `scale` 很大（18~37 倍），说明教师是任意尺度，
> 锚定放大时连局部噪声一起放大。可以试一次位置平滑后再 stitch：
>
> ```bash
> # 旧 8 帧数据；新切段用 --overlap 60
> python scripts/dataset/teacher/stitch_trajectories.py \
>   --inputs data/processed/gt_20241001_112955_p{1..5}.npz \
>   --overlap 8 \
>   --gt-reference datasets/test/grandtour_20241001_112955/gt/trajectory.npz \
>   --anchor-to-gt --smooth-window 9 \
>   --out data/processed --prefix gt_20241001_112955_teacher
> ```
>
> 重画后对比 `curves.teacher.ate_position_m` 和 `scale_error_pct`；变差就把 `--smooth-window 0` 去掉。
> 平滑只作用于位置，不改旋转，默认关闭。
>
> 如果 `[gt-anchor]` 的段间接缝 `trans_rmse` 仍有 ~5 m，说明 8 帧重叠太少、接缝估计不稳；
> 可以在切段时增大 `--overlap`（例如 30 或 60，需重跑教师），再重新 stitch/画图。

**如果视频只覆盖 GT 的一段**：重新跑 `stitch_trajectories.py` 时，新版本会把
`gt_window_start` / `gt_window_end` 写进 teacher npz（同时写 `stitch_report.json`）。
`plot_route_map.py` 会把**教师/部分覆盖模型的比较参考**限定到这个 GT 窗口，但图上仍画
完整 GT 且保持 GT 第 0 帧相机系（与 `gt_odometry.png` 同坐标/同方向），日志会出现：

```text
[window] ...: GT[start..end] (N/6961 samples, XX.X m) used as comparison reference; full GT stays in the figure
```

`route_map_metrics.json → gt_window` 记录窗口以及 `pred_uses_window`（模型帧数覆盖完整 GT 时
仍对完整 GT 算指标，避免拿全过程模型去比半段 GT）；锚定回退（`gt_anchor_fallback`）时不会
写入/使用该窗口。旧 teacher 文件没有该字段时，会尝试读同目录的 `stitch_report.json`；两者都没有，
或想忽略内嵌窗口（`--no-gt-window`）时，可以手工指定：

```bash
# 换成 stitch_report.json 里 gt_anchors 的 window_start / window_end
python datasets/test/plot_route_map.py grandtour_20241001_112955 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --gt-window 1944 6371
```

这样就不会拿“完整 GT”去对“只覆盖一段的教师”，线路和指标都会对齐到同一段。

教师被切成 `p1..p5` 时，**每段都从自己的第一帧重新建世界系**：

- 重叠太小（例如旧版 8 帧）往往几乎没有位移（`rigid(no-baseline)`），尺度估不出来；
- 更致命的是**段内漂移**：一段 700 帧跑到末尾已经偏了 5~10°，这个偏差会被当成“接缝旋转”
  整段转给下一段，5 段叠起来航向明显歪掉——图上就表现为教师线中途分叉/回钩。

所以要用 **GT 把每段锛回同一个世界系**（纯 CPU，秒级，不需重跑教师）：

```bash
# 旧版 p1..p5 是 8 帧重叠；新切段的数据请把 --overlap 改成 60
python scripts/dataset/teacher/stitch_trajectories.py \
  --inputs data/processed/gt_20241001_112955_p{1..5}.npz \
  --overlap 8 \
  --gt-reference datasets/test/grandtour_20241001_112955/gt/trajectory.npz \
  --anchor-to-gt \
  --out data/processed --prefix gt_20241001_112955_teacher
# 产物：data/processed/gt_20241001_112955_teacher.npz
```

- `--anchor-to-gt`：每段都**完整对齐** GT 对应时段（尺度+旋转+平移），
  段间剩下的最后一点差（教师自身误差，通常 0.5~5 m）用 **斜坡平滑**掉：
  接缝处全部修正、到本段末尾衰减为 0。于是：端点落在 GT 上、线条连续，
  既不出现台阶，也不会像“纯重叠链接”那样把模型漂移累积到末尾（差出几十米）；
- **位姿读法自动判定**（`--pose-mode auto`）：先按 `c2w` / `w2c` / `incremental` 三种读法
  各跑一遍，用“能成功锚定的段数 + 相对残差”选最好的一种，并打印 `[pose]` 三行对比。
  教师若把每帧写成**相对上一帧**的位姿，按 c2w 读会得到“348 s 只走了 7 m”的怪东西，
  锚定必然全灭 —— 自动识别后积分成整条轨迹即可；
- **帧→GT 样本的映射是搜索出来的，不是假设的**：先按各段形状找全局
  `(start, step)`（`[gt-map]` 一行），再据此切 GT 时段。帧率不同、丢帧、重采样都不再影响；
- 鲁棒性很关键：教师每段开头几帧是冷启动“飞帧”（能跑到几百米外），
  普通最小二乘会被它带跑（实测尺度 0.8→0.2、残差 0.6→18 m，整条线飞掉）。
  现在旋转用去尾平均或 Kabsch 取优、尺度用两两距离比中位数、平移用中位残差，再截尾重拟合；
- 只要有**一段**锚定不可信（尺度离谱 / 位置残差 > max(8 m, 15%×GT 窗口长度)），就**整条**回退
  重叠拼接（绝不混用两套世界系），并提示改用 `--align sim3` 画图；
- **朝向不参与判定**：路线图画的是相机中心，教师旋转块用别的约定（残差 100°+）不影响路线；
  `rot` 只作为提示打印（`rot 大：朝向约定不同，不影响路线图`）；
- `[gt-map]` 的 `step` 就是「每帧对应多少 GT 样本」。若它明显小于理论值
  （GT 20 Hz / 视频 ~13 fps → 约 1.3），说明**视频只覆盖了 GT 的一段**，
  此时教师轨迹长度本来就只等于那一段（不是尺度错）；
- 默认 `--max-step-m 5`：剔除物理不可能的帧间跳变（冷启动飞点），
  否则图上会出现一根横跨全图的长斜线；
- 只用 `--scale-segments-to-gt` 只修尺度、不修航向，**不解决分叉**；
- 没有 GT 的数据集（自拍视频）只能用默认重叠拼接。

然后把 `teacher.trajectory` 指向这个文件（数据卡已填好）。锚定后已在 GT 世界系，
画图用默认 `--align auto`（会自动选 `none`，不要手加 `origin`，否则会把已对齐的线再搬一次）：

```bash
python datasets/test/plot_route_map.py grandtour_20241001_112955
```

**还是不对？** 第一眼看这几行：

```text
[gt-map] start … step … score …              ← 搜索到的帧→GT 映射（step≈GT 样本数/帧）
[gt-map] 全程假设 start 0.0 step … score …   ← 若 score 明显更差，说明视频只覆盖了 GT 的一段
[gt-anchor] pN: GT[a..b] | teacher X m vs GT Y m | scale … rmse … rot … [orient|kabsch]
```

- `joints[i]` 在锚定模式下打出的 `trans_rmse` 是 **被斜坡平滑掉的接缝差**（教师自身误差），不是残留误差；
- 只要 `A[gt-anchor]` 全部 accepted，就不存在“台阶”或“漂移累积”两类问题。

- `teacher X m` 远小于 `GT Y m`（例如 2 m vs 24 m）→ **该段教师本身退化了**，不是拼接问题；
- `rot` 很大（>45°）且各段都一样 → 教师 shard 的位姿约定/帧时间对不上（w2c 需换 convert 参数重转）；
- `scale` 每段差很多（0.5~30）→ 教师输出是任意尺度（`scale_valid=False`），锚定会把它拉回米制；
- 任何一段不可信 → 整条回退重叠拼接，此时画图必须用 `--align sim3`。

> 不加 `--anchor-to-gt` 的普通拼接，看 `joints[i].rot_applied_deg`：这是接缝**实际施加**的旋转，
> 等于上一段末端的漂移。它一超 2°，后面所有段就整体转歪（门禁会直接报
> `接缝施加旋转 … 改用 --anchor-to-gt`）。

### 5.4 想让 TartanGround 也有教师线（**只作对比**）

TartanGround 自带真值，训练**必须**继续用 `convert_tartan_gt.py` 的 shard。想额外看
"教师在这批图像上跑成什么样"，可以单独造一份，产物放在 `data/teacher/`（**不要放 `data/processed/`**，
否则 `build_manifest.py --pattern "**/*.npz"` 会把它当成训练标签）：

```bash
# ① 抽帧（用已解压的 image_lcam_front 目录）
python scripts/dataset/frames/extract_dataset_frames.py --dataset tartanground \
  --src datasets/train/tartanground/AbandonedCable/Data_diff/P1000/image_lcam_front \
  --seq tg_abandonedcable_p1000 --overwrite

# ② 教师 + 转 shard（输出单独一个目录；不加 --split 就整段一次跑）
python scripts/dataset/convert/prepare_all.py --only tg_abandonedcable_p1000 \
  --conda-env lingbot-map2 --nominal-height 0 \
  --shard-dir data/teacher --no-manifest
# 显存/时间长时切段：--split-over 600 --split-part-size 500（教师端 8 帧重叠）

# ③ 用 TG 真值把教师拉回米制（教师是任意尺度）
python scripts/dataset/teacher/stitch_trajectories.py \
  --inputs data/teacher/tg_abandonedcable_p1001*.npz --overlap 60 \
  --gt-reference data/processed/tg_abandonedcable_p1001.npz \
  --anchor-to-gt --out data/teacher --prefix tg_abandonedcable_p1001_teacher

# ④ 出图：黑线=真 GT，橙虚线=教师（同一张图 + 严格指标）
#    这是手动对比，不放 train/ 或 test/，统一下到 compare/
python scripts/test/plot/plot_route_map.py \
  --gt data/processed/tg_abandonedcable_p1001.npz \
  --teacher data/teacher/tg_abandonedcable_p1001_teacher.npz \
  --out datasets/plots/compare/tg_abandonedcable_p1001_route.png \
  --metrics-json datasets/plots/compare/tg_abandonedcable_p1001_route.json
```

- 耗时：609 帧约 10~20 min（5070 Ti 档位），984 / 1182 / 1298 帧按比例增加，建议 `tmux`；
- 教师输出是 **CC BY-NC 4.0**，这条线只能用于内部对比/诊断，不能进训练标签、不能商用交付。

#### 把旧 8 帧重叠升级到 60（需重跑教师）

旧 `p1..p5` 只有 8 帧重叠，**不能直接改 stitch 参数**；必须重新切段并重跑教师。
先备份旧产物：

```bash
mkdir -p data/processed/_backup_o8
mv data/processed/gt_20241001_112955_p*.npz data/processed/_backup_o8/
mv data/processed/gt_20241001_112955_teacher.npz data/processed/_backup_o8/
mv data/processed/stitch_report.json data/processed/_backup_o8/ 2>/dev/null || true
```

重新抽整段帧，再按 **60 帧重叠**切段（3387 帧 / 每段 700 帧 → 会变成 p1..p6）：

```bash
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
  --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
  --seq gt_20241001_112955 --overwrite

python scripts/dataset/frames/split_frames.py --seq gt_20241001_112955 \
  --per-part 700 --overlap 60 --overwrite
```

重跑教师 + 转 shard：

```bash
python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955_p{1..6} \
  --conda-env lingbot-map2 --nominal-height 0 --no-manifest
```

重新 stitch（注意 `--overlap 60` 必须和切段一致）：

```bash
python scripts/dataset/teacher/stitch_trajectories.py \
  --inputs data/processed/gt_20241001_112955_p{1..6}.npz \
  --overlap 60 \
  --gt-reference datasets/test/grandtour_20241001_112955/gt/trajectory.npz \
  --anchor-to-gt --smooth-window 9 \
  --out data/processed --prefix gt_20241001_112955_teacher
```

最后重画：

```bash
python datasets/test/plot_route_map.py grandtour_20241001_112955 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

重点对比新旧 `stitch_report.json` 的 `p1->p2 / p3->p4 / p4->p5` 接缝
`trans_rmse`，以及 `route_map_metrics.json` 的 `teacher.ate_position_m`。
如果 60 帧重叠后接缝误差仍 ~5 m，那是教师局部精度问题，不是 overlap 不够。

## 6. 全部图一次重画

```bash
python datasets/plot_all.py --ckpt outputs/gct_small_vo_v1/stage1/best.pt --with-route
python datasets/plot_all.py --skip-model        # 没权重：只画数据集 GT
```

- 这条命令只重画 `datasets/plots/train/` 和 `datasets/plots/test/`；
- **不会**动 `datasets/plots/compare/`（临时对比图由下面的命令手动生成 / 手动管理）；
- 某个测试源没准备好（例如 TUM 还没下载/转 shard）时该任务会失败并打印原因，但**不会中断**其余任务；
  先按该源的 README 准备数据，或暂时只跑你有的源。

> 需要任意组合时：`python scripts/test/plot/plot_trajectory.py --curve "名字=文件.npz" --curve ... --out datasets/plots/compare/<名字>.png`。
> 不给 `--out` 时默认写到 `datasets/plots/compare/trajectory.png`。

## 7. 测试源的目录规范

```text
datasets/test/<name>/
├── README.md               来源/许可/引用/实测数字（人看的）
├── dataset.yaml            路径与默认参数（脚本读的）
├── plot_gt_odometry.py     数据集自带里程计 -> gt/ + plots/test/<name>/gt_odometry.png
├── plot_model_odometry.py  模型推理 -> outputs/odom/<seq>/ + plots/test/<name>/model_odometry.png
├── gt/                     导出的标准 GT 中间轨迹（自动生成，gitignore）
├── model/                  兜底的模型轨迹目录（仅当 model.out_dir 未配置时使用；
│                           当前 3 个数据卡都显式配置到 outputs/odom/<seq>/）
└── frames/                 从 images_archive 抽出的图像（自动生成，gitignore）
```

> 图片**不在**测试源目录里：所有 PNG / metrics.json 都在 `datasets/plots/test/<name>/`。
> `gt/` 和 `model/` 只存轨迹中间产物，方便复用、比较、重画。

## 8. dataset.yaml 字段

| 字段 | 说明 |
|---|---|
| `dataset` | `tartanground` / `grandtour` / `tum` |
| `data.raw_dir` | 原始数据目录（相对仓库根；可指向 `datasets/train/...` 或 `datasets/download/...`；**可写列表，取第一个存在的**） |
| `data.shard` | 已转换的训练 shard（模型推理优先用它，含 GT 与内参） |
| `data.images` / `data.images_archive` | 无 shard 时的图像目录 / 压缩包（tar/zip 自动解到 `frames/`） |
| `gt.kind` | `tartanground` / `tum` / `grandtour` / `shard` / `precomputed` |
| `gt.camera` / `gt.fps` / `gt.stride` | GT 解析参数 |
| `gt.out_dir` | 导出的标准 GT 中间轨迹目录（默认 `datasets/test/<name>/gt`） |
| `model.out_dir` | `run_odometry.py --out-dir`；已有 `trajectory.npz` 时直接复用 |
| `model.ckpt` / `model.mode` / `model.window` | 权重 / 推理模式 / 滑窗（命令行可覆盖） |
| `teacher.trajectory` | 教师伪 GT 路径（**TartanGround GT shard 不是教师**，别填错） |
| `plots.dir` | PNG/JSON 输出目录（默认 `datasets/plots/test/<name>`） |

路径解析规则（`scripts/test/plot/dataset_test_tools.py`）：

- YAML 里的相对路径一律**相对仓库根**；
- `data.raw_dir` / `data.shard` / `data.images` / `data.images_archive` 都可以写**列表**，
  取第一个存在的（用于“训练区优先、下载区回退”）；
- `--raw-dir` / `--shard` / `--images` / `--images-archive` 只覆盖对应的输入，**不改磁盘上的数据卡**。

临时换数据不用改 YAML：

```bash
plot_gt_odometry.py    --raw-dir <序列目录> [--camera lcam_front] [--stream cpt7_ie_tc_odometry]
plot_model_odometry.py --shard <npz> | --images <帧目录> | --images-archive <zip|tar>
```

## 9. 新增一个测试源

```bash
cp -r datasets/test/_template datasets/test/<new_name>
# 1) 改 dataset.yaml 的 name / data.* / gt.*
# 2) 改写 README.md 的来源、许可、引用、已知限制
python datasets/test/<new_name>/plot_gt_odometry.py --no-plot
python datasets/test/<new_name>/plot_model_odometry.py --ckpt ... --no-plot
```

## 10. 产物与命名

```text
datasets/plots/
├── train/<dataset>/<seq>.png             # 训练区：数据体检（每段一条数据集 GT）
├── test/<name>/
│   ├── gt_odometry.png                   #   测试源：数据集 GT
│   ├── model_odometry.png                #   测试源：模型推理
│   ├── route_map.png                     #   测试源：GT + 教师 + 模型
│   ├── route_map_metrics.json            #   测试源：严格 SE(3) 指标
│   └── teacher_odometry.png              #   测试源：教师伪 GT 单图（有教师时）
└── compare/<自定义名>.png                # 手动多曲线对比（不参与验收）
```

- `train/`、`test/` 由 `python datasets/plot_all.py --with-route` 一键重画；
- `com坐标：GT 与锚定教师用 GT 第 0 帧（`inv(T0_gt) @ T`），模型 / 未锚定教师用各自第 0 帧
  （`inv(T0) @ T`）**，与单图完全一致；指标再在各自第 0 帧上算 ATE / scale error / RPE（不做尺度作弊）；
  图片显示只对长度比 `<0.3` / `>3` 的任意尺度线做 `--align auto` Sim(3)（两者分开记录）`），所以路线图与单图形状/朝向一致；
  指标再在各自第 0 帧上算 ATE / scale error / RPE（不做尺度作弊）；
  图片显示可能按 `--align auto` 再做 Sim(3) 拟合，两者分开记录。

## 11. 常见问题（验收/出图）

| 现象 | 原因 / 处理 |
|---|---|
| 出图退出码 `3` | 缺 matplotlib：`pip install -e ".[plot]"`；只算指标可用 `--no-plot` |
| GrandTour GT 报缺 zarr | `pip install -e ".[gt]"`（`zarr>=2.18,<3` + numcodecs） |
| `找不到模型权重 ckpt` | 三选一：`--ckpt` / `dataset.yaml model.ckpt` / `export LINGBOT_CKPT=...` |
| 路线图只有一条线 | 缺教师或模型只是 `[warn]`；查 `teacher.trajectory` 与 `outputs/odom/...`，加 `--strict` 可强制报错 |
| 图里模型缩成一个点 | 权重步数太少（`ckpt_step < 10000`）或跨域；先看 `trajectory_summary.json → verdict` |
| `route_map` 里模型 581.6 m，`model_odometry` 只有 3.5 m | 旧版图例写的是 Sim(3) **显示缩放后**的长度；新版会显示原始 3.5 m + `[display xN]`。模型本身仍不达标，需换权重/域内数据，与画图无关 |
| 教师 3387 帧、GT 6961 帧，正常吗 | **正常**：教师按视频帧输出，GT 是 20 Hz 每 10 个样本导出；指标已按归一化时间重采样，不再按帧索引硬比 |
| 日志里 teacher `duration=3386.0` | teacher npz 的 `timestamps` 是**帧号**（0..3386），不是秒；新日志会标注 `frame index`，路线图按归一化时间比较，不影响形状 |
| 路线图教师 226.3 m，单图 173.9 m | 旧版把 Sim(3) **显示缩放后**的长度写进图例；新版图例始终显示原始长度，另标 `[display xN]`，并逐条线判断是否缩放 |
| 教师线和 GT 还是不贴合 | 先看 `[input] teacher path=...` 与 `[align] auto teacher ...`。`auto` 现在只对长度比 `<0.3` 或 `>3` 的任意尺度线做显示 Sim(3)，长度接近 GT 时不再靠缩放把线硬贴上去（会掩盖真实误差）。指标看 `curves.teacher.ate_position_m`；若仍不贴合，查 `stitch_report.json` 的 `gt_anchors` 或重跑教师 |
| 为什么 `auto` 不再自动做 Sim(3) 二次拟合 | 旧版在长度差 >5% 时试 Sim(3)，只要位置误差变小就采用——模型/教师“半个尺度 + 噪声”会被放大成看似重合，和 `model_odometry.png` 坐标/尺度不一致。现在长度接近 GT 就保持原尺度；想只看形状叠加请显式 `--align sim3`（图例标 `[display xN]`，指标仍是原尺度） |
| `--smooth-window 9` 后长度 173.9→149.4 m、`scale_err` 0.09%，但 `pos_ATE` 仍 6.09 m | 平滑只解决了全局长度/高频噪声；剩下的是教师**局部形状**误差（接缝 `trans_rmse` 约 5 m）。再平滑/缩放会失真，应该重跑教师或接受该精度 |
| 教师线只覆盖 GT 一段 / 短一截 | 新 `stitch_trajectories.py` 会写入 `gt_window_start/end`，`plot_route_map.py` 用它做**比较参考**（日志 `[window]`），图上仍画完整 GT（同 GT 帧 0 坐标，与 `gt_odometry.png` 一致）；旧文件读同目录 `stitch_report.json`，都没有就加 `--gt-window START END`；不想用内嵌窗口加 `--no-gt-window`。若日志提示 teacher 帧数/窗口样本比异常（>1.5x 或 <0.67x），先确认教师抽帧来自同一序列同一帧率 |
| 教师线分叉/回钩 | 教师分段拼接问题；按 §5.3 用 `--anchor-to-gt` 重拼 |
| 教师线方向整体不对 | 教师世界系不同；先 `--align sim3` 看形状，确认后在 `dataset.yaml` 用锚定后的轨迹 |
| `--all` 时报统一输出路径错误 | `--all` 时每个源写到自己的 `plots.dir`，不要传统一的 `--out/--metrics-json` |
| 不知道当前读的是哪个输入 | 看 §0.3 优先级；先用 `--no-plot` 跑一遍，日志会打印复用的轨迹/导出的 GT；要换路径用 `--raw-dir/--shard/--images/--images-archive` |
| `datasets/plots/compare` 是什么 | 手动多曲线对比区，默认输出目录；`plot_all.py` 不写它，**不是验收结果** |
| 为什么 `plots/train` 和 `plots/test` 都有 GT 图 | `train/` 是训练区数据体检（每段一张），`test/` 是固定测试源的验收基线；同名数据出现两次是正常的 |
| 测试源目录里为什么没有 PNG | PNG/JSON 统一在 `datasets/plots/test/<源>/`；`gt/`、`model/`、`frames/` 只是中间产物 |
