# datasets/train · ② 训练数据区与训练链路

> 子目录 = 解压后的数据集本体。每个数据集子目录都带 `README.md`（来源/许可/结构）
> 和 `plot_odometry.py`（把数据集自带里程计画成 PNG）。
>
> 主流程见 [datasets/README.md](../README.md) §1.3 / §3；本文是 **stage → 造 shard → 清单 → 训练** 的详细手册。

## 1. 目录约定

```text
datasets/train/
├── stage.py                    download -> train 的解压/复制/校验入口
├── tartanground/
│   ├── README.md
│   ├── plot_odometry.py
│   └── <Scene>/<Data_*>/<P####>/
│       ├── image_lcam_front/   从 image_lcam_front.zip 解压
│       ├── depth_lcam_front/   从 depth_lcam_front.zip 解压
│       └── metadata.zip        原样复制（位姿/内参在 zip 里，不额外占盘）
├── grandtour/
│   ├── README.md
│   ├── plot_odometry.py
│   └── <mission>/
│       ├── images/hdr_front/   从 hdr_front.tar 解压
│       ├── data/cpt7_ie_tc_odometry.tar   GT（原样复制）
│       └── metadata/*.yaml
├── tum_rgbd/
│   ├── README.md
│   ├── plot_odometry.py
│   └── <rgbd_dataset_*>/
│       ├── rgb/ depth/ rgb.txt depth.txt
│       └── groundtruth.txt    动捕 GT（100 Hz，cam->world）
└── _gt/<seq>/trajectory.*      plot_odometry.py 导出的标准 GT（可再生成）
```

## 2. stage：从下载区解压

```bash
python datasets/train/stage.py --dataset tartanground --dry-run
python datasets/train/stage.py --dataset tartanground
python datasets/train/stage.py --dataset grandtour --only 2024-10-01-11-29-55
python datasets/train/stage.py --dataset grandtour --skip-images   # 只复制 GT/metadata
python datasets/train/stage.py --dataset tum_rgbd                 # TUM：解压 tgz / 复制已解压目录

# 从未解压的序列中选择 / 全部解压
python datasets/train/stage.py --dataset all --list-unextracted
python datasets/train/stage.py --dataset all --select          # 交互输入序号/all
python datasets/train/stage.py --dataset all --all-unextracted # 不交互，全部
```

`--from` 一般不用写：默认读 `datasets/download`。

**自动建测试源**：选中并解压的序列会自动生成 `datasets/test/<测试源名>/`（已有同 `raw_dir` 会跳过）；关闭用 `--no-test-sources`，改目录用 `--test-root`。已解压但缺测试源时，重跑一次 `--only <seq>` 即可补建。
命名：TartanGround 为 `tg_<scene>_<route>_<seq>`（route 省略 `Data_` 前缀，如 `AbandonedSchool/Data_omni/P0002` → `tg_abandonedschool_omni_p0002`）；GrandTour 为 `grandtour_<mission>`；TUM 为 `tum_<seq>`。旧版自动生成的 `tartanground_p####[_2]` 会在重跑时自动迁移。

规则：

1. **下载区原文件永不移动/删除**；
2. 目标非空默认跳过（幂等），`--overwrite` 才重解；
3. 所有压缩包成员都做路径穿越校验（拒绝绝对路径与 `..`）；
4. `metadata.zip` / GrandTour 的 `.tar` GT 是**复制**而不是解压——下游脚本本来就支持直接读。

**验收**：`datasets/train/` 下出现 4 段 TartanGround + `2024-10-01-11-29-55`（+ `tum_rgbd/`，如果下了）。

### 2.1 体检（30 秒）

```bash
python scripts/dataset/download/check_raw_datasets.py
```

- 退出码 `0` = 图像/深度/位姿数量一致，可用；
- 退出码 `2` = 有残缺序列（例如 GrandTour `2024-10-01-11-47-44` 只有 metadata，**已知不可用**）；
- 下载相关的排错（增量、磁盘、`.incomplete`）见 [download/README.md](../download/README.md) §8。

## 3. 画数据集自带里程计（每段一张图）

```bash
python datasets/train/tartanground/plot_odometry.py            # 全部序列
python datasets/train/tartanground/plot_odometry.py --only AbandonedSchool/Data_diff/P1000
python datasets/train/tartanground/plot_odometry.py --only p1000 --no-plot
python datasets/train/tartanground/plot_odometry.py --only AbandonedSchool --dry-run
python datasets/train/grandtour/plot_odometry.py          # 需要 zarr + numcodecs
python datasets/train/grandtour/plot_odometry.py --stride 20
python datasets/train/tum_rgbd/plot_odometry.py           # 动捕 GT，纯 numpy
```

### 3.1 只处理其中一段：`--only` 怎么写

可以给多个值，**大小写不敏感**，`/` 或 `\` 都行（也接受绝对路径）：

| 写法 | 例子 | 命中 |
|---|---|---|
| **精确相对路径** | `--only AbandonedSchool/Data_diff/P1000` | 只有这一段 |
| 绝对路径 | `--only D:/.../datasets/train/tartanground/AbandonedSchool/Data_diff/P1000` | 同上（按路径后缀匹配） |
| **输出 slug** | `--only abandonedschool_data_diff_p1000` | 同上 |
| 场景 / `Data_*` 前缀 | `--only AbandonedSchool` 或 `--only AbandonedSchool/Data_diff` | 该场景全部 / 该 `Data_*` 全部 |
| 子串（旧行为） | `--only p1000` 或 `--only Data_diff` | 所有含该子串的段，可能多段 |

- 日志会先打印 `[filter] --only ... -> N 段` + 命中的相对路径，不再靠猜；
- 0 命中直接 exit 2 并提示写法；先不加 `--only` 跑一次可看到全部序列；
- 输出名用 slug：
  `datasets/plots/train/tartanground/abandonedschool_data_diff_p1000.png`，
  轨迹在 `datasets/train/tartanground/_gt/abandonedschool_data_diff_p1000/trajectory.{npz,csv,tum}`。

### 3.2 `--no-plot` / `--dry-run` / `--refresh` 各管什么

| 参数 | 作用 | 产物 |
|---|---|---|
| （不加） | 导出 GT + 画 PNG | `_gt/<slug>/trajectory.*` + `plots/train/<dataset>/<slug>.png` |
| `--no-plot` | **只导出轨迹，不画图**（不需要 matplotlib，快） | 只有 `_gt/<slug>/trajectory.{npz,csv,tum}` |
| `--dry-run` | 只打印"哪段 → 哪个 npz → 哪张 png"，**不写盘** | 无 |
| `--refresh` | 即使 npz 已存在也重新导出 | 覆盖 `_gt/<slug>/trajectory.*` |

> 常见组合：先 `--only <段> --no-plot` 把 GT 导出给测试源/对比用；要图时同一条命令去掉
> `--no-plot` 即可（npz 已存在会 `[gt] reuse`，不会重复解析原始位姿）。

产物：

```text
datasets/train/<dataset>/_gt/<seq>/trajectory.npz/.csv/.tum/_summary.json   # 中间轨迹（可复用）
datasets/plots/train/<dataset>/<seq>.png                                    # 数据体检图（--no-plot 时不生成）
```

- `_gt/` 是**导出的标准轨迹**（`export_gt_trajectory.py` 的产物），后续画图/复用都读它；
- `plots/train/` 只画**数据集自带 GT**，用来确认解压和 GT 解析正确，**不是模型预测**，不参与 PASS/FAIL；
- 模型推理、教师伪 GT、三线路线图属于测试源（`datasets/test/<源>/`），产物在 `datasets/plots/test/<源>/`；
  两者不要混看，详见 [test/README.md](../test/README.md) §0。

## 4. 造训练 shard

> 增量数据全自动（转换 → 清单 → 训练）：`bash scripts/train/run/convert_and_train.sh --select-file <清单>`；
> 参数与行为见 [../README.md](../README.md) §3.5。

### 4.0 先选范围：单段 / 几段 / 全量

转换脚本都是**一次处理一段**（一个 `P####` / 一个 mission），所以**不必先解压或转换整个数据集**：

| 想要 | 做法 | 代价 |
|---|---|---|
| **只要一段**（最常见） | 直接把 `--seq-dir` 指向这一段（`datasets/download/.../P1000` 或 `datasets/train/.../P1000`），跑一次转换 | 只占这一段 |
| 指定几段 | 每段一条命令，或写成 `for` 循环（§4.1） | 选中的几段 |
| 全量 | `for seq in datasets/train/tartanground/*/*/*`（§4.1） | 全部（原始×3 左右） |

单段示例（**不解压**，直接读 download 里的 zip）：

```bash
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/download/tartanground/AbandonedSchool/Data_diff/P1000 \
  --seq tg_abandonedschool_p1000 --overwrite
```

- `--seq-dir` 要指向**这一段的目录**（里面有 `image_<cam>.zip` / `metadata.zip`，或已解压的 `image_<cam>/`），
  不是 scene 目录、也不是数据集根目录；写错了会直接报 `找不到 image_*`；
- **单段一定要写 `--seq`**：默认取目录名（`p1000`），不同 scene 的 `P1000` 会互相覆盖；约定 `tg_<scene>_<p####>`；
- **要解压也只解这一段**（后面反复用、或要做教师）：

```bash
python datasets/train/stage.py --dataset tartanground --only AbandonedSchool/Data_diff/P1000
# 先加 --dry-run 看清路径；--only 是子串匹配，写 --only P1000 会命中所有 scene 的 P1000
```

- 一段里还要抽样/切片：`--start 200 --max-frames 400`；一段太长想拆成多个文件：`--frames-per-shard 400`
  （产出 `<seq>_p1..pN.npz`，帧不丢，只是分文件；GrandTour 教师链路对应的是 `--split-part-size`）；
- **切片不改变监督含义**：每片的 `pose_c2w_metric` 仍是原始世界系（绝对米制、不重新锚定），
  段内相邻帧连续；训练窗只在**单个 shard 内**采样（`foldback_sample_indices`），所以本来
  就不会跨文件，代价只是跨片边界 ≤`seq_len` 帧的窗口取不到（600 帧/片、seq_len 32 → 影响
  ≲5% 的帧，且这些帧在片端会因 foldback 折返被重复覆盖，不会被“丢掉”监督）；
- **val 按轨迹成组**：`build_manifest` 会把 `<seq>_pN` 视为同一条轨迹，整体进 train 或整体进
  val（日志 `[manifest] val 按轨迹成组`），避免“同场景相邻时间窗”制造乐观指标；
  只有 1 条轨迹时无法隔离，会打印 `[warn] 无法做轨迹级隔离`；
- **别手动改 shard 文件名**去凑 val：分片名是 `<seq>_pN`（N 为 1–3 位），`P####` 序列号不会被当成分片；
  用 `--frames-per-shard` 或 `manage_shards.py` 就够了；
- **只有 1 段也能训**：`build_manifest.py` 会把 val 集留空并打印
  `[warn] 只有 1 个 shard：val 集为空`（验证用训练清单，指标偏乐观）；
  想要正常 val：加 `--frames-per-shard 300` 让这一段拆成多个 shard，`build_manifest.py` 会自动切出 val；
- 只想让**已有的某几段**进清单：`build_manifest.py --pattern`（§5.1）；
- 一条龙脚本（`convert_and_train.sh`）的清单**一行 = 一个单段**；注意它建清单扫的是整个
  `data/processed`，目录里已有别的 shard 会一起练进去——要严格只练这一段，就只用 `build_manifest.py --pattern`；
- 还没下载、想只下这一段：下载器不能按 `P####` 点名（只能每 scene 取前 N 段），见
  [download/README.md](../download/README.md) §3.1.1。

### 4.0.1 查看哪些序列缺 shard + 多选补转（推荐先用这个）

`scripts/dataset/convert/manage_shards.py` 是 shard 版的 `stage.py --list-unextracted`：

```bash
python scripts/dataset/convert/manage_shards.py                  # 只列表：ok / stale / broken / missing / manual
python scripts/dataset/convert/manage_shards.py --select         # 交互多选：输入 1,3,5 或 all（回车=不转）
python scripts/dataset/convert/manage_shards.py --all            # 非交互：转换所有缺 shard 的序列
python scripts/dataset/convert/manage_shards.py --rebuild-manifest   # 只重建清单（处理 stale）
python scripts/dataset/convert/manage_shards.py --all --dry-run  # 先看会执行哪些转换命令
```

状态含义：

| 状态 | 含义 | 处理 |
|---|---|---|
| `ok` | shard 存在且已在 `train/val_manifest.json` 里 | 无需操作 |
| `stale` | shard 存在但清单没收录（清单是快照） | `--rebuild-manifest` |
| `broken` | npz 存在但缺训练字段（半截/纯轨迹） | 选中重转（自动 `--overwrite`） |
| `missing` | 还没有 shard | 选中转换 |
| `manual` | GrandTour mission，必须走教师链路 | 见 §4.3 `prepare_all.py` |
| `holdout` | 测试源（`datasets/test/*/dataset.yaml` 引用）：按设计不进训练清单 | **无需处理**（重建时自动挪出/挪回） |

- `--select/--all` 转换完成后会**自动重建清单**（`--no-manifest` 关闭）；重建前会把
  `datasets/test/*/dataset.yaml` 里引用的测试源 shard 暂时挪出、重建后挪回，避免测试集泄漏进训练
  （**按轨迹**匹配：测试源被切成 `_p1..pN` 时所有分片一起挪出，不会漏下 `_p2` 混进训练）；
- **自动切片（默认开）**：新转换默认加 `--frames-per-shard 600`（约 0.4–0.7GB/片）；
  `--select/--all/--rebuild-manifest` 在重建清单前，会把 `data/processed` 里 **≥ `--max-shard-gb`（默认 1.0G）
  的单文件 shard 用原始序列重切**，原文件移到 `data/processed_unsplit/`（不删除；`--delete-unsplit` 直接删）。
  不重切就加 `--no-split`；自定义 `--split-frames 500 --max-shard-gb 0.8`；
  重切前会检查磁盘余量（需 ≈原文件大小），不足只告警不切；
- 新转换的 shard 用规范名 `tg_<scene>_<data_*_>_<p####>`；已存在的旧名（`tg_<scene>_<p####>`、`p####`）
  也能被识别为 `ok`，不会重复转换；重切旧名 shard 时会统一改成规范名（分片 `_p1..pN`）；
- **分片后状态仍是一条序列**：`_p1..pN` 会合并显示（`tg_x_p1..p3.npz`），状态取所有分片的
  最差（缺字段→`broken`、有分片不在清单→`stale`），不会再误报 `missing` 让你重复转换；
  重切/重转时若分片数变少（改了 `--split-frames`），本次未生成的旧分片会被删除并打印
  `[clean] 删除过期分片`，避免同一帧被两个文件重复监督；
- **原文件与分片不能共存**：`build_manifest` 发现 `<seq>.npz` 和 `<seq>_pN.npz` 同时在
  `data/processed` 会直接报错（`这些帧会被重复监督`），按提示把原单文件移走再重建；
  正常走 `manage_shards.py` 不会出现（原文件会自动移到 `data/processed_unsplit/`）；
- 只扫 `--dataset tartanground|tum_rgbd|grandtour|all`（默认 all）；TUM 会自动用默认名；
- 0 命中（`[info] 没有缺 shard 的序列`）直接退出，不会改任何文件。

### 4.1 TartanGround：真值直出（CPU，最快）

**单段（先跑这个，几十秒到几分钟）**

```bash
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
  --seq tg_abandonedcable_p1000 --overwrite
```

没解压也行，`--seq-dir` 直接指向 `datasets/download/tartanground/<Scene>/<Data_*>/<P####>` 即可（§4.0 示例）。

**指定几段（4 段一次跑完）**

```bash
for j in \
  "AbandonedCable/Data_diff/P1000 tg_abandonedcable_p1000" \
  "AbandonedCable/Data_diff/P1001 tg_abandonedcable_p1001" \
  "AbandonedFactory/Data_omni/P0000 tg_abandonedfactory_p0000" \
  "AbandonedFactory/Data_omni/P0001 tg_abandonedfactory_p0001"; do
  set -- $j
  python scripts/dataset/convert/convert_tartan_gt.py \
    --seq-dir datasets/train/tartanground/$1 --seq $2 --overwrite || break
done
```

**验收**：`data/processed/tg_*.npz` 共 4 个，609 / 984 / 1182 / 1298 帧（共 4073 帧，约 2.3 GB），
日志里 `scale_valid=True`。

**全量（超过 4 段，例如 100 GB / 112 段）**——自动遍历，名字由相对路径生成，避免 `P0000` 重名：

```bash
for seq in datasets/train/tartanground/*/*/*; do
  rel=${seq#datasets/train/tartanground/}
  name="tg_$(echo "$rel" | tr '/' '_' | tr 'A-Z' 'a-z')"
  python scripts/dataset/convert/convert_tartan_gt.py --seq-dir "$seq" --seq "$name" --overwrite || break
done
```

数据集本身的来源/许可/实测数字见 [tartanground/README.md](tartanground/README.md)。

### 4.1.1 TartanGround 教师伪 GT（可选，GPU，仅对比/验证）

TartanGround 自带真值，**正式训练用 §4.1 直出**；这里只用于跑教师线、和 GT/模型做三线对比。

```bash
# ① 整理帧（P1004 示例；也可以 --src 直接指向 image_lcam_front.zip）
python scripts/dataset/frames/extract_dataset_frames.py --dataset tartanground \
  --src datasets/train/tartanground/AbandonedCable/Data_diff/p1004/image_lcam_front \
  --seq tg_p1004_teacher --overwrite

# ② 先 dry-run 看段数，再真跑（切段 + 教师 + shard；默认 60 帧重叠）
python scripts/dataset/convert/prepare_all.py --only tg_p1004_teacher \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest --dry-run

python scripts/dataset/convert/prepare_all.py --only tg_p1004_teacher \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest

# ③ 先导出数据集 GT（锚定/对比要用；测试源不存在时先跑 stage.py 自动建卡）
python datasets/test/tg_abandonedcable_diff_p1004/plot_gt_odometry.py

# ④ 用数据集 GT 锚定教师（统一尺度/世界系），输出纯轨迹 npz
python scripts/dataset/teacher/stitch_trajectories.py \
  --inputs data/processed/tg_p1004_teacher_p*.npz \
  --overlap 60 \
  --gt-reference datasets/test/tg_abandonedcable_diff_p1004/gt/trajectory.npz \
  --anchor-to-gt --smooth-window 0 \
  --out data/processed --prefix tg_p1004_teacher

# ⑤ 三线图（GT + 教师 + 模型）
python datasets/test/plot_route_map.py tg_abandonedcable_diff_p1004 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --teacher data/processed/tg_p1004_teacher.npz
```

- 产物：`data/frames/tg_p1004_teacher_p*/`、`data/processed/tg_p1004_teacher_p*.npz`（教师 shard）、
  `data/processed/tg_p1004_teacher.npz`（纯轨迹）、`datasets/plots/test/tg_abandonedcable_diff_p1004/route_map.png`
  + `route_map_metrics.json` + `teacher_odometry.png`（教师单图，自动产出）；
- 若 `datasets/test/tg_abandonedcable_diff_p1004/` 不存在：先跑
  `python datasets/train/stage.py --dataset tartanground --only AbandonedCable/Data_diff/P1004`
  自动建测试源（已解压时也会补建），再执行第 ③ 步导出 GT；
- 段数 ≈ `ceil(帧数 / 700)`；`--split-over 800` 只是"超过才切"的阈值。P1004 约 4400 帧 → 6~7 段；
  想少跑几个长任务用 `--split-part-size 900`（每段 ≤960 帧 + 60 重叠，仍低于教师 1024 容量），不要再高；
- `p*.npz` 通配按字典序排，段数 ≤9 时顺序正确；≥10 段请显式写 `p{1..N}`；
- 教师推理需要 **7–9GB 空闲显存**：先停训练（前台 `Ctrl+C` 后输入 `y` 确认，会保存 `latest.pt`）；`run_teacher.py` 自检不足会直接退出；
- 教师产出的 shard（`tg_p1004_teacher_p*.npz`）可以进 manifest，但 TartanGround 正式训练
  **不建议**用教师近似真值（§4.1 的精确 GT 更好）。

### 4.2 TUM RGB-D：真值直出（CPU）

TUM 与 TartanGround 一样自带**真实米制 GT + 对齐深度**，不需要教师：

```bash
python scripts/dataset/convert/convert_tum.py \
  --seq-dir datasets/train/tum_rgbd/rgbd_dataset_freiburg2_pioneer_slam \
  --seq tum_pioneer_slam
```

- 产物 `data/processed/tum_pioneer_slam.npz`，会自动进入 `build_manifest.py` 的 train/val；
- `--fps 10`（默认）、`--depth-stride 4`、`--max-frames` 可按需调；
- **单段就是默认用法**（`--seq-dir` 指向一个 `rgbd_dataset_*`）；多段就每段跑一次，`--seq` 不重名即可，
  不需要全量解压（只解一段：`python datasets/train/stage.py --dataset tum_rgbd --only freiburg2_pioneer_slam`）；
- 详细参数见 [tum_rgbd/README.md](tum_rgbd/README.md)。

### 4.3 GrandTour：教师伪 GT（GPU）

GrandTour 的 `hdr_front.tar` 里已经是 JPEG 序列（不是视频）。这一步严格说是**整理帧目录**：
解包/排序/重编号到 `data/frames/<seq>/`，默认 `--stride 1` 全取；不是从视频抽帧。

```bash
# ① 整理帧目录（默认全取 3387 张；--stride/--max-frames 可降采样）
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
  --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
  --seq gt_20241001_112955 --overwrite

# ② 先空跑确认路径，再真跑（约 3~6 小时，建议 tmux）
python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955 \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest --dry-run

python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955 \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest
```

**验收**：`data/processed/gt_20241001_112955_p1..p5.npz` 共 5 个。

- **一次一个 mission**：多个 mission 逐个跑（教师占 GPU，串行）；只要某一个时
  `python datasets/train/stage.py --dataset grandtour --only 2024-10-01-11-29-55`，不要跑 `--dataset all`；
- 教师环境（首次安装）见 [docs/05 · LingBot-Map 2.0 setup](../../docs/05_lingbot_map2_setup.md)；
- 中断续跑（帧已切成 p1..p5，原 `--only 原序列名` 会找不到）：
  `python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955_p{1..5} --conda-env lingbot-map2 --nominal-height 0 --skip-teacher --no-manifest`；
- 想改成「整段一次跑教师」：切段时原帧目录已被移走，必须先重新抽帧：
  `python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front --seq gt_20241001_112955 --overwrite`
  （3387 帧单流耗时长，建议 tmux + `python scripts/ops/check/gpu_guard.py`）；
- 数据集本身的来源/许可/限制见 [grandtour/README.md](grandtour/README.md)。

## 5. 建清单与训练

### 5.1 建清单（每次新增 shard 后都要重跑）

训练**只认清单**，不扫目录：

```bash
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2

# 只把现有的某一段/某几段纳入（例如刚转好的单段）
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed \
  --pattern "tg_abandonedfactory2_p1000*.npz" --val-ratio 0.2
```

产物：`data/processed/train_manifest.json` + `val_manifest.json`
（9 个 shard 时约 7 train / 2 val）。

- `--pattern` 是相对 `--npz-dir` 的 glob，只决定“选哪些 npz”，清单仍写回 `data/processed`；
- 单个 shard 时 val 为空，训练会用 train 清单兼任验证（日志打 `[warn]`，指标偏乐观）；
- 清单是快照：改动 `--pattern` 或新增 shard 后必须重跑。

### 5.2 冒烟（可选，CPU 1 分钟，先证明链路通）

```bash
python scripts/dataset/convert/make_smoke_shard.py
python scripts/train/run/train_distill.py --model-config configs/model_smoke.yaml \
  --train-config configs/train_smoke.yaml --stage stage1
```

### 5.3 正式训练 stage1

```bash
# 前台运行（推荐放在 tmux 里：tmux new -s train → 运行 → Ctrl+B D 脱离）
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log
```

另开一个终端看日志：`tail -f logs/stage1.log`（`--log-file` 已同时写终端和文件）。

脱离终端请用 `tmux`。若确实要后台运行，用
> `python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log >/dev/null 2>&1 &`
> （此时无法交互确认 Ctrl+C，用 `kill <PID>` 发送 SIGTERM 会直接保存退出）。
> 在 tmux 里请用 `Ctrl+B` 然后 `D` **脱离**，不要输入 `exit` 或关闭训练 pane/会话
> （tmux 会话结束会关掉 pty 并触发 SIGHUP/终端断写；脚本已忽略 SIGHUP，且 `_Tee` 已修复
> pty 关闭时 `OSError: Input/output error` 导致静默退出的问题，但 detach 仍是最稳妥用法）。

- 每 25 step 打一行（含 `s/step`、`wait=` 数据等待占比、ETA）；每 100 step 存 `step_*.pt`；每 200 step 验证；
- 启动日志 `[data] N train shard(s), batch=..., sticky=... samples/shard, workers=...`：
  Compressed shard 整片解压约 2–5 s，旧的随机 shuffle 几乎每个样本都换 shard（`_SHARD_CACHE` 只有 1 片），
  GPU 空等、step 5.6 s。现在由 `ShardStickyBatchSampler` 让每个 worker 在同一 shard 连取
  `data.samples_per_shard`（默认 128）个样本再换片，单 worker 缓存命中≈100%；日志 `wait=` 可看到
  数据等待占比（正常应降到个位数），单 shuffle 段也保证有完整 batch（1 个 shard 也能训）；
- **Ctrl+C 会先询问确认**（在前台运行，当前 step 跑完后弹出
  `确认结束训练吗？[yes/y=结束, no/n=继续，默认 no]`）：输入 `y`/`yes` 才会保存 `latest.pt` 后退出
  （`run_state.status=interrupted`，重跑同一条命令自动续训）；输入 `n`/`no` 或直接回车继续训练；
  `kill <PID>` / `pkill`（SIGTERM）**不询问直接优雅保存退出**；后台/非交互终端收到 SIGINT 也按直接退出处理；
  DataLoader workers 已忽略 Ctrl+C（避免一次 Ctrl+C 打出多份提示），重复 Ctrl+C 不再刷屏；
  `kill -9` 强退不保存；已忽略 SIGHUP；启动时若发现上次 pid 已不存在会打印 `[prev] 上次训练没有正常结束`；
- **禁止双开（默认）**：同一 stage 的 `run_state.json` 里 pid 还活着且确实是 `train_distill` 时，
  第二条命令会直接拒绝（exit 2），避免两个进程抢同一张卡互相 OOM。确实要并发加 `--allow-concurrent`；
- **14GiB 硬上限**：`hardware.max_vram_gb: 14` 启动时设置
  `torch.cuda.set_per_process_memory_fraction`，任何情况下都不会超过；内部默认
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 抑制碎片（280x504 曾从 13.1G 冲到 15.7G）；
- **OOM 不再终止训练**：单步 CUDA OOM 会 `empty_cache()` → 把当前 `(分辨率, seq_len)` 的 `chunk` 降 30%
  → 重试同一个 optimizer step；chunk 到下限再把 micro-batch 分组降档；都到下限先**跳过本 step（最多 2 次）**，
  连续 3 次才保存 `latest.pt` 并以 `status=oom` 退出（exit 4）。失败过的尺寸会记天花板；验证阶段 OOM 只跳过本次验证；
- **compiled FlexAttention 用 `dynamic=True` 编译**（并在启动时把 `torch._dynamo.config.cache_size_limit` 提到 ≥64）：
  curriculum 会不断改 `seq_len`、micro-batch 分组会改 batch，若按旧方式逐形状编译，数量超限后 Dynamo 会
  **静默回退到 eager flex_attention**（物化完整 L×L 分数矩阵）→ 后段必然 OOM——这是以前“跑到一半挂”的另一个根因；
- DataLoader worker 被内核杀掉（主机内存不足）时自动重建 iterator 重试（最多 3 次）；checkpoint 保存失败（磁盘满）
  只告警不崩；
- **显存利用率自适应**：`data.adaptive_micro_batch: true`、`memory_target_ratio: 0.85`、
  `memory_grow_every_steps: 50`。当某一步的 `step_peak < 85% × cap` 且连续 50 步无 OOM，
  自动把 chunk 涨回目标、或把 micro-batch 分组升一档（只取 `grad_accum` 的因数，**有效 batch 不变**），
  日志打印 `[vram] step=... chunk a->b micro-group c->d`；
- 显存主旋钮是 `backbone_frame_chunk_size`（backward 重算一个 chunk）；实测 280x504/seq27/chunk40
  stage1 基础值现为 **72**（280x504→72 / 252x448→90 / 196x336→154，≈52k tokens/chunk，
  目标 `step_peak≈12–13G`，仍低于 14GiB 硬上限；stage2 仍为 16）；
  超限由 OOM 自愈降 30% 并记录天花板；
- 每行日志现在有：`ckpt_chunk=` `group=` `gpu_peak=`（本进程峰值）`step_peak=`（本步峰值）
  `res=`（当前 reserved，`nvidia-smi` 看到的就是它）`cap=` `wait=`（DataLoader 等待占比）`oom=`；
  `run_state.json` 同步记录；
- 复核命令：`python scripts/train/run/train_vram_probe.py --target-gb 14 --seq-len 32 --hw 280x504 --batches 8 --chunks 48,56,64,72,80 --modes on`；
- 其他不改数学的 GPU 优化：DINOv2 注意力改 fused `SDPA`（不再物化 [B,H,N,N] 分数矩阵）、
  FlexAttention `BlockMask` 按 `(S,grid,window)` 缓存（官方明确建议缓存，避免每步重建）、
  RoPE 频率缓存、CUDA 上用 fused AdamW；
- `hardware.num_workers` 默认 4：每个 worker 缓存 1 个 shard（~0.8GB），6 个 worker 在 16GB 内存机器上
  可能被内核 oom-kill（日志无 Traceback）。启动时会打印 `[mem ]` 主机可用内存，偏紧会 warn；
- 启动前会自检清单/shard/磁盘/CUDA/内存，失败 exit 2 并打印"启动前检查失败"；
- 中断后直接重跑同一条命令即自动续训（`auto_resume: true`）；崩溃时 `run_state.status=crashed` 并带
  `error` + `traceback_tail`（以前只有一行 Traceback，进程一没就什么都看不到）。

**产物**：

```text
outputs/gct_small_vo_v1/stage1/best.pt      ← 验收/出图用这个
outputs/gct_small_vo_v1/stage1/latest.pt
outputs/gct_small_vo_v1/stage1/run_state.json   ← pid / step / status 心跳
```

### 5.4 stage2（长序列）

```bash
# 先确认 configs/train_distill.yaml -> hardware.use_compiled_flex_attention: true
python scripts/train/run/train_distill.py --stage stage2 \
  --resume outputs/gct_small_vo_v1/stage1/best.pt
```

### 5.5 训练一跑就退？按顺序查

```bash
tail -n 50 logs/stage1.log
pgrep -af train_distill.py || echo "进程已退出"
dmesg -T | tail -n 40 | grep -Ei "xid|oom|killed"
cat outputs/gct_small_vo_v1/stage1/run_state.json 2>/dev/null
```

| 现象 | 处理 |
|---|---|
| `[pre ] 启动前检查失败` | 按提示修清单/shard/磁盘，重建 manifest |
| `[error] 这个 stage 已经有训练在跑` | 双开保护：`pgrep -af train_distill.py`；确认旧进程不再需要就 kill，确实要并发加 `--allow-concurrent` |
| `已训练到 step=N >= 配置 steps` | 把 `curriculum.stage1.steps` 调大，或删 `latest.pt` 重训 |
| `[oom ] chunk a->b ... 重试本 step` | 正常自愈日志，不用处理；连续出现说明 14G 预算偏紧，最低一般稳在 chunk 8–14 |
| `[oom ] ... 跳过本 step（1/2，不更新参数）` | 已到 chunk/group 下限的瞬时 OOM：自动跳过并继续；连续 3 次才退出 |
| `[warn] DataLoader worker 被系统杀掉` | 主机内存不足被内核 oom-kill：已自动重建 iterator；反复出现把 `hardware.num_workers` 降到 2 |
| `[warn] checkpoint 保存失败（磁盘满/权限？）` | 磁盘满：先 `python scripts/ops/deploy/clean.py` 清空间；训练会继续，下次保存重试 |
| `status=oom` 且 exit 4 | chunk/group 都到下限仍 OOM：降 `seq_len_end` 或去掉最大分辨率桶；重跑自动续训 |
| `CUDA out of memory` 直接退出（旧版行为） | 已修：现在先自动降 chunk/分组重试；若还看到，检查是不是旧代码/另一个进程 |
| 无 Traceback 但进程消失 + `dmesg` 有 `Xid 79` | GPU 掉卡（硬件/供电），与代码无关 |
| 无 Traceback 且 `[mem ]` 显示内存很紧 | 主机 RAM 被 DataLoader workers 吃满（内核 oom-kill）：降 `hardware.num_workers` 到 2 |
| 关 SSH 后进程没了 | 用 tmux / setsid 启动（见 §6） |

### 5.6 best.pt 没更新/没有

`best.pt` 只在验证 loss 创新低或最后一步写入；续训没超过历史最优时时间戳不变。
只想马上推理：`cp outputs/gct_small_vo_v1/stage1/latest.pt outputs/gct_small_vo_v1/stage1/best.pt`。

## 6. 服务器一页跑完（复制粘贴版）

```bash
cd ~/Program/lingbot_mono_vo && source .venv/bin/activate
df -h .                            # 先看可用空间：100 GB 数据约需 300 GB 可用

# ① 数据（二选一：A 已有 upload_raw.tgz 直接解压；B 重新下载）
#   只要其中某一段：跳过整个数据集解压，直接看 §4.0（--seq-dir 指向 download 里的那一段）
# A) tar -xzf upload_raw.tgz -C datasets/download
# B) TG 必须加 --max-sequences-per-scene，否则 smoke = 2 个 scene 的全部子序列（51.6 GB）
python datasets/download/download.py --dataset tartanground \
  --scenes AbandonedCable AbandonedFactory --max-sequences-per-scene 2 \
  --max-download-gb 6 --hf-mirror
python datasets/download/download.py --dataset grandtour \
  --scenes 2024-10-01-11-29-55 --minimal --max-download-gb 3 --hf-mirror
python datasets/train/stage.py --dataset all
python scripts/dataset/download/check_raw_datasets.py

# ② shard（TG 用 A，GrandTour 用 B；两者都要就都跑）
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
  --seq tg_abandonedcable_p1000 --overwrite
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
  --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
  --seq gt_20241001_112955 --overwrite
python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955 \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest

# ③ 训练（建议在 tmux 里前台运行；Ctrl+C 后输入 y 确认会保存 latest.pt 再退出）
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log

# ④ 验收出图（训练完；缺数据的测试源会报错跳过）
python datasets/test/plot_route_map.py --all \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

## 7. 清理与备份

```bash
mkdir -p ~/backups
cp -a outputs/gct_small_vo_v1/stage1/best.pt ~/backups/best-$(date +%F-%H%M).pt
python scripts/ops/deploy/clean.py          # 只列占用，不删
```

| 想清什么 | 命令 | 后果 |
|---|---|---|
| 训练产物（ckpt/轨迹/日志） | `python scripts/ops/deploy/clean.py --outputs --logs --yes` | 需重训/重推理 |
| 中间数据（帧/shard/manifest/smoke） | `python scripts/ops/deploy/clean.py --frames --processed --smoke --yes` | 需重跑转换/抽帧/清单 |
| 解压区/图 | `rm -rf datasets/train datasets/plots` | 需重跑 `stage.py` / 重画图；`datasets/download` 原包保留 |

清完数据后重跑 `build_manifest.py`；教师输出手动删 `rm -rf $TEACHER/outputs/<seq>`。

## 8. 常见问题（训练）

| 现象 | 原因 / 处理 |
|---|---|
| `ModuleNotFoundError` | 没进 venv：`source .venv/bin/activate`（Windows `.venv\Scripts\activate`） |
| 训练启动即退出 | 见 §5.5「训练一跑就退」 |
| `best.pt` 不出现/不更新 | 只在验证 loss 创新低或最后一步写入；续训未超历史最优时正常，见 §5.6 |
| 新增 shard 后训练没变化 | 清单是快照，必须重跑 `build_manifest.py`（§5.1） |
| `split_frames` 后只剩 p1/p2 | 切段被中断或磁盘满，别手工拼回，重新 `extract_dataset_frames.py --overwrite` |
| 关 SSH 后训练进程没了 | 用 tmux / setsid 启动；完整 runbook 见 §6 |
| `CUDA out of memory` | 降 `backbone_frame_chunk_size` / `seq_len_end`；stage2 开 compiled flex |
| 无 Traceback 但进程消失 + `dmesg` 有 `Xid 79` | GPU 掉卡（硬件/供电），与代码无关 |

## 9. 与 `datasets/train`、`data/processed` 的关系

- `datasets/train` = **解压后的原始数据**（图像/深度/位姿），是抽帧和转换的输入，**不是训练脚本的直接输入**；
  不需要全量解压：转换按**段**执行，单段可以直接读 `datasets/download/.../<P####>`（§4.0）；
- `data/processed/*.npz` = 转换后的训练 shard；`train_distill.py` 只读 manifest 指向的这些 shard；
- TartanGround：`convert_tartan_gt.py --seq-dir datasets/train/...` → `data/processed/*.npz`（§4.1）；
- TartanGround 教师（可选，仅对比）：`extract_dataset_frames.py` → `prepare_all.py` → `stitch_trajectories.py`（§4.1.1）；
- TUM：`convert_tum.py --seq-dir datasets/train/tum_rgbd/...` → `data/processed/*.npz`（§4.2）；
- GrandTour（教师）：`datasets/train/.../images/hdr_front` → `extract_dataset_frames.py` → `data/frames/<seq>/` → `run_teacher.py` → 教师输出 → `convert_v2_npz.py` → `data/processed/*.npz`（§4.3）。
