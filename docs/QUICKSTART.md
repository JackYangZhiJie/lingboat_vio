# 极简流程

> **在线视频推理与教师对比服务（`http://192.168.1.101:8765/`，推荐直接上传视频使用）：**
> ```bash
> cd /home/miji001/Program/lingbot_mono_vo
>
> # 启动 / 重启 / 停止 / 查看状态与日志
> ./scripts/ops/deploy/start_relvo_server.sh start
> ./scripts/ops/deploy/start_relvo_server.sh restart
> ./scripts/ops/deploy/start_relvo_server.sh stop
> ./scripts/ops/deploy/start_relvo_server.sh status
> ./scripts/ops/deploy/start_relvo_server.sh logs
> ```
> - 使用宿主机现成环境 `/home/miji001/Program/lingbot/envs/lingbot-map2/bin/python`（内置 `PyTorch 2.8+cu128`、`flashinfer`、`lingbot_map2`），无需额外安装。
> - 默认权重：`weights/relvo_step30000_infer.pt`；支持 **1 GB** 视频上传、选视频后自动解析 QuickTime 35mm 等效焦距填入 `(fx, fy, cx, cy)`、默认勾选同时输出教师对比图（取消勾选仅跑模型）、页内弹窗预览 PNG 与下载 `.tum/.csv/.npz/.json`。
>
> **旧版工作台 WebUI（训练 / 数据集 / 报告管理，避开 `8765` 端口用 `8766`）：**
> ```bash
> export PATH="/home/miji001/Program/lingbot/miniforge3/bin:$PATH"
> /home/miji001/Program/lingbot/envs/lingbot-map2/bin/python \
>   scripts/webui/backend/server.py --host 0.0.0.0 --port 8766
> ```
> 以下保留完整命令行版本。详细解释看 [datasets/README.md](../datasets/README.md)。

**本地同步源码并重启远端服务（PowerShell）：**
```powershell
# 打包 + 上传 + 解压覆盖（会自动排除 data/outputs/logs/weights/.venv）
.\scripts\ops\deploy\deploy_source.ps1
# 然后重启服务
ssh miji001@192.168.1.101 "cd /home/miji001/Program/lingbot_mono_vo && ./scripts/ops/deploy/start_relvo_server.sh restart"
```


## 0. 环境

```bash
cd /home/miji001/Program/lingbot_mono_vo
export LINGBOT_ROOT=/home/miji001/Program/lingbot
export CUDA_HOME="$LINGBOT_ROOT/envs/lingbot-map2"
export PATH="$CUDA_HOME/bin:$LINGBOT_ROOT/miniforge3/bin:$PATH"

# 直接使用现成环境 Python（无宿主机 .venv）：
PY="$CUDA_HOME/bin/python"
# 或只跑模型推理 CLI（Docker 封装）：./scripts/ops/deploy/run_relvo.sh video ...
```

---

## 1. datasets 三个文件夹

| 文件夹 | 放什么 | 主要命令 | 产物 |
|---|---|---|---|
| `datasets/download/` | 原始 zip/tar | `python datasets/download/download.py ...` | `datasets/download/<dataset>/` |
| `datasets/train/` | 解压后的数据 + 造 shard | `stage.py`、`convert_*`、教师链路 | `datasets/train/<dataset>/`、`data/processed/*.npz` |
| `datasets/test/` | 每个测试源的数据卡和绘图入口 | `plot_gt_odometry.py`、`plot_model_odometry.py`、`plot_route_map.py` | `datasets/plots/test/<源>/` |

### 1.1 下载

```bash
# TartanGround（必须限子序列数）
python datasets/download/download.py --dataset tartanground \
  --scenes AbandonedCable AbandonedFactory --max-sequences-per-scene 2 \
  --max-download-gb 6 --hf-mirror

# GrandTour ETH-1（最小集）
python datasets/download/download.py --dataset grandtour \
  --scenes 2024-10-01-11-29-55 --minimal --max-download-gb 3 --hf-mirror

# 可选 TUM
python datasets/download/download.py --dataset tum_rgbd --hf-mirror

# 已有 upload_raw.tgz（根目录 = grandtour/ + tartanground/）
tar -xzf upload_raw.tgz -C datasets/download
```

产物：`datasets/download/<dataset>/`

### 1.2 解压 + 体检

```bash
python datasets/train/stage.py --dataset all
python scripts/dataset/download/check_raw_datasets.py
```

产物：`datasets/train/<dataset>/`

退出码 `0` = 数据完整；`2` = 有残缺序列。

### 1.3 解压测试集（自动建测试源）

```bash
# 看还有哪些没解压
python datasets/train/stage.py --dataset all --list-unextracted

# 交互选择（all 或回车=全部）
python datasets/train/stage.py --dataset all --select

# 不交互：解压全部未解压
python datasets/train/stage.py --dataset all --all-unextracted

# 只解压指定序列
python datasets/train/stage.py --dataset tartanground \
  --only AbandonedSchool/Data_omni/P0002
```

解压后会自动生成测试源：

```text
datasets/train/<dataset>/<seq>/
datasets/test/<测试源名>/      # 自动生成，已有同 raw_dir 会跳过
```

测试源命名：

- TartanGround：`tg_<scene>_<route>_<seq>`（省略 route 的 `Data_` 前缀），
  例如 `tartanground/AmusementPark/Data_omni/P0003` → `tg_amusementpark_omni_p0003`。
- GrandTour：`grandtour_<mission>`；TUM：`tum_<seq>`。
- 旧版自动生成的 `tartanground_p0002[_2]` 在重跑 `stage.py` 时会自动迁移成新名字。

按顺序测（1=GT，2=模型，3=路线图）：

```bash
# 1) 数据集自带 GT（不是教师）
python datasets/test/tg_abandonedcable_diff_p1001/plot_gt_odometry.py

# 2) 学生模型推理
python datasets/test/tg_abandonedcable_diff_p1001/plot_model_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt

# 3) GT + 模型路线图；有 --teacher 才画三线
python datasets/test/plot_route_map.py tg_abandonedcable_diff_p1001 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt
```

| 命令 | 作用 | 产物 |
|---|---|---|
| `plot_gt_odometry.py` | 导出数据集真值 GT | `datasets/test/tg_abandonedcable_diff_p1001/gt/trajectory.*`、`datasets/plots/test/tg_abandonedcable_diff_p1001/gt_odometry.png` |
| `plot_model_odometry.py` | 学生模型推理；有轨迹会复用，`--rerun` 强制重跑 | `outputs/odom/tg_abandonedcable_diff_p1001/trajectory.*`、`trajectory_summary.json`、`datasets/plots/test/tg_abandonedcable_diff_p1001/model_odometry.png` |
| `plot_route_map.py` | 复用 GT + 模型，画总线路图并算指标 | `datasets/plots/test/tg_abandonedcable_diff_p1001/route_map.png`、`route_map_metrics.json`（有教师时另出 `teacher_odometry.png`） |

> 若测试源的 `data.shard` 为空，会回退到 `images` + `camera_calib.yaml`（内参不对）；
> 先生成 shard（Linux 路径区分大小写，注意 `P1001` 大写）：
> `python scripts/dataset/convert/convert_tartan_gt.py --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1001 --seq tg_abandonedcable_diff_p1001`
> 然后加 `--shard data/processed/tg_abandonedcable_diff_p1001.npz`。
> ckpt 步数 `<10000` 时只验证流程，不作为最终精度。
> 自动命名：TG `tg_<scene>_<route>_<seq>`（如 `tg_abandonedcable_diff_p1001`）、GT `grandtour_<mission>`、TUM `tum_<seq>`。
> 关闭自动建卡：`--no-test-sources`；改测试源目录：`--test-root`。
> 查看已解压：`find datasets/train/tartanground -mindepth 3 -maxdepth 3 -type d | sort`。

---

## 2. 数据集 → 教师 → 清单 → 训练

### 2.1 TartanGround：真值直出，不过教师

先看哪些序列**缺 shard / 没进清单**，可多选补转（转完自动重建清单）：

```bash
python scripts/dataset/convert/manage_shards.py            # 状态表
python scripts/dataset/convert/manage_shards.py --select   # 多选 1,3,5 或 all
python scripts/dataset/convert/manage_shards.py --rebuild-manifest   # 只重建清单（处理 stale）
```

> 默认会自动切片：新转换 `--frames-per-shard 600`；重建清单前把 ≥1G 的单文件 shard
> 用原始序列重切（旧文件移到 `data/processed_unsplit/`）。关闭：`--no-split`。
> **切片不降低监督质量**：每片位姿仍是原始世界系（绝对米制、不重新锚定、段内连续），
> 而训练窗本来就不跨文件（采样只在单个 shard 内进行），唯一代价是跨片边界 ≤`seq_len`
> 帧的窗口取不到；建清单时 val 按**轨迹成组**切，同一条轨迹的分片不会一边训练一边验证。
> 状态里的 `holdout` = 测试源（`datasets/test/*/dataset.yaml`），按设计不进训练清单，不用管。

**只转一段**（不必解压/转换整个数据集；单段 vs 几段 vs 全量的区别见
[datasets/train/README.md](../datasets/train/README.md) §4.0）：

```bash
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/download/tartanground/AbandonedCable/Data_diff/P1001 \
  --seq tg_abandonedcable_diff_p1001 --overwrite
```

全量（自动遍历）：

```bash
for seq in datasets/train/tartanground/*/*/*; do
  rel=${seq#datasets/train/tartanground/}
  name="tg_$(echo "$rel" | tr '/' '_' | tr 'A-Z' 'a-z')"
  [ -f "data/processed/$name.npz" ] && continue
  python scripts/dataset/convert/convert_tartan_gt.py --seq-dir "$seq" --seq "$name" || break
done
```

产物：`data/processed/tg_*.npz`

### 2.2 TartanGround 过教师（可选，验证/对比用）

TartanGround 本身有真值，正式训练用 2.1；这里只用于跑教师线或做对比。

```bash
# ① 整理帧（P1001 示例；--src 必须与测试源同一序列）
python scripts/dataset/frames/extract_dataset_frames.py --dataset tartanground \
  --src datasets/train/tartanground/AbandonedCable/Data_diff/P1001/image_lcam_front \
  --seq tg_abandonedcable_diff_p1001_teacher --overwrite

# ② 先 dry-run 看会切几段（只打印，不跑教师）
python scripts/dataset/convert/prepare_all.py --only tg_abandonedcable_diff_p1001_teacher \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest --dry-run

# ③ 真正跑：切段 + 教师 + shard
python scripts/dataset/convert/prepare_all.py --only tg_abandonedcable_diff_p1001_teacher \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest

# ④ 用数据集 GT 锚定教师（统一尺度/世界系）
python scripts/dataset/teacher/stitch_trajectories.py \
  --inputs data/processed/tg_abandonedcable_diff_p1001_teacher_p*.npz \
  --overlap 60 \
  --gt-reference datasets/test/tg_abandonedcable_diff_p1001/gt/trajectory.npz \
  --anchor-to-gt --smooth-window 0 \
  --out data/processed --prefix tg_abandonedcable_diff_p1001_teacher

# ⑤ 教师 + GT + 模型三线图
python datasets/test/plot_route_map.py tg_abandonedcable_diff_p1001 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --teacher data/processed/tg_abandonedcable_diff_p1001_teacher.npz
```

产物：`data/frames/tg_abandonedcable_diff_p1001_teacher_p*/`、`data/processed/tg_abandonedcable_diff_p1001_teacher_p*.npz`、`data/processed/tg_abandonedcable_diff_p1001_teacher.npz`、`datasets/plots/test/tg_abandonedcable_diff_p1001/route_map.png`、`route_map_metrics.json`、`teacher_odometry.png`

> `plot_route_map.py` 会自动多写一张 `teacher_odometry.png`（教师单图，总图里教师线常与 GT 重合看不清）；
> 不想写加 `--no-teacher-plot`。
> 画图前坐标统一：**GT 与锚定教师用 GT 第 0 帧相机系**（`inv(T0_gt) @ T`），
> **模型用自身第 0 帧**（`inv(T0_pred) @ T`，与 `plot_model_odometry.py` 一致）；
> 直接按原始世界系画会把 TartanGround（NED，z 朝下）压成一条直线。
> `--align auto` 只对长度比 `<0.3` 或 `>3` 的任意尺度线做显示 Sim(3)，长度接近 GT 但形状/漂移有问题的线
> **不会再被偷偷缩放**；教师 `gt_window` 只裁“比较参考”，图上仍画完整 GT（与 `gt_odometry.png` 同坐标）。

> `--split-over 800` 只是阈值（>800 帧才切）；段数 = `ceil(帧数 / 700)`，如 4000+ 帧 → 6~7 段，每段教师最多读 700+60=760 帧。先用 ② 的 dry-run 看实际段数。
> 想少跑几个长任务：`--split-part-size 900`（每段 ≤960 帧，仍低于教师 1024 容量），四千多帧 → 5 段；不要再高。
> `p*.npz` 靠 shell 通配且按字典序排，段数 ≤9 时顺序正确；到 `p10` 以上请显式写 `p{1..N}`。
> 前提：对应测试源的 `gt/trajectory.npz` 已由 §1.3 的 `plot_gt_odometry.py` 生成。

### 2.3 GrandTour：抽帧 → 教师 → shard

```bash
# ① 整理帧
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
  --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
  --seq gt_20241001_112955 --overwrite

# ② 切段 + 教师 + shard（默认 60 帧重叠）
python scripts/dataset/convert/prepare_all.py --only gt_20241001_112955 \
  --conda-env lingbot-map2 --nominal-height 0 \
  --split-over 800 --split-part-size 700 --no-manifest
```

产物：`data/frames/gt_20241001_112955_p1..p5/`、`data/processed/gt_20241001_112955_p1..p5.npz`

### 2.4 建清单

```bash
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2

# 只把某一段/某几段纳入（单段训练常用）
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed \
  --pattern "tg_abandonedfactory2_p1000*.npz" --val-ratio 0.2
```

产物：`data/processed/train_manifest.json`、`val_manifest.json`

> 只认训练 shard（`images/intrinsics/pose_c2w_metric/depth_metric/depth_conf`）；
> §2.2/§3 生成的纯轨迹 npz（如 `tg_..._teacher.npz`）会被 `[skip]` 忽略。
> 若某序列是测试集，别让它进清单（重建前把它挪出 `data/processed`，或换 `--pattern`）。
> 只有 1 个 shard 时 val 为空，训练会用 train 清单兼任验证（指标偏乐观）。如需分片，请用
> `convert_tartan_gt.py --frames-per-shard 300`（或 `manage_shards.py --split-frames`），注意
> `build_manifest.py` 本身**没有** `--frames-per-shard` 参数；且**同一条轨迹的分片不会再被
> 拆到两边**（按轨迹成组划分，`[manifest] val 按轨迹成组` 会点名）。要严格评估，
> 必须留一条完全独立的序列（`datasets/test/` 的留出源就是这么用的）。

### 2.5 训练

```bash
# 前台运行（建议 tmux）；另开终端 tail -f logs/stage1.log
# Ctrl+C 会问 yes/no，输入 y 确认后保存 latest.pt 退出
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log

# 可选：stage2 续训
python scripts/train/run/train_distill.py --stage stage2 \
  --resume outputs/gct_small_vo_v1/stage1/best.pt
```

产物：`outputs/gct_small_vo_v1/stage1/{best,latest}.pt`、`run_state.json`、`logs/stage1.log`

> 显存硬上限 14GiB（`hardware.max_vram_gb`）；OOM 会自动降 chunk / micro-batch 分组并**重试当前 step**，
> 不会整进程退出；显存闲着时会自动涨回去（日志 `[vram] ... chunk a->b micro-group c->d`）。
> 同一 stage 重复启动会被拒绝（双开会互相 OOM）；前台 `Ctrl+C` 会在当前 step 结束后询问
> `yes/y` 结束还是 `no/n` 继续；`kill <PID>`（SIGTERM）直接保存退出；强退 `kill -9`。
> 细节与排错：见 [datasets/train/README.md](../datasets/train/README.md) §5.3 / §5.5。

### 2.6 增量数据一条龙（转换 → 清单 → 训练）

新增数据后不想手敲 2.1~2.5：

```bash
bash scripts/train/run/convert_and_train.sh --select-file data/tg_60g_select.txt
```

- 清单每行一个序列目录：`datasets/download/tartanground/<Scene>/<Data>/<P####>`
- **转换量 = 清单体积**（示例 `tg_60g_select.txt` ≈ 60GB；`du -sch $(cat data/tg_60g_select.txt) | tail -1` 可核对），清单外的数据不扫描
- **之前转好的 shard 自动跳过**；被中断写坏的半截 npz 会先删除再重转，不会重复转换
- 脚本自动：转 shard → 测试源 shard 暂挪出清单 → `build_manifest` → `gpu_guard` → stage1 训练
- 默认续训；`--fresh` 从头训、`--no-train` 只转+建清单、`--stage2` 转完接着 stage2
- 建议放 tmux 跑，中断后重跑同一条命令即可

### 2.7 校验数据集真值 vs 教师伪值（可选）

> 详细用法、报告解读、切片模式与报错排查见 **[12 · 数据集真值 vs 教师伪值校验](12_annotation_consistency_check.md)**。

- **`check_teacher_vs_dataset_gt.py`**：对比**原始数据集真值**（TartanGround `metadata.zip` / `pose_<cam>.txt`）与**教师输出** `poses_c2w`，自动做全局 Sim(3) 对齐，支持切片按图片内容哈希映射回原始 GT 区间。
- **`report_teacher_vs_gt.py`**：把已有 `report.json` + 41 列逐帧 CSV 离线渲染成可读报告包（不需要原始数据集）。

**`--seq` 填什么**：填 `<teacher>/outputs/` 下的**教师输出目录名**（不带路径、不带 `.npz`）；切片组填 base（如 `tg_x`，对应 `tg_x_p1..pK`）。不知道名字时直接不写 `--seq`。

```bash
ls ../lingbot-map-v2/outputs/

# 一键生成可读可视化报告包（推荐：双击 index.html 即看）
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_abandonedcable_p1000 \
  --report-dir reports/teacher_vs_gt_p1000

# 仅终端打印 / 抽样快查
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --sample 200 --brief

# 找不到原始数据集时显式指定
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x \
  --gt-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000

# 全链路审计（shard schema/深度/内参/manifest/学生输出/切片组）
python scripts/dataset/validate/verify_annotation_consistency.py \
  --data-root . --teacher-root ../lingbot-map-v2 \
  --seq seq_0001 --sample 200 \
  --out reports/annotation_consistency/report.json
```

- `--report-dir` 会产出 `index.html`（内嵌图表 + 自动诊断）、`SUMMARY.md`、`charts/*.png`、`data/per_frame_compact.csv`（14 列 Excel 友好表）以及归档的 `data/report.json`、`data/per_frame_full.csv`、`data/std/*.csv`。
- `[SKIP] ... 没有找到与 '<seq>' 对应的原始 TartanGround 序列` = 原始数据不在默认目录或为自拍视频（正常），需要对比时加 `--gt-dir`。

---

## 3. 单个视频 → 真里程计 / 教师线

> 只要模型 → 3.1；要教师线（单独或对比） → 3.2。以下均以 `seq_1002.mp4` 放在 `data/videos/` 下为例。
> **注意**：当前项目已升级为 `RelVO-E2E`，需显式传 `--model-config configs/model_relvo_e2e.yaml --train-config configs/train_relvo_a100.yaml --ckpt weights/relvo_step30000_infer.pt`；`--nominal-height` 参数已移除，改为可选 `--known-distance` / `--known-displacement` / `--metric-depth-model`。

### 3.1 只出模型（交付用，不过教师）

```bash
cd /home/miji001/Program/lingbot_mono_vo

# 方式 A：直接用宿主机现成 conda 环境
/home/miji001/Program/lingbot/envs/lingbot-map2/bin/python \
  scripts/test/odometry/video_to_odometry.py data/videos/seq_1002.mp4 \
  --ckpt weights/relvo_step30000_infer.pt \
  --model-config configs/model_relvo_e2e.yaml \
  --train-config configs/train_relvo_a100.yaml \
  --calib configs/camera_calib.yaml \
  --source images --fps 10

# 方式 B：用封装脚本（通过预构建 Docker 镜像）
./scripts/ops/deploy/run_relvo.sh video data/videos/seq_1002.mp4 --source images --fps 10
```

产物：`outputs/odom/seq_1002/trajectory.{npz,csv,tum}`、`trajectory_summary.json`、`model_odometry.png`

> `--source images` 不跑教师、不需要 GT：内参取 `configs/camera_calib.yaml`（务必与实际镜头匹配）。
> `--source auto`（默认）若已有 `data/processed/<seq>.npz`：模型仍用原始帧+calib，shard 只作为 `--gt-shard` 叠加 GT 线 + ATE（不现场跑教师）；`--source shard` 才是强制用 shard 训练域图像/内参。

### 3.2 教师线（纯教师图 / 教师 + 模型对比）

```bash
cd /home/miji001/Program/lingbot_mono_vo
export LINGBOT_ROOT=/home/miji001/Program/lingbot
export CUDA_HOME="$LINGBOT_ROOT/envs/lingbot-map2"
export PATH="$CUDA_HOME/bin:$LINGBOT_ROOT/miniforge3/bin:$PATH"
export FLASHINFER_WORKSPACE_BASE="$LINGBOT_ROOT/cache/flashinfer"

# A) 一条命令：抽帧 -> 教师 -> shard -> RelVO-E2E 模型推理 -> 对比图
#    注：直接用新环境 python 并传 --conda-env ""，避免误调用旧的 ~/.conda/envs/lingbot-map2
"$CUDA_HOME/bin/python" scripts/test/odometry/auto_odometry.py data/videos/seq_1002.mp4 \
  --ckpt weights/relvo_step30000_infer.pt \
  --model-config configs/model_relvo_e2e.yaml \
  --train-config configs/train_relvo_a100.yaml \
  --teacher-repo "$LINGBOT_ROOT/lingbot-map-v2" \
  --conda-env "" \
  --calib configs/camera_calib.yaml \
  --fps 10 --whole
# 如需教师按真实米制尺度定标，加上：--known-distance <实际总路程米数>

# B) 只出纯教师轨迹图（不跑模型）
"$CUDA_HOME/bin/python" scripts/dataset/convert/prepare_all.py \
  --only seq_1002 --teacher-repo "$LINGBOT_ROOT/lingbot-map-v2" \
  --conda-env lingbot-map2 --no-manifest
"$CUDA_HOME/bin/python" scripts/test/plot/plot_trajectory.py \
  --curve "teacher=data/processed/seq_1002.npz" \
  --out outputs/odom_teacher/seq_1002/teacher.png

# C) 可选：复用已有 shard 只重跑模型与对比图（加 --skip-teacher）
"$CUDA_HOME/bin/python" scripts/test/odometry/auto_odometry.py data/videos/seq_1002.mp4 \
  --ckpt weights/relvo_step30000_infer.pt \
  --model-config configs/model_relvo_e2e.yaml \
  --train-config configs/train_relvo_a100.yaml \
  --teacher-repo "$LINGBOT_ROOT/lingbot-map-v2" \
  --conda-env "" \
  --calib configs/camera_calib.yaml \
  --fps 10 --whole --skip-teacher
```

产物：`data/processed/seq_1002.npz`、`outputs/odom_teacher/seq_1002/trajectory.{npz,csv,tum}`、`trajectory_summary.json`、`teacher_vs_model.{png,json}`

> 教师默认输出是**无尺度（归一化）位姿**（`scale_valid: False`），若未传 `--known-distance`，长度数值不代表真实米数（对比形状时请看尺度对齐图；或在 `http://192.168.1.101:8765/` 上传视频并勾选教师，会自动按第 0 帧起点 + 最优尺度因子同图叠加）。
> 教师诊断路径默认写到 `outputs/odom_teacher/`，与 §3.1 的纯模型交付 `outputs/odom/` **目录分开**，不会互相覆盖。
> `--whole` 适合 ≤1024 帧；超过 1024 帧去掉 `--whole`，并先把教师分片拼起来：
> `python scripts/dataset/teacher/stitch_trajectories.py --inputs data/processed/seq_1002_p*.npz --overlap 60 --out data/processed --prefix seq_1002_teacher`。
> **教师推理需要 ~7–9GB 空闲显存**：若训练正在占用显存，请先停训练再跑教师。
