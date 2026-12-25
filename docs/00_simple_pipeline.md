# 00 · 极简全流程：视频 → 真里程计

> 说明 **放哪里、跑什么命令、看到什么算成功**。
> 原理见 `01`～`05`，里程计运行时细节见 `06`。
> 想按场景照做：公开数据集训练看 `07`，自采视频训练看 `08`，单视频一键出里程计看 `09`。
> 数据集下载/解压/测试源/轨迹对比图（GT + 教师 + 模型）见 `11` 与 `datasets/README.md`；
> 标注一致性校验见 `12`。
> 项目目录：**/home/miji001/Program/lingbot_mono_vo**
> 所有命令都在 **GPU 服务器**上执行，工作目录固定为：

```bash
cd ~/Program/lingbot_mono_vo
```

---

## 0. 先记住 3 条规则

1. **一个视频 = 一个序列（seq）**。整条链路用同一个名字，例如 `seq_0001`。
2. 名字只用**英文 / 数字 / 下划线**，不要空格、中文、括号。
3. **不同视频的帧绝不能混在同一个目录**；一个 seq 一个帧目录、一个 shard。

| 术语 | 含义 |
|---|---|
| **seq（序列）** | 一段视频的代号，例如 `seq_0001` |
| **帧** | 从视频里抽出来的有序图片 |
| **教师** | LingBot-Map 2.0，负责生成伪真值（位姿/深度） |
| **shard** | 把教师结果转成的训练用 `.npz`，一段序列一个 |
| **manifest** | 告诉训练脚本哪些 shard 用于训练、哪些用于验证的 JSON |

```
data/videos/seq_0001.mp4
      │ 抽帧
      ▼
data/frames/seq_0001/000001.jpg …
      │ 教师推理
      ▼
~/Program/lingbot-map-v2/outputs/seq_0001/
      │ 转 shard
      ▼
data/processed/seq_0001.npz
      │ 建清单 + 训练
      ▼
outputs/gct_small_vo_v1/stage1/best.pt
      │ 推理
      ▼
outputs/odom/seq_0001/trajectory.{npz,csv,tum} + trajectory_summary.json
```

---

## 1. 准备（只做一次）

需要三样东西：**主项目环境**、**教师仓库环境**、**ffmpeg**。

### 1.1 主项目

```bash
cd ~/Program/lingbot_mono_vo
python -m venv .venv
source .venv/bin/activate

# RTX 50 系用 cu128；40/30 系可换 cu126（torch>=2.7 已不再提供 cu124 wheel），已安装可跳过
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,dev]"

python scripts/ops/check/doctor.py            # 体检 + 自动创建 data/ outputs/ logs/ 等目录
python scripts/train/model/download_weights.py  # DINOv2（约 88 MB）+ SkySeg（约 176 MB，可选；已存在会跳过）
```

**通过标准**：`doctor.py` 最后一行是 `0 blocker(s)`。

### 1.2 教师仓库（LingBot-Map 2.0 已安装可跳过）

```bash
cd ~/Program
git clone https://github.com/Robbyant/lingbot-map-v2.git
cd lingbot-map-v2

conda create -n lingbot-map2 python=3.11 -y
conda activate lingbot-map2
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
# 若卡在 flashinfer 依赖：
# pip install --index-url https://pypi.org/simple flashinfer-python && pip install -e .

# 下载教师权重（国内用 --source modelscope）
python download_model.py --source hf --output checkpoints/base-streaming
conda deactivate
```

**通过标准**：`~/Program/lingbot-map-v2/checkpoints/base-streaming/` 下同时有
`model_weights.pt` 和 `config.json`，两个文件必须成对。

### 1.3 系统检查

```bash
ffmpeg -version     # 没有就 sudo apt install -y ffmpeg
nvidia-smi          # 能看到 GPU
```

### 1.4 每次登录后（重启也会丢环境变量）

```bash
cd ~/Program/lingbot_mono_vo
conda deactivate 2>/dev/null || true   # 先退 conda，再激活 venv；顺序反了会互相覆盖 PATH
source .venv/bin/activate
```

---

## 2. 放视频

把视频放到：

```text
~/Program/lingbot_mono_vo/data/videos/<seq>.mp4
```

支持 `mp4 / mov / avi / mkv`；下面统一用 `.mp4` 举例。

上传示例：
1、在本地电脑执行：

```bash
scp seq_0001.mp4 miji001@<服务器IP>:~/Program/lingbot_mono_vo/data/videos/
```

2、手动上传到 /Program/lingbot_mono_vo/data/videos/

**多个视频就并排放，一个视频一个名字：**

```text
data/videos/
├── seq_0001.mp4
├── seq_0002.mp4
└── seq_0003.mp4
```

### 对视频的要求

| 项 | 要求 |
|---|---|
| 时长 | 建议 10~60 秒；**至少能抽出 8 帧** |
| 帧数 | 建议 100~300 帧/段；太长会拖慢教师和训练 |
| 内容 | 连续拍摄，**不要有剪辑/跳切**；尽量拍到地面（米制尺度要用地面标定） |
| 设备 | 一段视频内**不要变焦**；同一段内分辨率固定 |
| 命名 | `<seq>.mp4`，`seq` 只含英文/数字/下划线 |

> 同一个相机、同一高度拍的多个片段，可以各做一个 seq；
> **不同相机或不同安装高度**也能一起训练，但转换 shard 时 `--nominal-height` 要分别填对（见 §5）。

---

## 3. 抽帧（视频 → 有序帧目录）

```bash
python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0001.mp4 --fps 10
```

`--fps` 是**抽样帧率**，不要大于原视频帧率；通常填 5~10。

产物：

```text
data/frames/seq_0001/000001.jpg 000002.jpg ...
```

**通过标准**：末尾打印 `[done] N frames -> data/frames/seq_0001`，且 `N >= 8`
（建议 100~300，想限制数量加 `--max-frames 300`）。

多个视频可以循环：

```bash
for v in data/videos/*.mp4; do
  python scripts/dataset/frames/extract_frames.py --video "$v" --fps 10
done
```

> 帧目录已存在且非空时脚本会拒绝执行；确认要覆盖才加 `--overwrite`。

---

## 4. 教师推理（帧 → 伪真值 npz）

```bash
python scripts/dataset/teacher/run_teacher.py --seq seq_0001 --conda-env lingbot-map2
```

产物：

```text
~/Program/lingbot-map-v2/outputs/seq_0001/*.npz
```

**通过标准**：末尾 `[done] N npz chunk(s) -> .../outputs/seq_0001`。

- 教师输出目录**必须是新目录**。重跑同一段要加 `--overwrite`。
- 帧数少于 8 会直接被拦下。
- 教师仓库不在 `~/Program/lingbot-map-v2` 时，加 `--teacher-repo <实际路径>`。
- 多个视频逐个跑；GPU 上每段约 5~30 分钟。

```bash
for s in seq_0001 seq_0002 seq_0003; do
  python scripts/dataset/teacher/run_teacher.py --seq "$s" --conda-env lingbot-map2
done
```

---

## 5. 转训练 shard（教师 npz → 训练数据）

支持两种米制尺度标定方式（二选一；同时传入时，已知路线长度优先于离地高度）：

```bash
# 方式 A：已知相机离地高度（适合机械狗平地开机、画面拍到地面）
python scripts/dataset/convert/convert_v2_npz.py \
  --npz    ~/Program/lingbot-map-v2/outputs/seq_0001 \
  --images data/frames/seq_0001 \
  --out    data/processed/seq_0001.npz \
  --nominal-height 0.32

# 方式 B：已知路线长度（不依赖地面、高度不好测时推荐！）
#   --known-distance 10.0     -> 这段视频实际走过的总路程（米）
#   --known-displacement 10.0 -> 起点到终点的直线距离（米）
python scripts/dataset/convert/convert_v2_npz.py \
  --npz    ~/Program/lingbot-map-v2/outputs/seq_0002 \
  --images data/frames/seq_0002 \
  --out    data/processed/seq_0002.npz \
  --known-distance 10.0
```

`--nominal-height` 填**相机镜头离地高度（米）**，不是机器人整体高度，必须实测。
每个视频单独填；不同高度或已知距离就分别转换：

```bash
# 0.32 m 的两段
python scripts/dataset/convert/convert_v2_npz.py --npz ~/Program/lingbot-map-v2/outputs/seq_0001 \
  --images data/frames/seq_0001 --out data/processed/seq_0001.npz --nominal-height 0.32
python scripts/dataset/convert/convert_v2_npz.py --npz ~/Program/lingbot-map-v2/outputs/seq_0002 \
  --images data/frames/seq_0002 --out data/processed/seq_0002.npz --nominal-height 0.32

# 0.45 m 的另一段
python scripts/dataset/convert/convert_v2_npz.py --npz ~/Program/lingbot-map-v2/outputs/seq_0003 \
  --images data/frames/seq_0003 --out data/processed/seq_0003.npz --nominal-height 0.45
```

**通过标准（最关键）**：日志出现

```text
[scale] valid=True ... ransac_inlier_ratio=0.xx
```

且 `inlier_ratio > 0.5`。

| 结果 | 处理 |
|---|---|
| `valid=True` 且 inlier > 0.5 | ✅ 这段数据可用 |
| `valid=False` | ❌ 米制学不到：高度填错 / 画面里没有地面 / 片段太短，换片段或重新测高度 |

> 没有地面、纯天空/纯墙面居多的片段，米制尺度会失败，不要硬训。

### 5.1 验证数据集真值 vs 教师伪 GT（可选）

**`--seq` 填 `<teacher>/outputs/` 下的教师输出目录名**（不带路径、不带 `.npz`；切片组填 base，不填 `_p1`）：

```bash
# 数据集真值（metadata.zip / pose_<cam>.txt）vs 教师 poses_c2w
# 推荐：一键生成可视化报告包（index.html / SUMMARY.md / charts/ / data/）
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_abandonedcable_p1000 \
  --report-dir reports/teacher_vs_gt_p1000

# 自动找不到原始数据集时，显式指定原始 TartanGround 序列目录
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_abandonedcable_p1000 \
  --gt-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000

# 全链路审计（学生轨迹/深度/内参/manifest/切片组等，耗时更长）
python scripts/dataset/validate/verify_annotation_consistency.py \
  --data-root . --teacher-root ../lingbot-map-v2 \
  --seq seq_0001 --sample 200
```

> 完整参数、`--seq` 与切片示例、报告解读及排错见 **[12 · 数据集真值 vs 教师伪值校验](12_annotation_consistency_check.md)**。

---

## 6. 生成训练清单（train / val manifest）

```bash
python scripts/dataset/convert/build_manifest.py \
  --npz-dir data/processed \
  --out-dir data/processed \
  --val-ratio 0.2
```

产物（必须和 shard 在同一个目录）：

```text
data/processed/train_manifest.json
data/processed/val_manifest.json
data/processed/manifest_index.json
```

**通过标准**：`[manifest] X train / Y val shards -> data/processed`。

> 划分单位是**整段 shard**（不是帧），同一段视频不会同时出现在 train 和 val，避免数据泄漏。

| 视频数量 | 建议 |
|---|---|
| 1 段 | 能跑，但 val 为空；训练会回退到训练集当验证，**指标偏乐观** |
| 2 段 | 1 train + 1 val，最小可用 |
| ≥ 5 段 | 正式训练，`--val-ratio 0.2`（很多段可用 0.1） |

> manifest 里存的是路径，**训练必须在项目根目录启动**，且不要把 manifest 搬到别处。
> `data/processed` 里只放真正的训练 shard，不要把冒烟数据放进来。

---

## 7. 训练（出 `best.pt`）

### 7.1 先用 CPU 冒烟（约 30 秒，确认代码没坏）

```bash
python scripts/train/run/train_distill.py \
  --model-config configs/model_smoke.yaml \
  --train-config configs/train_smoke.yaml \
  --stage stage1
```

能正常结束即可，不需要真实数据。

### 7.2 先用 2000 步验证链路

编辑 `configs/train_distill.yaml`，把 `curriculum.stage1.steps` 临时改成 `2000`，然后：

```bash
# 前台运行（建议 tmux），日志自动写 logs/stage1.log；另开终端 tail -f logs/stage1.log
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log
```

**通过标准**：

- 首步 `loss≈4.2`；
- 2000 步内 `rel` 明显下降（例如 1.8 → 0.3 量级）；
- 出现 `outputs/gct_small_vo_v1/stage1/best.pt`。

```text
[stage1] step=50/2000 seq=16 hw=(280, 504) loss=0.3892 abs=0.0891 rel=0.1428 | 1.83s/step eta=...
[val] step=2000 ... best=... (new best)
```

### 7.3 正式训练

把 `stage1.steps` 改回 `40000`，再启动：

```bash
# 前台运行（建议 tmux）；另开终端：
#   tail -f logs/stage1.log | grep -E "\[val\]|\[stage1\]"
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log
```

- 5070 Ti 16 GB 上 40000 步约 20+ 小时，建议用 `tmux`。
- 服务器重启或进程被杀后，**原命令重跑即可自动续训**（`latest.pt`）。
- Stage 2 属于进阶（更长序列、显存要求更高）：先把 `hardware.use_compiled_flex_attention` 设为 `true`，再跑 `--stage stage2`；验收链路不需要它。

**最终权重**：

```text
outputs/gct_small_vo_v1/stage1/best.pt
```

验收链路阶段只用 `stage1/best.pt` 就够。

---

## 8. 生成真里程计

### 8.1 单段（推荐先跑这个）

有 shard（可同时算指标）：

```bash
python scripts/test/odometry/run_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --shard data/processed/seq_0001.npz \
  --mode incremental \
  --keyframe-gating \
  --ground-scale-lock --nominal-height 0.32 \
  --t-base-cam \
  --out-dir outputs/odom/seq_0001 \
  --plot
```

> 常用增量推理参数：
> - `--keyframe-gating`：机械狗原地站立不动时**冻结 KV 缓存**，防止静止废帧冲刷历史记忆；
> - `--ground-scale-lock --nominal-height 0.32`：开启在线地面高度低通滤波，抑制长距离尺度漂移；
> - `--scale-factor 1.05`：可选的跨相机固定标量比例修正外参（仅在模型已具备场景无关米制能力后用于微调新镜头系统偏差）。

没有 shard、只有新帧目录（只能看轨迹，没有 ATE）：

```bash
python scripts/test/odometry/run_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --images data/frames/seq_0001 \
  --calib configs/camera_calib.yaml \
  --fps 10 \
  --mode incremental \
  --t-base-cam \
  --out-dir outputs/odom/seq_0001 \
  --plot
```

> `--images` 模式的相机内参来自 `configs/camera_calib.yaml`，必须和实际相机匹配。

#### 新相机必看：改 `configs/camera_calib.yaml`

至少改这 4 个内参（棋盘格标定或厂商参数）：

```yaml
camera:
  width: 1280          # 实际图像宽
  height: 720          # 实际图像高
  fx: 615.0
  fy: 615.0
  cx: 640.0
  cy: 360.0
  nominal_height_m: 0.32   # 镜头离地高度，和 --nominal-height 一致
```

需要 `trajectory_base.tum` / `--t-base-cam` 时，还要填对 `camera.T_base_cam`
（相机 → 机器人 base_link 的旋转与平移）；不填对时 base 系轨迹没有意义。

### 8.2 多段批量

```bash
python scripts/test/odometry/batch_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --shard-dir data/processed \
  --mode incremental \
  --t-base-cam \
  --out-root outputs/odom/batch
```

或只跑验证集：

```bash
python scripts/test/odometry/batch_odometry.py \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --manifest data/processed/val_manifest.json \
  --mode incremental \
  --t-base-cam \
  --out-root outputs/odom/val
```

### 8.3 产物

每一段输出到 `outputs/odom/<seq>/`：

| 文件 | 用途 |
|---|---|
| `trajectory.npz` | 程序读取：`pose_c2w_metric [N,4,4]` + 时间戳 |
| `trajectory.csv` | Excel 直接看：`frame,t,x,y,z,qx,qy,qz,qw,speed_mps` |
| `trajectory.tum` | `evo` 评测/可视化（相机系） |
| `trajectory_base.tum` | 机器人 `base_link` 系（导航用） |
| `trajectory_summary.json` | 指标、漂移曲线、ckpt 哈希 |
| `trajectory.png` | 俯视轨迹图（`--plot`） |

批量还会多出：

```text
outputs/odom/batch/batch_summary.csv
outputs/odom/batch/batch_summary.json
```

---

## 9. 验收（看 3 个数 + 1 张图）

```bash
python - <<'PY'
import json
p = "outputs/odom/seq_0001/trajectory_summary.json"
d = json.load(open(p))
print(json.dumps(d["se3_metric"], indent=2, ensure_ascii=False))
PY
ls outputs/odom/seq_0001/trajectory.png
```

| 指标（`se3_metric`） | 合格线 | 含义 |
|---|---|---|
| `scale_error_pct` | **< 5 %** | 米制尺度误差 |
| `ate_se3_m / gt_length_m` | **< 5 %** | 严格 SE(3) 绝对轨迹误差（不做缩放对齐） |
| `rpe_rot_deg` | **< 0.5 °** | 相对旋转误差（原地转向不崩） |

需要直接算比例时：

```bash
python -c "import json;d=json.load(open('outputs/odom/seq_0001/trajectory_summary.json'))['se3_metric'];print('ATE/GT = %.2f%%' % (100*d['ate_se3_m']/d['gt_length_m']))"
```

三项都过 → 这段里程计可用；再打开 `trajectory.png` 确认轨迹形状没有明显断裂/飞点。

> `trajectory_summary.json` 里现在还有 `verdict`：三项任一不过就是 `FAIL`，
> 并给出 `length_ratio`（预测/GT 轨迹长度比）。`FAIL` 时不要靠拼接/调参掩盖，
> 先查权重步数与米制标定；详见 `09` §6。

- **验收要用没参与训练的序列**（`val_manifest.json` 里的，或全新视频）；拿训练序列验收会偏乐观。
- `--shard` 模式里的 GT 是**教师伪真值**，指标反映“像不像教师”；要验收真实精度，用带真值的数据（例如下面 TUM 样本）。
- 任一项不过：先看 `[scale]` 是否 `valid=True`，再回到 §5（高度/地面）和 §6（训练/验证划分）检查。
- 没有真值（`--images` 模式）时没有 `se3_metric`，只能看轨迹图和速度是否合理。
- 批量验收看 `outputs/odom/batch/batch_summary.csv`，逐段对照上面三条线。

### 9.1 自采视频没有真值，怎么量化验收

拉两条公开的、自带毫米级真值的序列（不用教师、不占 GPU）。
**放到独立目录**，不要污染训练用的 `data/processed`：

```bash
python scripts/dataset/download/fetch_tum_samples.py \
  --to-shard \
  --raw-dir    datasets/download/tum_rgbd \
  --frames-dir data/frames_tum \
  --shard-dir  data/processed_tum \
  --max-frames 300
```

然后分别跑：

```bash
for s in tum_pioneer_slam tum_desk; do
  python scripts/test/odometry/run_odometry.py \
    --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
    --shard data/processed_tum/$s.npz \
    --mode incremental --t-base-cam \
    --out-dir outputs/odom/$s --plot
done
```

它们的 `trajectory_summary.json` 里是**真实 GT**，可直接按上面三条线验收。

---

## 10. 多视频最短路径（一条命令做完 §3~§6）

当 `data/videos/` 下已经放好所有视频：

> 先用**一条视频**把 §3~§8 走通，再批量加量；不要一上来就处理几十段。
>
> **超长视频**（>1024 帧）：直接用 `scripts/test/odometry/auto_odometry.py`；≤1024 帧它会整段一次跑完
> （0 接缝），超长时才按 1000 帧/段切并拼接。一条命令输出最终轨迹；
> 详见 `09_flowC_single_video_to_odometry.md` §3.2 / §4。

```bash
# ① 先看会执行什么，不真正跑
python scripts/dataset/convert/prepare_all.py --dry-run

# ② 正式跑：自动完成 抽帧 → 教师 → shard → manifest
python scripts/dataset/convert/prepare_all.py

# ③ 相机高度不是 0.32 m 时（所有视频同一高度）
python scripts/dataset/convert/prepare_all.py --nominal-height 0.45
```

**不同视频高度不同**时，分组跑：

```bash
python scripts/dataset/convert/prepare_all.py --nominal-height 0.32 --only seq_0001 seq_0002
python scripts/dataset/convert/prepare_all.py --nominal-height 0.45 --only seq_0003
```

常用选项：

| 选项 | 作用 |
|---|---|
| `--only a b` | 只处理指定序列 |
| `--skip-teacher` | 已有 shard 的序列直接跳过（中断后续跑） |
| `--overwrite` | 重跑并覆盖旧帧 / 旧教师输出 |
| `--fps 5` / `--max-frames 300` | 控制抽帧数量和速度 |
| `--val-ratio 0.2` | 最后自动建 manifest 的比例 |

跑完直接看第 7 节训练。失败的序列会单独列出来，修好后用
`python scripts/dataset/convert/prepare_all.py --only <失败的seq>` 重跑。

---

## 11. 常见卡点（只列最常遇到的）

| 现象 | 原因 / 处理 |
|---|---|
| `doctor.py` 有 blocker | 按提示修；多数是没激活 `.venv` 或没装 torch |
| `ffmpeg not found` | `sudo apt install -y ffmpeg` |
| 抽帧报 “already has files” | 该帧目录已有文件；换 seq 名或加 `--overwrite` |
| 教师报 “输出目录已存在” | 加 `--overwrite`，或换新 seq 名 |
| 教师报 `ld: cannot find -lcuda` | 教师 conda 环境缺 `libcuda.so` stub；确认用 `conda run -n lingbot-map2`，不要和主项目 `.venv` 混用 |
| 教师报 `CUDA unknown error` / `requires a BF16-capable CUDA GPU` | 显卡掉线或驱动异常（Xid 79）：关机断电 30 秒冷启动，再 `python scripts/ops/check/gpu_guard.py` 确认退出码为 0 |
| `Manifest not found` | manifest 没和 shard 同目录；重跑 `build_manifest.py --out-dir data/processed` |
| 只有 1 个 shard | val 为空、训练回退到训练集；指标偏乐观，建议至少 2 段 |
| 训练 `best.pt` 不出现 | 没跑验证或中途被杀；stage1 跑满 2000 步应产生 |
| `[scale] valid=False` | `--nominal-height` 错 / 画面无地面；换片段或重测高度 |
| 里程计没有 ATE | 用了 `--images`；改用 `--shard` 才有 GT 指标 |
| 磁盘不够 | `python scripts/ops/deploy/clean.py`（默认只列出）；先清 `outputs/` 旧试验 |

---

## 12. 交付时保留什么

一段序列验收通过后，至少保留：

```text
outputs/gct_small_vo_v1/stage1/best.pt
outputs/odom/<seq>/trajectory.npz
outputs/odom/<seq>/trajectory.csv
outputs/odom/<seq>/trajectory.tum
outputs/odom/<seq>/trajectory_summary.json
outputs/odom/<seq>/trajectory.png
```

`trajectory_summary.json` 里带 `ckpt_sha256_16`，可用来确认这份轨迹对应哪个模型权重。
