# 08 · 路线 B：用「自己拍的视频」从抽帧到训练（保姆级）

> **你不需要读代码。** 从上到下照抄命令，每一步都有「验收标准」，通过再进下一步。
> 适用场景：你手里是**自己采集的视频**（手机 / 运动相机 / 机械狗相机），数量不多（1~10 段）。
> 最终结果：`outputs/gct_small_vo_v1/stage1/best.pt`（之后可用于跑里程计，见 `09`）。

> 不知道选哪条路线？
> - 用公开数据集训练 → [datasets/README.md](../datasets/README.md)
> - 用自己拍的视频训练 → **本文（08）**
> - 只想拿一个视频输出每帧里程计 → `09_flowC_single_video_to_odometry.md`

> **执行位置（很重要）**：本文命令全部在 **Linux GPU 服务器**上执行。
> 你当前的 Windows / VS Code 只能做「看文档、上传视频、打包源码、scp」；
> 教师推理和训练依赖 Linux + CUDA，**不要在纯 Windows 上尝试**。
>
> **同步源码（Windows 侧一键）**：`.\scripts\ops\deploy_source.ps1` —— 打包 → scp → 服务器就地解压，见 §2.3。

> **路径约定（每个新终端先执行一次）**：
>
```bash
export PROJ=/home/miji001/Program/lingbot_mono_vo
export TEACHER=/home/miji001/Program/lingbot-map-v2
cd $PROJ
echo "PROJ=$PROJ"; echo "TEACHER=$TEACHER"
 ```
>
> 路径不同就改成你的实际路径；`$PROJ` / `$TEACHER` 只对当前终端有效，**新开终端要重新执行**。
> 本文后面所有 `$PROJ` / `$TEACHER` 都依赖这两个变量。

---

## 0. 这份文档的输入和输出

| 项 | 内容 |
|---|---|
| 输入 | `data/videos/<seq>.mp4`（一段视频 = 一个 seq） |
| 中间产物 | 帧目录 → 教师 npz → 训练 shard → manifest |
| 最终产物 | `outputs/gct_small_vo_v1/stage1/{latest.pt,best.pt}` |
| 预计总耗时 | 单段：抽帧 < 1 分钟 + 教师 5~30 分钟 + 转 shard < 1 分钟；训练 2000 步约 1 小时 |
| 预计磁盘 | 每段视频约 1~2 GB 临时空间（教师输出可删） |

> **重要建议**：先用**一条视频**把本文 §4~§8 走通，确认能产出 `best.pt`；
> 再一次性加入其余视频。不要一上来就处理几十段。

---

## 1. 这条链路和路线 A 的区别

只有**第 ① 步**不同，后面完全一样：

```text
路线 A：image_lcam_front.zip / hdr_front.tar ──┐
                                              ├─► data/frames/<seq>/ ─► ② 教师 ─► ③ shard ─► ④ manifest ─► ⑤ 训练
路线 B：data/videos/<seq>.mp4 ────────────────┘
```

| 步骤 | 路线 A 用的脚本 | 路线 B 用的脚本 |
|---|---|---|
| ① 抽帧 | `extract_dataset_frames.py` | **`extract_frames.py`**（ffmpeg） |
| ② 教师 | `run_teacher.py` | 相同 |
| ③ shard | `convert_v2_npz.py` | 相同（但**通常要定标**） |
| ④ manifest | `build_manifest.py` | 相同 |
| ⑤ 训练 | `train_distill.py` | 相同 |

> 区别的关键：自己拍视频时你**知道相机离地高度**（例如机械狗 0.32 m），
> 所以第 ③ 步通常应该传 `--nominal-height`，让模型学到真实米制尺度。

---

## 2. 一次性环境准备

### 2.1 登录并激活项目环境

先执行本文顶部的「路径约定」，然后：

```bash
cd $PROJ
conda deactivate 2>/dev/null || true   # 先退 conda，再激活 venv
source .venv/bin/activate
```

> **教师仓库必须和项目同级**：`doctor.py` 与 `run_teacher.py` 默认都按
> `$PROJ/../lingbot-map-v2` 查找教师。放到别处时 `run_teacher.py` 可加 `--teacher-repo`，
> 但 `doctor.py` 仍会报 fail（它没有这个参数）。

### 2.2 检查三样东西

```bash
cd $PROJ
python scripts/ops/check/doctor.py          # 需要 0 blocker(s)
ffmpeg -version                   # 没有就 sudo apt install -y ffmpeg
ls -lh $TEACHER/checkpoints/base-streaming/
df -h $PROJ                       # 建议至少留 20 GB
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

教师仓库/权重的安装见 `00_simple_pipeline.md` §1.2；主项目环境见 [datasets/README.md §3.0](../datasets/README.md)（每个新终端先激活 `.venv`）；
教师环境首次安装的完整命令见 [05_lingbot_map2_setup.md](05_lingbot_map2_setup.md)。

**`doctor.py` 怎么看**：

- `0 blocker(s), N warning(s)`：warning 一般可接受；退出码 `0` 全绿、`1` 有 blocker、`2` 只有 warning 或无 GPU。
- `lingbot_map2 not importable here` 是**预期** warning（教师在 conda 环境里，不在主项目 `.venv`）。
- **没有 GPU 的机器只能跑 CPU 冒烟，不能正式训练**。

### 2.3 从 Windows 一键同步源码（可选，改完代码再用）

改完代码要传到服务器时，不用再手动 tar + scp：

```powershell
cd D:\LeanwoProgram\lingbot\lingbot_mono_vo
.\scripts\ops\deploy_source.ps1              # 打包 -> scp -> 服务器就地解压
.\scripts\ops\deploy_source.ps1 -DryRun      # 只看会打包哪些文件、会执行什么命令
.\scripts\ops\deploy_source.ps1 -NoExtract   # 只上传，不在服务器解压
```

| 参数 | 默认 | 作用 |
|---|---|---|
| `-Server` | `192.168.110.192` | GPU 服务器 IP |
| `-User` | `miji001` | 登录用户 |
| `-RemoteProject` | `~/Program/lingbot_mono_vo` | 服务器项目目录 |
| `-NoPack` | — | 复用已有 tar 包，只上传 |
| `-NoExtract` | — | 跳过远端 `tar -xzf` |
| `-DryRun` | — | 只打印，不写不传 |

> 双击 `scripts\ops\deploy\deploy_source.cmd` 也行（参数原样透传）。
> 建议先用 `ssh-copy-id miji001@192.168.110.192` 配免密，否则每次要输密码。
> 打包内容 = git 跟踪 + 未忽略的新文件；`data/ outputs/ logs/ weights/ .venv/` 永远不进包，
> 所以**不会覆盖服务器上的数据、输出和日志**。

---

## 3. 放视频：命名和采集要求

### 3.1 放哪里

```text
$PROJ/data/videos/
├── seq_0001.mp4
├── seq_0002.mp4
└── seq_0003.mov        # 也支持 mov / avi / mkv
```

服务器上先确保目录存在；从本机上传：

```bash
# 服务器上
mkdir -p ~/Program/lingbot_mono_vo/data/videos
```

本机（注意：**本机 shell 里没有 `$PROJ`**，远程路径要写完整）：

```bash
# 单个文件
scp seq_0001.mp4 miji001@<服务器IP>:~/Program/lingbot_mono_vo/data/videos/

# 整个目录（多视频，支持断点续传）
rsync -avP data/videos/ miji001@<服务器IP>:~/Program/lingbot_mono_vo/data/videos/
```

### 3.2 对视频的要求（不满足会直接导致训练效果差）

| 项 | 要求 | 原因 |
|---|---|---|
| 时长 | 建议 10~60 秒 | 太短教师学不到运动，太长教师成本高 |
| 帧数 | 建议 100~300 帧/段 | 至少 8 帧（教师 warm-up），32 帧以下基本没用 |
| 内容 | 连续拍摄，**不能有剪辑/跳切** | 跳切会制造假运动 |
| 画面 | **尽量拍到地面** | 米制尺度靠地面标定 |
| 设备 | 一段内**不要变焦**、切换广角/长焦 | 内参变化会破坏几何 |
| 分辨率 | 一段内固定；建议 720p / 1080p | 训练支持多分辨率，但推理时标定必须对得上 |
| 方向 | 手机竖拍就全程竖拍，**不要中途横竖切换** | 帧尺寸/内参变化，轨迹会歪 |
| 命名 | `<seq>.mp4`，只用英文/数字/下划线 | 决定全链路目录名 |
| 不同视频 | **绝不能混进同一个帧目录** | 一个 seq 一个目录 |

> 同一个相机、同一高度拍的多段，可各做一个 seq 一起训练；
> 不同相机/不同高度也能一起训练，但第 ③ 步要分别填对 `--nominal-height`。
>
> **长视频建议切段**：一段 10~60 秒、100~300 帧最合适。几分钟的长视频请用
> `extract_frames.py --start <秒> --duration <秒>` 抽成多个区间，每个区间一个独立 `seq`；
> 不要把一个 5 分钟视频硬塞给教师。
>
> 如果帧**已经**抽成一个大目录（比如 800 帧），不要重抽，用 §4.4 的 `split_frames.py` 就地切段。

---

## 4. 步骤 ①：抽帧（视频 → 有序帧目录）

### 4.1 先干跑（只打印 ffmpeg 命令）

```bash
cd $PROJ
python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0001.mp4 --fps 10 --dry-run
```

### 4.2 真抽

```bash
# 最常用：10 fps，自动输出 data/frames/seq_0001/
python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0001.mp4 --fps 10
```

常用变体：

```bash
# 长视频限制帧数
python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0001.mp4 --fps 10 --max-frames 300

# 只取一段：从第 5 秒开始，取 20 秒
python scripts/dataset/frames/extract_frames.py --video data/videos/seq_0001.mp4 \
  --fps 10 --start 5 --duration 20

# 视频少但想一次抽完
for v in data/videos/*.mp4; do
  python scripts/dataset/frames/extract_frames.py --video "$v" --fps 10 --max-frames 300 || break
done
```

| 参数 | 作用 | 建议 |
|---|---|---|
| `--fps` | 抽样帧率 | 5~10（不能高于原视频帧率） |
| `--max-frames` | 最多留多少帧 | 100~300 |
| `--start` / `--duration` | 只取一段（秒） | 视频开头有杂物时用 |
| `--quality` | JPEG 质量 | 2=高，5=更小 |
| `--out` | 改输出目录 | 默认 `data/frames/<视频名>` |
| `--overwrite` | 帧目录非空时覆盖 | 重跑时才加 |

### 4.3 验收

```bash
ls data/frames/seq_0001 | head -3     # 000001.jpg 000002.jpg ...
ls data/frames/seq_0001 | wc -l       # 建议 100~300
```

**通过标准**：

- 末尾出现 `[done] N frames -> data/frames/seq_0001`；
- `N >= 8`（教师要求），建议 100~300；
- 文件名从 `000001.jpg` 开始，字典序 = 时间序。

> 抽帧目录非空时脚本会拒绝执行；确认要覆盖才加 `--overwrite`。

### 4.4 已有超长帧目录（>300 帧）怎么切段

> **更省事（可选）**：`python scripts/dataset/convert/prepare_all.py --only seq_0001 --split-over 300` 会自动切段
> → 逐段教师 → 逐段 shard（见 §9）。不加 `--split-over` 就默认不切、一次跑完。
> 本节是手动切段的完整说明。

帧已经抽完、目录里有 800 帧这种超长序列时，**不要重抽**，就地切成几份：

```bash
cd $PROJ
python scripts/dataset/frames/split_frames.py --seq seq_0001 --parts 5 --dry-run   # 先看怎么切
python scripts/dataset/frames/split_frames.py --seq seq_0001 --parts 5
```

产物（默认**复制**，每段从 `000001` 重新编号，源目录原样保留）：

```text
data/frames/seq_0001/          # 原目录，不动
data/frames/seq_0001_p1/       # 000001.jpg …
data/frames/seq_0001_p2/
…
data/frames/seq_0001_p5/
```

| 参数 | 作用 | 建议 |
|---|---|---|
| `--parts N` | 均分成 N 份 | 800 帧 → 5 份：161/161/161/160/160 |
| `--per-part N` | 每份最多 N 帧（自动算份数） | 想让每段都 ≤300 帧时用 |
| `--prefix <名>` | 改输出前缀 | 默认用源目录名 |
| `--keep-names` | 不重新编号 | 需要和原帧名对照时用 |
| `--move` | 移动而非复制 | 磁盘紧张时用（源目录会被清空） |
| `--overwrite` | 覆盖已有分片目录 | 重切时用 |

脚本结束会把下面这些命令**直接打印出来**，逐段执行即可：

```bash
for s in seq_1002_p1 seq_1002_p2 seq_1002_p3 seq_1002_p4 seq_1002_p5; do
  python scripts/ops/check/gpu_guard.py || break          # 0=正常 2=卡已掉 3=温度/显存异常
  python scripts/dataset/teacher/run_teacher.py --seq "$s" --conda-env lingbot-map2 || break
done

for s in seq_1002_p1 seq_1002_p2 seq_1002_p3 seq_1002_p4 seq_1002_p5; do
  python scripts/dataset/convert/convert_v2_npz.py --npz $TEACHER/outputs/$s \
    --images data/frames/$s --out data/processed/$s.npz --nominal-height 0.32
done

python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2
```

> **切段的代价**：每段都从自己的第一帧重新起算，**段与段之间没有轨迹连续性**，各自有独立的原点与尺度。
> 用于蒸馏训练没问题（每段本来就是独立 clip），但不要把 5 段拼成一条长轨迹看。
> 好处是**故障止损**：教师不支持断点续跑，中途挂了只损失一段。
>
> 每段至少 8 帧（教师 warm-up），否则脚本直接拒绝；单段 < 32 帧会告警。

---

## 5. 步骤 ②：教师推理（帧 → 伪真值 npz）

### 5.1 先干跑

```bash
cd $PROJ
python scripts/dataset/teacher/run_teacher.py --seq seq_0001 --conda-env lingbot-map2 --dry-run
```

### 5.2 真跑（视频少就逐条跑）

```bash
python scripts/dataset/teacher/run_teacher.py --seq seq_0001 --conda-env lingbot-map2

# 有多条
for s in seq_0001 seq_0002 seq_0003; do
  python scripts/dataset/teacher/run_teacher.py --seq "$s" --conda-env lingbot-map2 || break
done
```

**验收**：

```bash
ls -lh $TEACHER/outputs/seq_1002/
python scripts/dataset/teacher/probe_v2_repo.py --npz $TEACHER/outputs/seq_1002
```

通过标准：出现 `.npz` 分块 + `manifest.json`，末尾 `[done] N npz chunk(s)`。

> 输出目录必须是新目录；重跑同一段加 `--overwrite`。
> 单条 5~30 分钟，GPU 上不要并发。
>
> **开跑前先自检**：`python scripts/ops/check/gpu_guard.py`（退出码 `0`=正常、`2`=卡已掉/驱动异常、`3`=温度或显存异常）。
> 掉过卡（Xid 79）的机器**每次重启后都要先跑它**，别让半残的卡再浪费一次 30 分钟的推理。
> 循环里写成 `python scripts/ops/check/gpu_guard.py || break` 即可自动止损。

---

## 6. 步骤 ③：转训练 shard（这一步决定「米制」）

### 6.1 先选一种定标方式

| 方式 | 命令参数 | 什么时候用 |
|---|---|---|
| 已知相机离地高度 | `--nominal-height 0.32` | 机械狗/固定支架，画面能看到地面（**最常用**） |
| 已知实际路程 | `--known-distance 12.5` | 不依赖地面，或高度不好测 |
| 已知首尾直线距离 | `--known-displacement 8.0` | 走了一条直线，起点终点距离可量 |
| 不定标 | 不传 | 只验证链路，**只训相对尺度** |

> 同时传时：`--known-distance` / `--known-displacement` 优先于 `--nominal-height`。
> `--nominal-height` 填的是**镜头离地高度（米）**，不是机器人整体高度，必须实测。
>
> **参数怎么量**：
> - `--nominal-height`：卷尺量「镜头光心 → 地面」，或查机械狗相机的安装高度；不同姿态/云台要取实际值。
> - `--known-distance`：这段视频**实际走过的路径总长**（可沿路线量、用场地尺寸估算、或参考机器人里程）。
> - `--known-displacement`：只适合**近似直线**的片段，填起点到终点的直线距离。
> - 三者填错都会导致**整段尺度系统性偏大/偏小**，比不填更糟。

### 6.2 转换命令

```bash
cd $PROJ

# 方式 A：已知镜头离地 0.32 m
python scripts/dataset/convert/convert_v2_npz.py \
  --npz    $TEACHER/outputs/seq_0001 \
  --images data/frames/seq_0001 \
  --out    data/processed/seq_0001.npz \
  --nominal-height 0.32

# 方式 B：已知这段实际走了 12.5 m
python scripts/dataset/convert/convert_v2_npz.py \
  --npz    $TEACHER/outputs/seq_0001 \
  --images data/frames/seq_0001 \
  --out    data/processed/seq_0001.npz \
  --known-distance 12.5
```

不同高度的视频要分别转换：

```bash
# 0.32 m 的两段
python scripts/dataset/convert/convert_v2_npz.py --npz $TEACHER/outputs/seq_0001 \
  --images data/frames/seq_0001 --out data/processed/seq_0001.npz --nominal-height 0.32

python scripts/dataset/convert/convert_v2_npz.py --npz $TEACHER/outputs/seq_0002 \
  --images data/frames/seq_0002 --out data/processed/seq_0002.npz --nominal-height 0.32

# 0.45 m 的另一段
python scripts/dataset/convert/convert_v2_npz.py --npz $TEACHER/outputs/seq_0003 \
  --images data/frames/seq_0003 --out data/processed/seq_0003.npz --nominal-height 0.45
```

### 6.3 验收（最关键的一步）

日志必须出现：

```text
[scale] method=ground_ransac valid=True scale=1.2345 ransac_inlier_ratio=0.72
```

判定：

| 结果 | 含义 | 处理 |
|---|---|---|
| `valid=True` 且 `inlier_ratio > 0.5` | ✅ 这段可用，且学到米制 | 继续 |
| `valid=True` 但 inlier < 0.5 | ⚠️ 定标不太可靠 | 换片段 / 重测高度 |
| `valid=False`（`--known-*` 只在轨迹过短时失败） | ❌ 米制没锚上 | 检查参数或改用 `--known-distance` |

再检查 shard 字段：

```bash
python - <<'PY'
import numpy as np
z = np.load("data/processed/seq_0001.npz")
for k in z.files:
    print(f"{k:20s} {str(z[k].shape):20s} {z[k].dtype}")
print("scale_valid =", bool(z["scale_valid"]))
PY
```

必须包含：`images`、`intrinsics`、`pose_c2w_metric`、`depth_metric`、`depth_conf`、`scale_valid`。

> 转换日志里的 `[read] ... S=N` 必须等于 `ls data/frames/<seq> | wc -l`；
> 不相等说明教师输出的 npz 和帧目录不是同一条序列。
>
> 纯天空/纯墙面、没有地面的片段，地面定标会失败。这种片段不要硬训，换一段。
>
> 如果转换后发现**轨迹方向整体相反 / 越走越远**，说明教师 npz 存的是 w2c：
> 加 `--pose-convention w2c` 重新转换同一段即可。

---

## 7. 步骤 ④：生成训练清单（train / val）

```bash
cd $PROJ
python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2
```

**验收**：

```text
[manifest] X train / Y val shards -> data/processed
```

生成 `train_manifest.json` / `val_manifest.json` / `manifest_index.json`。

再跑一次体检，确认 Data 段能看到 shard 与 manifest：

```bash
python scripts/ops/check/doctor.py | sed -n '/--- Data ---/,/---/p'
# 应看到 training shards: N npz 和 train_manifest.json: X sequences
```

> **`data/processed/` 只放真正的训练 shard。**
> `build_manifest.py` 默认按 `**/*.npz` **递归**扫描；如果把冒烟 shard、TUM 评测 shard
> 或临时测试文件放进 `data/processed/`，它们会被当成训练数据。
> 冒烟数据放 `data/processed_smoke/`，TUM 评测放 `data/processed_tum/`。

### 7.1 视频少的时候怎么划分

| 视频数量 | 结果 | 建议 |
|---|---|---|
| 1 段 | val 为空，训练时回退到训练集 | 只能验证链路，指标偏乐观 |
| 2 段 | 1 train + 1 val | 最小可用 |
| 3~5 段 | 2~4 train + 1 val | 可以开始正式训练 |
| ≥ 10 段 | 正式规模 | 泛化更好 |

> 划分单位是**整段 shard**，同一段不会同时进 train 和 val，避免数据泄漏。
> manifest 存的是路径，**训练必须在 `$PROJ` 下启动**，且不要把 manifest 搬走。
>
> **只有 1 段自采视频**时，最稳的做法是先用路线 `07` 的 1~2 段公开数据凑出验证集，
> 再和自采 shard 一起训练；否则 val 为空，无法判断是否过拟合。

---

## 8. 步骤 ⑤：训练

### 8.1 改两个配置（`configs/train_distill.yaml`，只改数值）

```yaml
loss:
  lambda_token_distill: 0.0     # 我们的 shard 没有 teacher_special
curriculum:
  stage1:
    steps: 2000                 # 先 2000 步验证；跑通后改回 40000
```

### 8.2 2000 步链路验证

```bash
cd $PROJ
# 前台运行（建议 tmux）；另开终端：tail -f logs/stage1.log | grep -E "\[stage1\]|\[val\]"
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log
```

**通过标准**：

- 启动时打印 `[val] N sequence(s) from ...`，N 与 `val_manifest.json` 里的条数一致；
- 日志出现 `step=... loss=...`，`rel` 明显下降；
- 出现 `outputs/gct_small_vo_v1/stage1/best.pt`。

> 如果 N=0，说明 manifest 没被读到或 val 为空；先回第 7 步重新生成。

### 8.3 正式训练（40000 步）

把 `stage1.steps` 改回 `40000`，原命令重跑：

```bash
# 前台运行（建议 tmux）；另开终端：tail -f logs/stage1.log | grep -E "\[stage1\]|\[val\]"
python scripts/train/run/train_distill.py --stage stage1 --log-file logs/stage1.log
```

- 5070 Ti 16 GB 约 20+ 小时，建议 `tmux`。
- 中断后原命令重跑即可（`auto_resume: true` 读 `latest.pt`）。
- 视频少（1~2 段）时容易过拟合，正式使用前应补数据。

#### 训练监控、停止与续训

```bash
# 另开一个终端监控
nvidia-smi
tail -f $PROJ/logs/stage1.log | grep -E "\[stage1\]|\[val\]"

# 停止（前台/tmux 运行时按 Ctrl+C → 当前 step 结束后输入 y/yes 确认，n/no 继续）
# 后台运行没有交互终端时用 SIGTERM（直接优雅保存退出，不询问）：
pkill -f "train_distill.py --stage stage1"

# 续训：原命令重跑即可（auto_resume 读 latest.pt）
```

> `best.pt` 只在「验证 loss 创新低」或「最后一步兜底」时写入。
> 续训时 `best_val` 从 `latest.pt` 继承；本次没超过历史最优，`best.pt` 时间戳不变，属正常。
>
> `best.pt` 不出现/不更新的诊断表和清理/备份命令见 `datasets/train/README.md` §5.5 与 §7。

### 8.4 Stage 2（可选）

```yaml
hardware:
  use_compiled_flex_attention: true
```

```bash
python scripts/train/run/train_distill.py --stage stage2 \
  --resume outputs/gct_small_vo_v1/stage1/best.pt
```

---

## 9. 可选：一条命令做完第 4~7 步

视频已经全部放进 `data/videos/` 时：

```bash
cd $PROJ

# 先看会执行什么
python scripts/dataset/convert/prepare_all.py --dry-run

# 正式跑：抽帧 → 教师 → shard → manifest
python scripts/dataset/convert/prepare_all.py --conda-env lingbot-map2 --nominal-height 0.32
```

**不同视频高度不同**时，分组跑：

```bash
python scripts/dataset/convert/prepare_all.py --conda-env lingbot-map2 --nominal-height 0.32 --only seq_0001 seq_0002
python scripts/dataset/convert/prepare_all.py --conda-env lingbot-map2 --nominal-height 0.45 --only seq_0003
```

**可选：帧已抽好但很长**（如 844 帧）时，让脚本自动切段再逐段推理：

```bash
python scripts/dataset/convert/prepare_all.py --only seq_0001 \
  --conda-env lingbot-map2 --nominal-height 0.32 --split-over 300
```
**更推荐：抽帧时就分段**（段间默认重叠 60 帧 ≈ 6 s@10 fps，后续可拼接轨迹）：

```bash
python scripts/dataset/convert/prepare_all.py --only seq_0002 \
  --conda-env lingbot-map2 --nominal-height 0.32 \
  --segment-frames 300 --segment-overlap 60
```

> 旧版用 8 帧重叠切出的分片，stitch 时必须显式 `--overlap 8`；要升级到 60 需重新切段并重跑教师。
产出 `seq_0001_p1..p3` 三段的帧目录、教师输出与 `data/processed/seq_0001_p1.npz …`；
原帧目录会改名为 `_seq_0001_full`（`_` 前缀，后续自动忽略），**不会重新抽帧**。
> **回到整段**：不加 `--split-over` 重跑会自动把 `_seq_0002_full` 改回 `seq_0002` 并忽略分片；
> 旧分片目录可手动删除。若 `$TEACHER/outputs/seq_0002` 有残留目录，先手动删掉（别用 `--overwrite`，会重抽帧）。
常用选项：

| 选项 | 作用 |
|---|---|
| `--only a b` | 只处理指定序列 |
| `--skip-teacher` | 已有 shard 的序列直接跳过（中断后续跑） |
| `--overwrite` | 重跑并覆盖旧帧 / 旧教师输出 |
| `--teacher-repo <路径>` | 教师仓库位置（默认 `~/Program/lingbot-map-v2`，不使用 `$TEACHER`） |
| `--conda-env lingbot-map2` | 教师所用 conda 环境 |
| `--fps 5` / `--max-frames 300` | 控制抽帧数量和速度 |
| `--split-over N` | 可选：帧数超过 N **才**自动切段（`<seq>_p1..N`，默认 0 = 不切，一次跑完） |
| `--split-part-size M` | 配合 `--split-over`：每段最多 M 帧（默认 300，下限 32） |
| `--segment-frames N` | 可选：**抽帧时直接分段**，每段最多 N 帧（0=不分段） |
| `--segment-overlap K` | 分段重叠帧数（默认 60 ≈ 6 s@10 fps，供轨迹拼接；旧 8 帧数据显式传 8） |
| `--skip-gpu-check` | 透传给 `run_teacher.py`，跳过教师前的 GPU 自检 |
| `--val-ratio 0.2` | 最后自动建 manifest 的比例 |
| `--nominal-height 0` | 不做米制定标（只跑通链路时用） |

跑完直接看第 8 节训练。失败的序列会单独列出来，修好后用
`python scripts/dataset/convert/prepare_all.py --only <失败的seq>` 重跑。

> `prepare_all.py` 默认 `--nominal-height 0.32`。**同一批视频高度不一致时，绝对不要一把梭。**

---

## 10. 以后加数据（增量训练）

1. 新视频放 `data/videos/<新seq>.mp4`（名字不能和已有重复）；
2. 重复第 4~6 步：抽帧 → 教师 → 转 shard；
3. **必须重跑**第 7 步 `build_manifest.py`，否则训练看不到新数据；
4. 原训练命令重跑（会自动续训），或从头训。

---

## 11. 产物清单与保留策略

| 产物 | 是否必须保留 | 说明 |
|---|---|---|
| `data/videos/<seq>.mp4` | 建议保留 | 原始素材，重做帧时用 |
| `data/frames/<seq>/` | 建议保留 | 重新转 shard 时要与 npz 对齐 |
| `$TEACHER/outputs/<seq>/` | 可删 | 转完 shard 后 `rm -rf` 可省 0.2~1 GB/段 |
| `data/processed/<seq>.npz` | **必须** | 训练数据 |
| `data/processed/*_manifest.json` | **必须** | 训练入口 |
| `outputs/gct_small_vo_v1/stage1/best.pt` | **必须** | 最终模型 |
| `logs/stage1.log` | 建议 | 排错、续训依据 |

---

## 12. 全流程验收总表

| 步骤 | 命令 | 成功标志 |
|---|---|---|
| ① 抽帧 | `extract_frames.py` | `[done] N frames`，N ≥ 8 |
| ② 教师 | `run_teacher.py` | `[done] N npz chunk(s)` |
| ③ 转 shard | `convert_v2_npz.py` | `[scale] valid=True` 且 inlier > 0.5（或明确选择不定标） |
| ④ 清单 | `build_manifest.py` | `[manifest] X train / Y val` |
| ⑤ 训练 | `train_distill.py` | 日志有 `loss=`，出现 `best.pt` |
| 体检 | `doctor.py` | `0 blocker(s)` |

---

## 13. 常见报错与处理

| 现象 | 原因 / 处理 |
|---|---|
| `ffmpeg not found` | `sudo apt install -y ffmpeg` |
| `video not found` | 视频没放进 `data/videos/`，或路径写错 |
| 抽帧报 `already has files` | 帧目录非空；换 seq 名或加 `--overwrite` |
| `只有 N 帧，教师至少需要 8 帧` | `--fps` 太低 / 视频太短；重抽 |
| 教师 `输出目录已存在` | 加 `--overwrite` 或换新 seq |
| 帧太多、想分几次推理 | `python scripts/dataset/frames/split_frames.py --seq <seq> --parts 5`（见 §4.4） |
| 教师跑到一半 GPU 掉卡 / `No devices were found` | 硬件故障（查 `journalctl -k \| grep Xid`）；重启后用 §4.4 切段重跑，只补失败那段 |
| `ld: cannot find -lcuda` | 教师环境问题；确认用 `conda run -n lingbot-map2` |
| `--images has N frames but the npz holds S=M` | 帧目录和教师 npz 不是同一条序列 |
| `convert` 报 `No depth key found` | 教师推理时被加了 `--no-depth`；去掉它重跑教师 |
| 给 `run_teacher.py` 传了 `--max-frames 150` 却没截断 | 教师里的 `--max-frames` 是时序容量，不是截断；截断请用抽帧的 `--max-frames` |
| `[scale] valid=False` | 没传定标参数，属正常；要米制按第 6 节补参数 |
| `[scale] valid=True` 但 inlier 很低 | 高度填错 / 画面没地面；换片段或重测高度 |
| `Manifest not found` | 在 `$PROJ` 下启动训练，并重跑第 7 步 |
| 训练 OOM（16 GB） | 降 `backbone_frame_chunk_size`、降 `stage2.seq_len_end`，或开 `use_compiled_flex_attention` |
| 只有 `latest.pt`、没有 `best.pt` | 没跑到验证步或被中断；先跑满 2000 步 |
| 1 段视频训练后效果差 | 正常；至少补到 3~5 段，且采集时拍到地面、不变焦 |
| 磁盘不够 | 先 `python scripts/ops/deploy/clean.py` 看占用；只删 `--outputs --logs --yes`，**不要随手 `--all`** |
| 轨迹方向相反 / 越走越远 | 教师存的是 w2c；`convert_v2_npz.py` 加 `--pose-convention w2c` 重转 |
| `doctor.py` 报 `teacher repo not found`，但 `$TEACHER` 明明存在 | `doctor.py` 固定查 `$PROJ/../lingbot-map-v2`，教师必须与项目同级 |
| manifest 里混进了冒烟 / TUM shard | `data/processed/` 只放训练 shard，清掉后重建 manifest |
| `best.pt` 时间戳一直不变 | 续训没超过历史最优，属正常；看日志 `[val] ... best=` |
| 手机竖拍视频轨迹整体歪斜 | 确认 `camera_calib.yaml` 的 width/height 是**实际帧尺寸**，且全程没横竖切换 |

---

## 14. 交接检查清单

- [ ] `doctor.py` 显示 `0 blocker(s)`，`ffmpeg -version` 正常
- [ ] 每个视频一个唯一 seq，帧目录 ≥ 8 帧（建议 100~300）
- [ ] 每段 shard 的 `[scale]` 结论已记录（valid / inlier）
- [ ] `data/processed/*.npz` 字段齐全
- [ ] `train_manifest.json` / `val_manifest.json` 与 shard 同目录
- [ ] `configs/train_distill.yaml` 里 `lambda_token_distill: 0`
- [ ] `outputs/gct_small_vo_v1/stage1/best.pt` 存在
- [ ] 下一步：看 `09_flowC_single_video_to_odometry.md` 用 `best.pt` 跑里程计

---

## 15. 合规提醒（交付前必读）

- 学生主干 DINOv2-ViT-S/14 使用 **Apache-2.0** 权重，可支撑商用研发；
- 教师 **LingBot-Map 2.0 的代码与权重均为 CC BY-NC 4.0（非商用）**；
- 因此**由 2.0 伪标签蒸馏出的学生权重不能直接作为商用版本交付**；
- 需要商用：改用等价合法 teacher，或自采 + 公开合法数据重训后再交付。
