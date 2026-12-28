# 09 · 路线 C：给一个视频，输出「每帧里程计数据」

> **先选路径**：
> - **最终交付（不过教师，推荐）**：`video_to_odometry.py --source images`，只跑学生模型；输出在 `outputs/odom/<seq>/`，图叫 `model_odometry.png`，没有 ATE/`verdict`。
> - **诊断/验收（过教师）**：`auto_odometry.py`，先生成教师伪 GT 再推理；输出在 `outputs/odom_teacher/<seq>/`，唯一对比图叫 `teacher_vs_model.png`，有 `verdict`。
> - **Web 推理与对比服务（推荐在线测试）**：`http://192.168.1.101:8765/`（`scripts/ops/deploy/relvo_server.py`），上传视频时自动解析 QuickTime 35mm 等效焦距填入 `(fx, fy, cx, cy)`；默认勾选 **同时出教师模型对比图 (`LingBot-Map 2.0`)**，取消勾选则仅跑 `RelVO-E2E`（`--model-config configs/model_relvo_e2e.yaml --train-config configs/train_relvo_a100.yaml --ckpt weights/relvo_step30000_infer.pt`）。
>   - 启动/管理：`./scripts/ops/deploy/start_relvo_server.sh [start|restart|stop|status|logs]`（使用宿主机 `/home/miji001/Program/lingbot/envs/lingbot-map2`，无需额外安装，并配置 `CUDA_HOME` / `FLASHINFER_WORKSPACE_BASE`）。
>   - 未填「已知路程」时，对比图按第 0 帧起点 + 最优尺度因子对齐（`scale-only at frame 0`），并在标题报告 `Sim(3) RMSE` 与 `RPE_rot`；填了「已知路程」则按严格米制 `SE(3)` 原点对齐。
>   - 输出单张 **Top View X-Z 水平俯视轨迹图**（从上往下看，`X` 向右、`Z` 向前；蓝实线模型，橙虚线教师，绿圆点起点，方块终点），与仓库 `plot_trajectory.py` 风格一致（完整三维 `Y` 高度仍保存在 `.npz` / `.csv` 中）。
>   - 视频上传上限为 `1 GB`；最近推理记录支持滚动与页内弹窗预览 PNG。
>
> 本文 §3~§9 主要讲教师诊断路径；纯推理见 §2.1。
> 交付数据：`outputs/odom/<seq>/trajectory.npz / .csv / .tum`（纯模型）；
> 教师诊断数据：`outputs/odom_teacher/<seq>/trajectory.*` + `teacher_vs_model.png`。

> **验收口径**：只有教师诊断路径（有伪 GT）才有 `trajectory_summary.json → verdict`。
> 纯推理没有 GT，**没有 `verdict` 是正常的**；要验收再用教师路径跑一遍。

> **路径约定（每个新终端先执行一次）**：
>
```bash
export PROJ=/home/miji001/Program/lingbot_mono_vo
cd $PROJ
echo "PROJ=$PROJ"
```

---

## 0. 你会得到什么

| 文件 | 内容 |
|---|---|
| `trajectory.npz` | `pose_c2w_metric [N,4,4]`（每帧相机→世界位姿）+ `timestamps` |
| `trajectory.csv` | 每帧一行：`frame,t,x,y,z,qx,qy,qz,qw,speed_mps`，Excel 可直接看 |
| `trajectory.tum` | `evo` 等工具可用 |
| `model_odometry.png` | 纯模型/交付路径（`video_to_odometry.py`）：俯视 X-Z（第 0 帧对齐）；无 GT 时一条蓝色 `odometry`，用 `--source shard/auto` 时有橙色虚线 GT |
| `teacher_vs_model.png` / `.json` | 教师诊断路径（`auto_odometry.py`）的唯一对比图/指标（同一次运行生成）：蓝色 `model` + 橙色虚线 `teacher pseudo-GT`；指标与 `trajectory_summary.json → se3_metric` 一致 |
| `stitch_report.json` | 教师路径 ≥2 段时才有；纯推理不会生成 |

> 教师诊断路径默认写到 `outputs/odom_teacher/<seq>/`（纯模型交付在 `outputs/odom/<seq>/`），两者不互相覆盖、也不再各写一份同名 `trajectory.png`。
> **教师路径单段（≤1024 帧）没有 `stitched` 是正常的**：没有接缝就不需要拼接。
> 此时 `outputs/odom_teacher/<seq>/trajectory.*` 是 `outputs/odom_teacher/<seq>_p1/trajectory.*` 的拷贝。
> 想看分段图，要么视频 >1024 帧自动切成 ≥2 段，要么手动 `stitch_trajectories.py --plot`（写 `trajectory.png`）。
> 纯推理（§2.1）不切段，直接输出 `outputs/odom/<seq>/trajectory.*`。

> 长视频自动切段、自动逐段推理、自动拼接；**最终永远是一条轨迹**。
>
> 但“拼出来”不等于“拼对了”：每个接缝都会带来一次独立米制尺度与一次记忆重置。
> 能用整段（§3.2）就优先整段；分段只是显卡不稳定/超长视频的兜底（§4.2）。

---

## 1. 准备（权重 / 环境 / 相机）

### 1.1 训练好的权重

```bash
cd $PROJ
ls -lh outputs/gct_small_vo_v1/stage1/best.pt
```

### 1.2 项目环境（教师路径另需 conda）

```bash
cd $PROJ
source .venv/bin/activate
python -c "import torch, cv2, numpy; print('ok')"
python scripts/ops/check/gpu_guard.py; echo "exit=$?"     # 0=正常，2=掉卡，3=过热/显存被占
```

纯推理（§2.1）只需要这个 venv。教师诊断路径（§3）另用 conda 环境 `lingbot-map2`（`--conda-env` 指定，不用手动切换）。

### 1.3 相机参数（新相机必改）

`configs/camera_calib.yaml` 至少改这几项：

```yaml
camera:
  width: 1280          # 抽帧后 jpg 的实际宽度
  height: 720         # 实际高度
  fx: 615.0           # 棋盘格标定；没有就按 HFOV 估算
  fy: 615.0
  cx: 640.0            # = width / 2
  cy: 360.0            # = height / 2
  nominal_height_m: 1.46
```

> `fx` 估算：$f_x \approx W / (2\tan(\mathrm{HFOV}/2))$，iPhone 主摄 HFOV≈69°。
> **手持手机拍摄没有机器人底盘**，把 `T_base_cam` 整段注释掉，也不要加 `--t-base-cam`。
> 同一份 yaml 的 `camera.nominal_height_m` 与 `runtime.ground_scale_lock.enabled` 也是 `video_to_odometry` / `auto_odometry` 共用的默认尺度配置；两条流程读同一份 yaml，避免两张图的模型轨迹配置不一致。

---

## 2. 放视频

```bash
mkdir -p ~/Program/lingbot_mono_vo/data/videos
scp seq_0002.mp4 miji001@<服务器IP>:~/Program/lingbot_mono_vo/data/videos/
```

> 文件名只用英文 / 数字 / 下划线；输出目录名就来自它。

### 2.1 最终推理：不过教师（交付用）

> 前提：§1.1 已有 `best.pt`、§1.3 相机参数已对齐、视频已放到 `data/videos/`（或直接传完整路径）；还没有权重先按 [08](08_flowB_own_videos_to_training.md) 训练。

```bash
python scripts/test/odometry/video_to_odometry.py data/videos/seq_0002.mp4 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --source images --fps 10 --nominal-height 1.46
```

- `--source images`：视频抽帧 + 学生模型；**不跑教师、不生成 shard**；批量时第一个参数传 `data/videos`，加 `--out-root outputs/odom/videos`。
- 只需要 `configs/camera_calib.yaml` 与项目 venv；**不需要** `lingbot-map2`。
- 产物（`outputs/odom/<seq>/`）：`trajectory.{npz,csv,tum}`、`trajectory_summary.json`、`model_odometry.png`；没有 `se3_metric`、`verdict`、`stitch_report.json`。
- **模型轨迹与教师线一致**：两条流程的模型输入统一为**原始帧 + `configs/camera_calib.yaml`**；教师 shard 只通过 `--gt-shard` 提供伪 GT/指标，不再作为模型输入。同一视频、同一权重、同一内参、同一 `ground-scale-lock / nominal-height / scale-factor`、且单段整跑时，`model_odometry.png` 的模型曲线与 `teacher_vs_model.png` 里的 model 曲线是**同一条轨迹**（米数一致）。
- **尺度默认值单一来源**：`configs/camera_calib.yaml` 的 `runtime.ground_scale_lock.enabled`（当前 true）+ `camera.nominal_height_m`；两个入口都读同一份 yaml。`--nominal-height`、`--ground-scale-lock`、`--no-ground-scale-lock` 可显式覆盖（两边要一致）。因此 `--source images` 默认也会做 ground-scale-lock；不想要就显式加 `--no-ground-scale-lock`。
- `--source auto`（默认）：已有 `data/processed/<seq>.npz` 时，模型仍用原始帧+calib，shard 只作为 `--gt-shard`（图上有 GT 线 + ATE，**不会现场跑教师**）；没有 shard 时只画模型线。只有裸 shard 序列（无视频/帧目录）才退回 shard 图像/内参作模型输入。
- `--source shard`：强制把 shard 里的教师画布图像/逐帧内参作为模型输入（训练域评测），与部署输入（原始帧+calib）可能不同；想复现交付模型轨迹不要用它。
- **校准提醒**：`camera_calib.yaml` 当前 fx/fy 仍只是示例占位（`fx=615`），最终交付精度必须换成实测标定。校准误差会同时影响两张图的模型轨迹形状，但不会让两张图的模型线彼此不一致。
- 没有 GT 就没法自动验证米制尺度；要验收用 §3 教师路径，或量一段已知距离抽检。

---

## 3. 教师诊断路径（需要伪 GT / verdict）

> 只是最终交付 → 用 §2.1 的 `video_to_odometry.py --source images`，不要跑本节。

```bash
cd $PROJ && source .venv/bin/activate

# ① 干跑：只打印将执行的命令，不花 GPU 时间
python scripts/test/odometry/auto_odometry.py seq_0002 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --conda-env lingbot-map2 --nominal-height 1.46 --dry-run

# ② 真跑
python scripts/test/odometry/auto_odometry.py seq_0002 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --conda-env lingbot-map2 --nominal-height 1.46
```

也可以直接传视频路径：

```bash
python scripts/test/odometry/auto_odometry.py data/videos/seq_0002.mp4 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --conda-env lingbot-map2 --nominal-height 1.46
```

### 日志长什么样

```text
# N <= 1024：只有 1 段，直接出 trajectory.*，不会出现 stitch 行
[plan] seq_0002: 1 段 -> seq_0002_p1
    [gt] seq_0002_p1: 838 帧 -> 285 persistent (interval=3, policy=Uniform320)
    $ python scripts/dataset/teacher/run_teacher.py --seq seq_0002_p1 ...
    $ python scripts/test/odometry/run_odometry.py --shard data/processed/seq_0002_p1.npz ...

# N > 1024：按 1024 帧切，重叠 60，才会拼接
[plan] seq_0002: 2 段 -> seq_0002_p1, seq_0002_p2
    [gt] seq_0002_p1: 1024 帧 -> 262 persistent (interval=4, policy=Uniform320)
    [gt] seq_0002_p2: 536 帧 -> 272 persistent (interval=2, policy=Uniform320)
    $ python scripts/dataset/teacher/stitch_trajectories.py --overlap 60 ...
[stitch] 2 段 -> 1500 帧, path 12.345 m
  p1->p2: scale=1.0021 trans_rmse=0.0132 m rot=0.412 deg  [robust]
[verdict] PASS（接缝与长度比均在验收线内）
[out] outputs/odom_teacher/seq_0002/trajectory.npz
```

### 3.1 中断了怎么继续（`--skip-teacher`）

直接重跑，加 `--skip-teacher`：已有 `data/processed/<seq>_pN.npz` 的段会**跳过教师和转换**，
只对剩下的段继续跑，最后照常推理 + 拼接。

```bash
cd $PROJ && source .venv/bin/activate

# 先看哪些段已经完成
ls data/processed/seq_0002_p*.npz

# 中断后继续（完整命令）
python scripts/test/odometry/auto_odometry.py seq_0002 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --conda-env lingbot-map2 --nominal-height 1.46 \
  --skip-teacher
```

> `--skip-teacher` 只看 `data/processed/<seq>_pN.npz` 是否存在。
> 如果某段教师跑到一半、**shard 还没生成**，重跑加 `--skip-teacher` 即可：
> 已有 shard 的段跳过，该段残留的教师输出目录会被自动覆盖，不会重跑已完成段。
> 不加 `--skip-teacher` 则所有段都会重跑教师（已有教师输出目录自动 `--overwrite`）。
>
> ```bash
> python scripts/test/odometry/auto_odometry.py seq_0002 \
>   --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
>   --conda-env lingbot-map2 --nominal-height 1.46 --skip-teacher
> ```

### 3.2 不分段：整段一次推理（默认推荐，`--whole`）

**优先用这一节。** 教师每次推理有 1024 个持久帧的容量，绝大多数 30~100 秒视频（≤1024 帧）
可以一条流跑完：**0 个接缝、一次米制标定**，精度上限最高。教师侧保持**官方 Uniform320**
关键帧策略（`infer.py` 默认 `interval=ceil(N/320)`，见 `benchmark/README.md`）；N ≤ 320 时
interval 自然为 1，等价全帧持久。

> **不要手动把 interval 改成 1 来“全帧持久”**：实测同一条视频会得到**不同的教师伪 GT**
> （这次右图 GT 线看起来更差就是这么来的）。要做这个对比，用 §7 的 A/B 参数显式跑。

```bash
cd $PROJ && source .venv/bin/activate

# 先干跑（会打印教师的持久帧计划）
python scripts/test/odometry/auto_odometry.py seq_0002 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --conda-env lingbot-map2 --nominal-height 1.46 \
  --whole --dry-run

# 真跑：整段抽帧 -> 教师一次跑完 -> shard -> 推理（不拼接）
python scripts/test/odometry/auto_odometry.py seq_0002 \
  --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
  --conda-env lingbot-map2 --nominal-height 1.46 \
  --whole
```

它会把帧直接抽到 `data/frames/seq_0002/`（不生成 `_p1..`），教师一次处理整段，
最终输出在 `outputs/odom_teacher/seq_0002/`（与纯模型的 `outputs/odom/` 分开）：
`trajectory.{npz,csv,tum}`、`trajectory_summary.json`，以及结束时用**同一次运行**的
`trajectory.npz` + shard 生成的唯一对比图 `teacher_vs_model.png` / 指标 `teacher_vs_model.json`
（第 0 帧对齐；指标 = `trajectory_summary.json → se3_metric`）。

> **唯一代价**：`infer.py` 不支持续跑，掉卡/重启要整段重来（838 帧约 40~90 分钟）。
> 显卡稳定就用它；只有确认显卡会掉、需要把重跑代价限制在一段时，才退回 §4 的分段。
> 显存不是理由：教师 KV 是固定页池（约 4.6 GB），与总帧数无关。
>
> 之前已经切过分片也没关系：`--whole` 会忽略 `seq_0002_p1..`，并自动把
> `_seq_0002_full` 恢复成 `seq_0002`；两者都没有时会重新抽帧。
> 旧分片目录、`data/processed/seq_0002_p*.npz`、`$TEACHER/outputs/seq_0002_p*` 可手动删除。
> 如果整段 shard `data/processed/seq_0002.npz` 已存在、只想重跑推理，再加 `--skip-teacher`。
>
> 如果上次教师跑到一半失败，`$TEACHER/outputs/seq_0002` 会残留：脚本检测到「教师输出存在、
> shard 未生成」会**自动覆盖**；也可手动删除后重跑：
>
> ```bash
> rm -rf ~/Program/lingbot-map-v2/outputs/seq_0002
> ```

---

## 4. 它自动做了什么

### 4.1 默认：不分段（0 接缝）

```text
视频
 │ ① 抽帧（≤1024 帧直接整段）
 ▼
data/frames/seq_0002/
 │ ② 教师一条流跑完（官方 Uniform320 关键帧预算）
 ▼
~/Program/lingbot-map-v2/outputs/seq_0002/
 │ ③ 转 shard（一次米制标定）
 ▼
data/processed/seq_0002.npz
 │ ④ 学生连续流式推理（KV 不重置）
 ▼
outputs/odom_teacher/seq_0002/trajectory.{npz,csv,tum}
 │ ⑤ 唯一对比图（同源 trajectory + shard，第 0 帧对齐）
 ▼
outputs/odom_teacher/seq_0002/teacher_vs_model.{png,json}
```

### 4.2 只有这些情况才分段

| 触发条件 | 做法 |
|---|---|
| 视频 > 1024 帧，显卡稳定 | `--whole` 一条流；教师仍是 Uniform320（持久帧≈328，容量够） |
| 视频 > 1024 帧，需要断点续跑 | 按 1024 帧/段切，重叠 ≥60 |
| 显卡会掉卡，无法承受整段重跑 | 按 1024 帧/段切（不是 300），重叠 ≥60 |

```text
视频
 │ ① 抽帧即分段（每段 ≤1024 帧，段间重叠 ≥60 帧）
 ▼
data/frames/seq_0002_p1/p2/…
 │ ② 逐段教师推理（掉卡只影响一段，可 --skip-teacher 续跑）
 ▼
~/Program/lingbot-map-v2/outputs/seq_0002_p1 …
 │ ③ 逐段转 shard（米制标定）
 ▼
data/processed/seq_0002_p1.npz …
 │ ④ 逐段推理（每段输出双线 + se3_metric）
 ▼
outputs/odom_teacher/seq_0002_p1/trajectory.npz …
 │ ⑤ 重叠帧鲁棒 Sim(3) 拼接（姿态均值 + 中位尺度 + 限幅 + 门禁）
 ▼
outputs/odom_teacher/seq_0002/trajectory.npz   ← 最终一条轨迹（另写合并 GT：trajectory_gt.npz）
 │ ⑥ 唯一对比图（同源 trajectory + trajectory_gt）
 ▼
outputs/odom_teacher/seq_0002/teacher_vs_model.{png,json}
```

**为什么默认不再是 300 帧**：

| 事实 | 说明 |
|---|---|
| 教师 KV 是固定页池 | `patch_pages=min(scale+window,capacity)+1`≈73 页，显存与总帧数无关 |
| 真正的上限是持久帧容量 | `max_frames` 默认 1024；超过会报 `committed temporal capacity reached` |
| 接缝不是免费的 | 每个接缝 = 一次独立米制尺度 + 一次姿态/记忆重置 + 一次 Sim(3) 估计 |
| 300 帧/8 帧重叠太弱 | 0.8 秒位移估尺度、几乎共线；旧版曾把 p2/p3 缩成 0.006 倍 |
| 不要手动 interval=1 | 教师关键帧策略一变，伪 GT 就变，同一条视频的 GT 前后不可比（这次右图更差） |

> 段长默认 1024 帧、重叠默认 60 帧（6 秒 @10 fps）。拼接只保证接缝连续，
> 段内漂移仍然存在；能用 §3.2 的整段模式就不要分段。

---

## 5. 每帧数据怎么读

```bash
python - <<'PY'
import numpy as np
z = np.load("outputs/odom_teacher/seq_0002/trajectory.npz")
print("keys:", z.files)
T = z["pose_c2w_metric"]
ts = z["timestamps"]
print("frames:", T.shape[0])
print("first pose:\n", T[0])
print("last xyz:", T[-1, :3, 3])
print("path_length_m:", float(z["path_length_m"]))
PY
```

坐标约定：相机系 OpenCV（X 右、Y 下、Z 前）；世界原点 = 第一帧；时间是相对秒。

---

## 6. 结果好不好怎么判断（仅教师诊断路径）

> 纯推理没有 GT，跳过本节；要验收就按 §3 跑一遍教师路径。

### 每段（有教师伪真值 → 双线 + 指标）

```bash
python - <<'PY'
import json
from pathlib import Path
for p in sorted(Path("outputs/odom_teacher").glob("seq_0002_p*/trajectory_summary.json")):
    d = json.load(open(p))
    print(p.parent.name, d.get("verdict"), d.get("se3_metric"))
PY
```

| 指标 | 合格线 |
|---|---|
| `scale_error_pct` | < 5 % |
| `ate_se3_m / gt_length_m` | < 5 % |
| `rpe_rot_deg` | < 0.5° |
| `verdict.status` | `PASS`（新增：三项任一不过就是 `FAIL`） |
| `verdict.length_ratio` | 0.5 ~ 2.0；< 0.5 典型是**权重没训够/跨域**，轨迹缩成一团 |

> **拼接前必须先过这一关**：任何一段 `FAIL`，拼接结果都不算数。
> 拼接只能把段摆到正确位置，补不出模型没预测出来的运动。

> **轨迹不对时按这个顺序查（不要先怪拼接）**：
>
> 1. `trajectory_summary.json` 的 `verdict`：`length_ratio` < 0.5 或 `scale_error_pct` 很大 → 上游模型/标定；
> 2. `run_odometry` 启动时打印的 `[ckpt] step=...`：2000 步是冒烟权重，不能验收；
> 3. 同一权重在带真值的 shard（TartanGround/TUM）上跑一遍：跨域差距大就是训练数据问题；
> 4. `convert_v2_npz` 日志 `[scale] valid=True` 且 inlier > 0.5，`--nominal-height` 与实测一致；
> 5. 以上都过，才去看 `stitch_report.json` 的接缝。

同一视频两次 GT 线不一致时，先看 shard 里的教师策略（旧 shard 没有这个字段）：

```bash
python - <<'PY'
import json, glob, numpy as np
for p in sorted(glob.glob("data/processed/seq_0002*.npz")):
    d = np.load(p, allow_pickle=False)
    meta = json.loads(str(d["teacher_meta_json"].item())) if "teacher_meta_json" in d.files else None
    print(p, meta)
PY
```

`policy=Uniform320` 才是官方基准；`policy=fixed_interval` 是实验性 dense（会改变伪 GT）。
`run_odometry` 启动时也会打印 `[gt] teacher policy=... interval=...`。

训练数据体检（判断“模型没学会”还是“数据本身缺东西”）：

```bash
python - <<'PY'
import numpy as np, glob
for p in sorted(glob.glob("data/processed/*.npz")):
    d = np.load(p)
    T = d["pose_c2w_metric"].astype(np.float64)
    c = T[:, :3, 3]
    R = T[:, :3, :3]
    rel = np.einsum("nij,njk->nik", R[:-1].transpose(0, 2, 1), R[1:])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    conf = d["depth_conf"]
    print(p.name,
          "frames", len(T),
          "path", round(float(np.linalg.norm(np.diff(c, axis=0), axis=-1).sum()), 2),
          "rot_sum_deg", round(float(ang.sum()), 1),
          "scale_valid", bool(np.asarray(d["scale_valid"]).item()),
          "conf>1.5", round(float((conf > 1.5).mean()), 2))
PY
```

- `rot_sum_deg` 很小（几度）→ 训练集几乎没有转向/闭环，模型学不到“转弯”；
- `scale_valid=False` 比例高 → 米制尺度没学到，只能学相对几何；
- `conf>1.5` 很低 → 教师深度不可信，监督信号差；
- 再对照 `train_manifest.json` / `val_manifest.json`，确认 val 是不同场景。

### 拼接结果（仅多段；无 GT）

> 单段不会生成这个文件，也不会画 `stitched`；直接看上面的 `odometry` 与 `verdict` 即可。

看 `stitch_report.json`：

| 字段 | 合格线 |
|---|---|
| `joints[].method` | 应为 `robust`；出现 `rigid(...)` 说明该接缝重叠帧不可靠，已回退 |
| `joints[].trans_rmse_m` | < 0.05 m |
| `joints[].rot_deg` | < 1° |
| `joints[].scale` | 0.8 ~ 1.25（超出说明某段米制标定有问题） |
| `joints[].gt_scale` | 教师 GT 在接缝处的尺度比；与 `scale` 差很多说明预测尺度在漂 |
| `joints[].spread_src_m` / `spread_dst_m` | 两段在重叠区的运动跨度；≈ 0 表示几乎没有位移，尺度不可观 |
| `path_length_ratio` | 0.5 ~ 2.0；预测/教师轨迹长度比（有 `--gt-inputs` 时） |
| `path_length_m` | 与实际路程相对误差 < 5 % |

> 以上任一不满足，`stitch_trajectories.py` 会打印 `[verdict] FAIL` 并返回退出码 2；
> 只想先看产物可加 `--allow-degraded`，但产物不得当作验收结果。

最终看 `outputs/odom_teacher/<seq>/teacher_vs_model.png`（`auto_odometry` 自动生成，同一次运行的
`trajectory.npz` + 合并 GT；蓝色=模型，橙色虚线=教师伪 GT）。手动跑
`stitch_trajectories.py ... --plot` 时会另写 `trajectory.png`（含 `segments (aligned)` 浅灰线，
用于看段内漂移；与 `teacher_vs_model.png` 同一配色约定）。

> 只有传了 `--gt-inputs`（或由 `auto_odometry` 自动带上 shard）才会画 GT；GT 只是参考，不是真实传感器真值。

> 旋转用姿态均值、尺度用两两距离比的中位数、越界（超出 1/2~2 倍）则回退刚性对齐，
> 并在 `method` 字段标记；`auto_odometry` 还会自动跳过每段开头的冷启动帧。
> **教师 GT 始终用满重叠帧对齐**（GT 没有冷启动飞点）：旧版对 GT 也套 `--align-skip`，
> 8 帧重叠只剩 4 个近共线点，尺度容易退回 1，表现为右图 GT 在某些接缝处错位。

### 只重拼、不重跑 GPU

拼接是纯 CPU 后处理，**旧版 300 帧切分**产生的三段轨迹可以直接重拼（新版默认 1024 帧切，段名按实际改）：

```bash
cd $PROJ
python scripts/dataset/teacher/stitch_trajectories.py \
  --inputs outputs/odom_teacher/seq_0002_p1/trajectory.npz \
           outputs/odom_teacher/seq_0002_p2/trajectory.npz \
           outputs/odom_teacher/seq_0002_p3/trajectory.npz \
  --gt-inputs data/processed/seq_0002_p1.npz \
              data/processed/seq_0002_p2.npz \
              data/processed/seq_0002_p3.npz \
  --overlap 60 --align-skip 4 --fps 10 \
  --out outputs/odom_teacher/seq_0002 --prefix trajectory --plot
```

> `--overlap` 必须等于当初切段用的值（新默认 60；若你当初用的是旧版 300/8，改成 8）。
> `--gt-inputs` 是每段 shard 落盘路径（若已按上面的建议移到 `data/infer/`，就把路径改成那里）；
> 不传就只画 `stitched` + `segments`。重拼后先看终端打印的 `[warn] ... 重叠帧不可靠`
> 与 `stitch_report.json` 的 `method` 字段。

---

## 7. 参数表（教师路径 `auto_odometry.py`）

> 纯推理用 `python scripts/test/odometry/video_to_odometry.py --help`；常用 `--source images|auto|shard`、`--fps`、`--calib`、`--mode`。

| 参数 | 默认 | 作用 |
|---|---|---|
| `inputs` | 必填 | 视频路径，或 `data/videos` 下的序列名 |
| `--ckpt` | 必填 | 训练权重 |
| `--conda-env` | `lingbot-map2` | 教师 conda 环境 |
| `--nominal-height` | 1.46 | 镜头离地高度（米） |
| `--fps` | 10 | 抽帧率 = 时间戳帧率 |
| `--segment-frames` | 1024 | 每段最多帧数（等于教师持久容量，不要超过） |
| `--segment-overlap` | 自动 | 新切段默认 60；已有分段按帧内容自动识别（旧 300/8 会识别为 8） |
| `--align-skip` | 自动 `min(4, overlap-3)` | 只对预测轨迹跳过每段开头冷启动帧；GT 始终用满重叠帧 |
| `--whole` | 推荐 | 不分段，教师一条流跑完（关键帧仍按官方 Uniform320） |
| `--teacher-keyframe-interval` | 官方 Uniform320 | 仅 A/B：覆盖教师关键帧间隔；改 1 会改变伪 GT |
| `--teacher-max-frames` | checkpoint 容量 | 仅 A/B：覆盖教师持久帧容量，一般不需要 |
| `--t-base-cam` | 关 | 额外输出 `base_link` 系轨迹（需要 `T_base_cam`） |
| `--skip-teacher` | 关 | 已有 shard 的段跳过教师，断点续跑 |
| `--out-root` | `outputs/odom_teacher` | 教师诊断输出根目录（与纯模型交付的 `outputs/odom` 分开） |
| `--overwrite` | 关 | 重抽帧 / 重跑教师 |
| `--no-stitch` | 关 | 多段时不拼接（只看每段结果） |
| `--allow-degraded` | 关 | 拼接门禁失败仍出产物（只用于诊断） |
| `--dry-run` | 关 | 只打印将执行的命令 |

> 视频很短（≤1024 帧）时只会产生 1 段，脚本会自动跳过拼接，直接把结果复制到
> `outputs/odom_teacher/<seq>/trajectory.*`；整条流程只生成一张对比图 `teacher_vs_model.png`。

---

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `GPU 自检失败` / `CUDA unknown error` | 关机断电 30 秒冷启动，再 `python scripts/ops/check/gpu_guard.py` 确认退出码 0 |
| `找不到视频` | 放到 `data/videos/<seq>.mp4`，或直接传完整路径 |
| `输出目录已存在`（教师） | 未加 `--skip-teacher` 时 `auto_odometry` 会自动加 `--overwrite` 重跑教师；只想复用旧 shard 就加 `--skip-teacher`。也可手动 `rm -rf $TEACHER/outputs/<seq>_p*` |
| 教师跑到一半中断了 | 重跑同一命令加 `--skip-teacher`，已有 shard 的段会跳过；完整命令见 §3.1 |
| 段边界会不会断 | 默认不分段（0 接缝）。必须分段时用 60 帧重叠 + 鲁棒 Sim(3)；接缝不达标会 `[verdict] FAIL`，不再静默回退 |
| `stitch_report` 里 `scale` 是 0.00x / `rot` 90°+ | 旧版病态拟合（8 帧几乎共线或冷启动帧飞走）；更新代码后重拼即可，不用重跑 GPU，见 §6「只重拼」 |
| 要不要手动切段 | 不用；≤1024 帧默认整段。超长/掉卡才按 1024 帧切 |
| 就想教师一次跑完 800+ 帧 | `--whole`（整段一条流，教师仍用官方 Uniform320）；这是默认推荐，见 §3.2 |
| 拼接后为什么没有 `se3_metric` | 拼接结果没有 GT；每段目录里才有 |
| 教师路径为什么只有一张 `teacher_vs_model.png`，没有 `trajectory.png` | 教师诊断路径只生成唯一对比图（模型 vs 教师伪 GT，含合并 GT）；纯模型交付路径才是 `outputs/odom/<seq>/model_odometry.png`。手动 `stitch_trajectories.py --plot` 仍可看 `segments` 分段图 |
| 轨迹尺度明显不对 | 检查 `camera_calib.yaml` 的 `fx/fy` 和 `--nominal-height` |
| 整条轨迹在几米内反复绕圈（速度 > 3 m/s） | 模型本身在漂，不是拼接；先看每段 `trajectory_summary.json` 的 `se3_metric`，或确认 `best.pt` 不是 2000 步的冒烟权重 |
| 预测轨迹只有 GT 的 10~30%、缩在原点附近 | 这是上游模型问题（`verdict.length_ratio` < 0.5），不是拼接；确认 ckpt 步数（2000 步冒烟权重不能验收）、训练域与相机是否匹配 |
| 右侧拼图的教师 GT 在接缝处错位 | 旧版 GT 也套了 `--align-skip`，只剩 4 帧近共线点估尺度；新版 GT 用满重叠帧，更新后只重拼（§6）即可 |
| 同一视频两次 GT 线不一样 | 两次 shard 的教师关键帧策略不同（Uniform320 vs 旧 300/8 vs dense interval=1）。用 §6 的 snippet 看 `teacher_meta_json`；确认后删除旧 shard 重跑，**不要加 `--skip-teacher`** |
| 只出模型（`--source images`）和教师线的模型长度/形状不一致 | 旧版两条路径模型输入/配置不同（`images` 用 calib、默认不锁尺度；教师线用 shard 图像/教师内参 + 锁尺度）。现版本两条流程的模型输入已统一为**原始帧+calib**，`ground-scale-lock/nominal-height` 共用 `camera_calib.yaml` 默认值（CLI 显式覆盖需保持一致）；教师 shard 只作为 `--gt-shard`。同一视频/权重/内参/配置且单段整跑时模型轨迹应一致。先两条命令都重跑（`auto_odometry` 可加 `--skip-teacher` 复用 shard 只重算模型）；再对照两边 `trajectory_summary.json` 的 `input_mode / intrinsics_source / ground_scale_lock / ground_scale_nominal_height_m / scale_factor / calib_sha256_16 / effective_scale`。仍不同优先查：是否一边用了 `--source shard`（训练域输入）、`--whole`/分段不同、`--fps`/帧目录不同、`--nominal-height`/`--ground-scale-lock`/`--scale-factor` 不同 |
| `trajectory.png` / `teacher_vs_model.*` 像旧数据 | 旧版两个命令都写 `outputs/odom/` 且 `teacher_vs_model.*` 是单独手动生成的，重跑后可能残留旧文件。新版：纯模型在 `outputs/odom/`（`model_odometry.png`），教师线在 `outputs/odom_teacher/`（唯一 `teacher_vs_model.png`），同次运行自动刷新；重跑 `auto_odometry`（复用 shard 加 `--skip-teacher`，要重跑教师则不加）即可 |
| 改了默认但结果没变 | `--skip-teacher` 会直接复用旧 shard；要重新生成就删掉 `data/processed/<seq>*.npz` 后重跑 |
| `[verdict] FAIL` + 退出码 2 | 按提示修接缝或先修模型；只想看产物加 `--allow-degraded`（不算验收通过） |
| 每段 `se3_metric`：`scale_error_pct` > 100%、`pred_len` 是 `gt_len` 的 2~3 倍 | 模型没训够（如 4000/40000 步）；拼接只能摆位置，救不了段内形状，先把 stage1 训到收敛再看轨迹 |
| 担心推理用的 shard 混进训练集 | `auto_odometry ... --shard-dir data/infer`（默认写 `data/processed`）；训练清单只指向 `data/processed` |
| 速度差整数倍 | `--fps` 与实际抽帧率不一致；用同一 `--fps` 重跑 |
| 同一视频多次跑模型结果会不会变 | 相同命令/权重/config/输入帧/设备/软件栈时：推理 `eval()` 无 dropout、随机初始化固定 seed、ground RANSAC 固定 seed=42，结果应可复现（跨 GPU/驱动/PyTorch/compile 版本可能只有浮点末位差异，长序列流式会略放大；与图样式变化无关，应以 `trajectory.npz` / `se3_metric` 为准）。会变的情况：换 ckpt/config、改变 `--source`（`--source shard` 用训练域 shard 输入）、`--ground-scale-lock`/`--nominal-height`/`--scale-factor`、`--mode/--window/--stride`、`--fps` 或重抽帧、`--whole`/分段/重叠、设备不同；`auto_odometry` 不加 `--skip-teacher` 会重跑教师并覆盖 shard。对比 `trajectory_summary.json` 的 ckpt/config hash、`calib_sha256_16`、`input_mode/intrinsics_source/ground_scale_lock/ground_scale_nominal_height_m/scale_factor/effective_scale` 可快速定位差异来源 |
| 想换输出名 | 重命名视频文件即可（输出目录来自文件名） |

---

## 9. 交付时保留什么

```text
# 纯模型交付（video_to_odometry.py --source images）
outputs/odom/<seq>/trajectory.npz
outputs/odom/<seq>/trajectory.csv
outputs/odom/<seq>/trajectory.tum
outputs/odom/<seq>/trajectory_summary.json
outputs/odom/<seq>/model_odometry.png

# 教师诊断（auto_odometry.py）
outputs/odom_teacher/<seq>/trajectory.npz
outputs/odom_teacher/<seq>/trajectory.csv
outputs/odom_teacher/<seq>/trajectory.tum
outputs/odom_teacher/<seq>/trajectory_summary.json   # 单段时
outputs/odom_teacher/<seq>/teacher_vs_model.png       # 唯一对比图
outputs/odom_teacher/<seq>/teacher_vs_model.json      # 指标与 trajectory_summary → se3_metric 同口径
outputs/odom_teacher/<seq>/stitch_report.json         # 多段时
outputs/odom_teacher/<seq>_p*/                        # 每段明细与 summary
```

> 纯推理（§2.1）交付只需要 `outputs/odom/<seq>/` 下的 `trajectory.npz/.csv/.tum` + `trajectory_summary.json` + `model_odometry.png`；没有 `stitch_report.json`。

交接时把「视频 → 权重 → 轨迹」一起记录；`trajectory_summary.json` 里有 `ckpt_sha256_16` 可追溯。
教师路径多段时额外看 `stitch_report.json` 的 `[verdict]`（或终端最后一行）：不是 `PASS` 就不要交付。
