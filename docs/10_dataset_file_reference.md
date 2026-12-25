# 10 · 数据集解压后逐文件说明（TartanGround / GrandTour）

> **这份文档回答三个问题**：
> 1. 解压出来的每个文件到底是什么、能不能用？
> 2. `pose_lcam_front.txt` 这类位姿文件怎么读、坐标系是什么、用来干什么？
> 3. 为什么旧版路线文档把深度和 metadata 标成「❌ 不用」是错的，现在应该怎么用？

> **一句话结论**：TartanGround **每段序列都自带真实米制深度 + 12 个相机的真实 6-DoF 位姿**。
> 这些不是「教师生成的伪标签」，而是仿真真值；用它们训练比用教师蒸馏**更准、更省（不需要 GPU）**。
> 现在 `scripts/dataset/convert/convert_tartan_gt.py` 可以直接把整段序列（**全部帧，不抽帧**）转成训练 shard。

> 想按「下载区 / 训练区 / 测试源」组织数据并把 GT、教师、模型轨迹画成图片？
> 见 **[docs/11_dataset_workspace.md](11_dataset_workspace.md)**（`datasets/download`、`datasets/train`、`datasets/test`）。

---

## 0. 快速对照表（先看这个）

| 文件 / 目录 | 是什么 | 旧文档说法 | 现在的用法 |
|---|---|---|---|
| `image_lcam_front/`、`image_lcam_front.zip` | 前视相机 RGB 帧（640×640 PNG） | ✅ 用 | 训练输入 `images` |
| `depth_lcam_front/`、`depth_lcam_front.zip` | **真实米制深度**（float32 塞进 RGBA PNG） | ❌ 不用（错） | 训练监督 `depth_metric`（`convert_tartan_gt.py`） |
| `pose_lcam_front.txt` | 前视相机**真实 6-DoF 位姿**（每帧一行） | 没提 | 训练监督 `pose_c2w_metric`；评测 ATE/RPE |
| `pose_<其余 11 个相机>.txt` | 另外 5 个方向 + 右目相机的真实位姿 | 没提 | 立体/多视图校验；单目训练用不到 |
| `metadata.zip` | 上面 12 个位姿文件 + `collection_config.yaml` + `P####_metadata.json` | ❌ 不用（错） | 位姿来源（不占额外空间，脚本会读 zip） |
| `collection_config.yaml` | 相机编号 ↔ 名称、图像类型映射 | 没提 | 确认 `lcam_front` 是 0 号相机等 |
| `P####_metadata.json` | 轨迹生成参数（速度/加速度/路径长度/机器人高度） | 没提 | 核对帧数、路径长度；选抽帧/切片策略 |
| GrandTour `hdr_front.tar` | 前视 JPEG 帧（3387 张） | ✅ 用 | 训练输入 |
| GrandTour `cpt7_ie_tc_odometry.tar` | **真实米制里程计真值**（Novatel IE，ENU） | ❌ 不用（偏保守） | ⚠️ 评测/尺度校准可用（本仓库暂未自动消费） |
| GrandTour `cpt7_ie_tc_tf.tar` | 同一解算的 `rotation/translation/timestamp` | ❌ 不用 | ⚠️ 同上 |
| GrandTour `metadata/*_caminfo.yaml` | 相机内参 `K/D/P/R` | ❌ 不用 | ⚠️ 需要真实内参时用（例如评测重投影） |
| GrandTour `metadata/tf.yaml` | 各传感器相对 `box_base` 的安装外参 | ❌ 不用 | ⚠️ 相机↔机体换算 |
| GrandTour `data/tf.tar` | **空 zarr**（只有元数据，没有数据） | ❌ 不用 | 这个文件确实没用（这一条旧文档是对的） |

> 表中 GrandTour 三项（odometry / tf / caminfo）标 ⚠️ 更准确：**它们是真值、可用**，
> 只是本仓库当前训练链路还没自动消费；TartanGround 三项（depth / metadata / pose）现在已完全接入。

> `metadata.zip` 里和目录里是**同一套文件**：解压与不解压都行，脚本两种都支持。

---

## 1. TartanGround 一段序列的完整目录树

以你解压的 `tartanground/AbandonedCable/Data_diff/P1000/` 为例（实测）：

```text
P1000/
├── image_lcam_front/            609 个 PNG，640×640 RGB
│   └── 000000_lcam_front.png ... 000608_lcam_front.png
├── image_lcam_front.zip         同一批图片的压缩包（可不解压直接读）
├── depth_lcam_front/            609 个 PNG，640×640（float32 深度，见 §2.2）
│   └── 000000_lcam_front_depth.png ... 000608_lcam_front_depth.png
├── depth_lcam_front.zip         同上，压缩版
├── pose_lcam_front.txt          609 行，每行 7 个数（真实位姿，见 §2.3）
├── pose_lcam_back.txt           609 行
├── pose_lcam_bottom.txt         609 行
├── pose_lcam_left.txt           609 行
├── pose_lcam_right.txt          609 行
├── pose_lcam_top.txt            609 行
├── pose_rcam_front.txt          609 行（右目）
├── pose_rcam_back.txt           609 行
├── pose_rcam_bottom.txt         609 行
├── pose_rcam_left.txt           609 行
├── pose_rcam_right.txt          609 行
├── pose_rcam_top.txt            609 行
├── collection_config.yaml       相机编号↔名称、图像类型映射
├── P1000_metadata.json          轨迹生成参数
└── metadata.zip                 = 12 个 pose_*.txt + collection_config.yaml + P1000_metadata.json
```

**计数规则（用于判断下载是否完整）**：

```text
图像帧数 == 深度帧数 == 每个 pose_*.txt 的行数
```

P1000 实测：`609 == 609 == 609`（12 个 pose 文件都是 609 行）。

---

## 2. 逐个文件详解

### 2.1 `image_<cam>/` 与 `image_<cam>.zip`

| 项 | 说明 |
|---|---|
| 内容 | 该相机的 RGB 帧 |
| 命名 | `<6 位帧号>_<cam>.png`，例如 `000000_lcam_front.png` |
| 分辨率 | 640×640（本批 4 段序列全部如此） |
| 帧率 | 10 Hz（`P####_metadata.json` 的 `time_step = 0.1`） |
| 排序 | **文件名字典序 = 时间顺序**（6 位补零保证） |
| 用途 | 训练输入；必须与 `pose_<cam>.txt` 的**行号一一对应** |

> `zip` 里是同样的文件（多一层 `image_lcam_front/` 目录）。`convert_tartan_gt.py`
> 在没有解压时会直接读 zip，不会额外占一份磁盘。

### 2.2 `depth_<cam>/` 与 `depth_<cam>.zip`（真实深度，能直接用）

**它是真值，不是教师输出**。官方说明（`castacks/tartanairpy` 的
`examples/accumulate_pointcloud.py`）与实测都确认：

| 项 | 说明 |
|---|---|
| 容器 | 8-bit **RGBA PNG**（这不是彩色图！） |
| 编码 | 4 个通道按 **B,G,R,A** 顺序正好是 float32 小端字节 |
| 单位 | **米**，沿相机光轴方向的平面深度（AirSim `DepthPlanar`） |
| 天空 / 无效 | 远裁剪面（实测约 2000~4000）或 0；训练时要用置信度屏蔽 |
| 分辨率 | 与原图一致 640×640，逐像素对齐 |

正确解码（**不要**用 `cv2.imread(..., IMREAD_COLOR)`，会被当成彩色图）：

```python
import cv2, numpy as np
raw = cv2.imread("000000_lcam_front_depth.png", cv2.IMREAD_UNCHANGED)  # BGRA
depth_m = raw.view("<f4").squeeze()                                    # 米
```

**实测数值**（P1000 第 0 帧，沿图像中线自上而下）：
`2940 → 18.4 → 2.36 → 1.19 → 0.73 → 0.58` 米（天空 → 远处墙面 → 近处地面），
说明深度是连续、有物理意义的，不是纹理图。

### 2.3 `pose_<cam>.txt`（重点：这是真实位姿）

以 `pose_lcam_front.txt` 为例：

```text
-5.613096714e+00  4.331323206e-01  9.021575451e-01  1.8468e-05  -1.3264e-03  1.3922e-02  9.9990e-01
-5.206998348e+00  4.051550329e-01  8.830502629e-01  ...
...
```

| 项 | 说明 |
|---|---|
| 每行格式 | `tx ty tz qx qy qz qw`（7 个数） |
| 行数 | 与帧数相同（P1000 = 609；第 `i` 行 ↔ 第 `i` 帧） |
| 语义 | **camera-to-world（c2w）**：`X_world = R(q) · X_cam + t` |
| 单位 | 米 |
| 相机坐标轴 | AirSim **NED**：`x = 前`、`y = 右`、`z = 下`（注意 **z 朝下**） |
| 世界坐标轴 | 同样 z 向下；第一帧位置不是原点，原点由仿真决定（对训练无影响） |
| 十二个文件 | 6 个方向 × 双目；`lcam_*` 是左目（主），`rcam_*` 是右目 |

**为什么可以相信它（这三条都实测过）**：

1. **路径长度对得上**：用 `pose_lcam_front.txt` 累加相邻帧位移 = `178.325026 m`，
   与 `P1000_metadata.json` 的 `path_length = 178.325015 m` 一致（误差 < 0.1 mm）。
2. **相机阵列几何是刚体**：6 个 `lcam_*` 的位置完全相同（共心）；
   6 个 `rcam_*` 相对左目偏移**恰好 `(0, +0.25, 0) m`**（25 cm 基线，方向 = 相机 y 右）；
   `front→right` 是绕 z 的 +90°、`front→back` 是 180°、`front→top` 是绕 y 的 -90°。
3. **和深度自洽**：把第 0 帧的真实深度用真实位姿投影到第 4 / 10 帧，
   与目标帧真实深度的**中位相对误差 = 0.28% / 0.29%**（92% 以上的点 < 10%）。
   地面平面拟合的法向 = `(0, 0, 1)`，RMS = 0.1 mm，相机离地 = 0.62 m。

**怎么读**：

```python
import numpy as np
from scipy.spatial.transform import Rotation as R

pose = np.loadtxt("pose_lcam_front.txt")          # [S, 7]
T_c2w = np.eye(4)
T_c2w[:3, :3] = R.from_quat(pose[i, 3:]).as_matrix()   # (x,y,z,w)
T_c2w[:3, 3] = pose[i, :3]
```

**本项目的坐标系不同**：student / runtime 统一用 **OpenCV 相机系**
（`x 右、y 下、z 前`）。所以 `convert_tartan_gt.py` 会做一次固定旋转：

```text
OpenCV x(右)  = NED y
OpenCV y(下)  = NED z
OpenCV z(前)  = NED x
=> R_cv2w = R_ned2w @ [[0,0,1],[1,0,0],[0,1,0]]
```

> 只改旋转、不改平移；深度值本身就是沿光轴的距离，转换后仍可直接当 `depth_metric` 用。

**12 个 pose 文件逐一说明**（P1000 每个都是 609 行）：

| 文件 | 看的方向 | 左/右目 | 位置 |
|---|---|---|---|
| `pose_lcam_front.txt` | 前 | 左 | 阵列中心 |
| `pose_lcam_back.txt` | 后（旋转 180°） | 左 | 阵列中心 |
| `pose_lcam_left.txt` | 左（转 +90°） | 左 | 阵列中心 |
| `pose_lcam_right.txt` | 右（转 -90°） | 左 | 阵列中心 |
| `pose_lcam_top.txt` | 上（抬头 90°） | 左 | 阵列中心 |
| `pose_lcam_bottom.txt` | 下（低头 90°） | 左 | 阵列中心 |
| `pose_rcam_front.txt` | 前 | 右 | 左目 + `(0, 0.25, 0) m` |
| `pose_rcam_back.txt` | 后 | 右 | 左目 + `(0, 0.25, 0) m` |
| `pose_rcam_left.txt` | 左 | 右 | 左目 + `(0, 0.25, 0) m` |
| `pose_rcam_right.txt` | 右 | 右 | 左目 + `(0, 0.25, 0) m` |
| `pose_rcam_top.txt` | 上 | 右 | 左目 + `(0, 0.25, 0) m` |
| `pose_rcam_bottom.txt` | 下 | 右 | 左目 + `(0, 0.25, 0) m` |

用途：

- `lcam_front`：训练 + 评测的主相机（当前 4 段只下载了它的图像和深度）；
- 其余 11 个：做多视图/双目一致性检查（例如用 `depth_lcam_front` + 两个位姿做立体校验）；
- **想做数据增广**：再下载 `image_lcam_back.zip` 等，`convert_tartan_gt.py --camera lcam_back`
  就能把同一段轨迹的另一个视角也变成一条训练序列（位姿/深度同样自带）。

### 2.4 `collection_config.yaml`

```yaml
camera_list: ['0' ... '11']
camlist_name:
  '0': lcam_front    '1': lcam_back     '2': lcam_right   '3': lcam_left
  '4': lcam_top      '5': lcam_bottom   '6': rcam_front   '7': rcam_back
  '8': rcam_right    '9': rcam_left     '10': rcam_top    '11': rcam_bottom
image_type: [Scene, DepthPlanar, Segmentation]
type_name: {Scene: image, DepthPlanar: depth, Segmentation: seg, ...}
```

用途：

- 确认相机编号与名字的对应（例如 `lcam_front` 是 0 号）；
- `image_type` 说明深度图是 **DepthPlanar**（光轴平面深度），与 §2.2 一致；
- `type_name` 是 AirSim 采集脚本里图像类型到目录前缀的映射（`image_*` / `depth_*` / `seg_*`）。

### 2.5 `P####_metadata.json`

P1000 实测内容：

| 字段 | P1000 值 | 含义 / 用途 |
|---|---|---|
| `type` | `Turn_in_place` | 轨迹类型（原地转向/常规行驶等）；可据此做数据配比 |
| `time_step` | `0.1` | 采样间隔 0.1 s（10 Hz）；视频/时间对齐用 |
| `num_poses` | `609` | 应等于图像帧数（用来校验下载完整性） |
| `path_length` | `178.325` | 真实路程（米）；可用来校验位姿文件 |
| `robot_height` | `0.7546` | 该段的机器人（相机）离地高度（米），每段随机 0.5~1.5 m |
| `min/max_velocity` | `0.5 / 5.0` | 线速度范围（m/s） |
| `min/max_acceleration` | `0 / 4` | 加速度范围（m/s²） |
| `min/max_yaw_rate` | `0 / 1` | 角速度范围（rad/s） |
| `goal_distance` | `0.55` | 路径跟踪的前视距离（米） |
| `initial_velocity` | `3.796` | 起始速度（m/s） |
| `noise_std_dev` | `0.00418` | 注入到位置上的高斯噪声标准差（米） |

用途：

- **核对数据是否完整**（`num_poses` vs 帧数）；
- **核对位姿是否正确**（累加路径长度 vs `path_length`）；
- 了解运动强度，决定是否需要切片（高速段单帧位移大）；
- `robot_height` 是该段相机离地高度，可用于米制尺度自检。

---

## 3. 本地 4 段 TartanGround 的实际规模（实测）

| seq（本仓库建议名） | 目录 | 帧数 | 真实路程 | robot_height | 帧率 |
|---|---|---:|---:|---:|---:|
| `tg_abandonedcable_p1000` | `AbandonedCable/Data_diff/P1000` | 609 | 178.3 m | 0.755 m | 10 Hz |
| `tg_abandonedcable_p1001` | `AbandonedCable/Data_diff/P1001` | 984 | 211.8 m | 0.863 m | 10 Hz |
| `tg_abandonedfactory_p0000` | `AbandonedFactory/Data_omni/P0000` | 1182 | 160.8 m | 1.078 m | 10 Hz |
| `tg_abandonedfactory_p0001` | `AbandonedFactory/Data_omni/P0001` | 1298 | 204.6 m | 1.110 m | 10 Hz |
| **合计** | | **4073** | **755.5 m** | | |

> `Data_diff` = 差速轮式平台，`Data_omni` = 全向平台。都是合法训练数据，运动模式不同正好增加多样性。

---

## 4. 推荐做法：TartanGround 直接用 GT，不抽帧、不用教师

### 4.1 为什么

| 对比项 | 教师蒸馏路线（旧） | GT 直出（本仓库新增） |
|---|---|---|
| 用多少帧 | 为省 GPU 通常 `--stride 8 --max-frames 150`，**丢掉 90%** | **全部帧**（4073 帧全用） |
| 深度来源 | LingBot-Map 2.0 预测（有噪声、尺度不定） | 仿真真值（米制、无噪声） |
| 位姿来源 | 2.0 预测（尺度不定，`scale_valid=False`） | 仿真真值（`scale_valid=True`，绝对米制损失生效） |
| GPU | 需要（且该机器曾出现 Xid 79 硬件问题） | **不需要** |
| 合规 | 教师权重 CC BY-NC 4.0，产物不可直接商用 | 只用数据集（CC BY 4.0），**不碰 NC 权重** |

### 4.2 命令（压缩包不用解压也能跑）

```bash
cd $PROJ
source .venv/bin/activate

# 先看会生成什么
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
  --seq tg_abandonedcable_p1000 --dry-run

# 真跑（全部 609 帧，一根命令出 shard）
python scripts/dataset/convert/convert_tartan_gt.py \
  --seq-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000 \
  --seq tg_abandonedcable_p1000 --overwrite
```

> 路径按实际位置改：新工作区原始包在 `datasets/download/...`、解压后在 `datasets/train/...`（见 `datasets/README.md`）；
> `convert_tartan_gt.py` 两种都能读（直接指向 zip 也行）；
> 本机也可以写项目外的相对路径（如 `../tartanground/...`）。

Windows 本地实测输出：

```text
[cam ] lcam_front: 609 frames, 609 pose rows, 640x640
[meta] type=Turn_in_place path_length=178.33m num_poses=609 time_step=0.1s robot_height=0.75m
[intr] fov=90deg -> fx=fy=320.00 cx=320.0 cy=320.0
[done] data/processed/tg_abandonedcable_p1000.npz frames=609 426.2 MB valid_depth=80% path_len=178.33m
```

四段一次跑完（本仓库已经跑过，产物在 `data/processed/`）：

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

python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.25
# [manifest] 3 train / 1 val shards -> data/processed
```

### 4.3 长序列怎么办（仍然不丢帧）

- 单段 609~1298 帧可以直接一个 shard（1298 帧峰值内存约 6 GB，shard ≈ 676 MB）；
- 想拆小一点：`--frames-per-shard 400`，会生成 `<seq>_p1..pN.npz`，**帧一个不少**，只是分段文件；
- 分段后每段轨迹独立（尺度仍是真实米制），训练时 foldback 采样只在段内跳。

> 注意：**不要再用 `--stride 8` 这类抽帧**。旧文档抽帧是为了省教师 GPU 时间；
> GT 路线没有教师成本，抽帧只会白白丢数据。

### 4.4 shard 字段与来源对照

| shard 字段 | 形状 | 来源 | 说明 |
|---|---|---|---|
| `images` | `[S,640,640,3] uint8` | `image_<cam>` | RGB（不是 BGR） |
| `intrinsics` | `[S,4] float32` | `fx=fy=(W/2)/tan(fov/2)` | 官方 90° FOV → `(320,320,320,320)` |
| `pose_c2w_metric` | `[S,4,4] float32` | `pose_<cam>.txt` | NED→OpenCV，真实米制 |
| `depth_metric` | `[S,160,160] float16` | `depth_<cam>` | 1/4 下采样，米 |
| `depth_conf` | `[S,160,160] float16` | 有效=3.0 / 无效=1.0 | 损失里 `w = conf-1`，无效像素自动屏蔽 |
| `scale_valid` | `()` bool | 固定 `True` | 绝对米制位姿损失生效 |

### 4.5 验收（本机已实测）

```text
tg_abandonedcable_p1000.npz     S= 609  426.2 MB   path=178.3 m  valid_depth=79.6%
tg_abandonedcable_p1001.npz     S= 984  567.6 MB   path=211.8 m  valid_depth=88.6%
tg_abandonedfactory_p0000.npz   S=1182  637.8 MB   path=160.8 m  valid_depth=81.1%
tg_abandonedfactory_p0001.npz   S=1298  676.4 MB   path=204.6 m  valid_depth=82.4%
合计 4073 帧 / 约 2.3 GB
```

训练冒烟（CPU，2 步）也跑通：

```text
[val] 1 sequence(s) from data/processed/val_manifest.json
[stage1] step=1/2 loss=15.9827 abs=7.0239 rel=1.7653
[stage1] step=2/2 loss=11.6664 abs=2.2401 rel=0.9198
[val] step=2 loss=8.6709 abs=2.7852 rel=1.6718 depth=5.0841 best=8.6709 (new best)
```

---

## 5. GrandTour 一个 mission 的目录（`2024-10-01-11-29-55` = ETH-1）

```text
2024-10-01-11-29-55/
├── images/hdr_front.tar              3387 张 JPEG（hdr_front/000000.jpeg ...）
├── data/cpt7_ie_tc_odometry.tar      zarr：真实里程计（Novatel IE，最高精度）
├── data/cpt7_ie_tc_tf.tar            zarr：同一解算的 rotation/translation/timestamp
├── data/tf.tar                       **空 zarr**（只有 .zattrs/.zgroup，没有数据）
└── metadata/
    ├── hdr_front_caminfo.yaml        相机内参：K / D / P / R（equidistant 鱼眼）
    ├── tf.yaml                       各传感器相对 box_base 的安装外参
    └── （其余 alphasense_* / zed2i_* / depth_camera_* 的 caminfo）
```

| 文件 | 实测内容 | 能不能用 |
|---|---|---|
| `images/hdr_front.tar` | 3387 张 **1920×1280** JPEG | ✅ 训练图像 |
| `data/cpt7_ie_tc_odometry.tar` | `pose_pos [69601,3]`、`pose_orien [69601,4]`、`pose_cov [69601,6,6]`、`twist_lin/ang/cov`、`timestamp`、`sequence_id`；`frame_id = enu_origin` | ✅ **真实米制真值**，可用于评测/尺度；本仓库暂未自动消费（需要 `zarr` 读取 + 时间对齐） |
| `data/cpt7_ie_tc_tf.tar` | `rotation [69601,4]`、`translation [69601,3]`、`timestamp`、`sequence_id`；`frame_id = cpt7_imu`，静态外参 `box_base ← cpt7_imu` 为单位变换 | ✅ 同上 |
| `data/tf.tar` | 只有 `tf/.zattrs`、`tf/.zgroup`（30 KB） | ❌ 这条旧文档说得对：确实没用（空文件） |
| `metadata/hdr_front_caminfo.yaml` | `K = [984.41, 0, 952.39; 0, 983.81, 638.64; 0,0,1]`，`D = [-0.0615, 0.00346, -0.00123, ~0, ~0]`，`distortion_model: equidistant`（鱼眼），`height: 1280`，`width: 0`（数据集没填，按图像实际 1920 用） | ✅ 需要真实内参/去畸变时用 |
| `metadata/tf.yaml` | `adis16475_imu`、`alphasense_base/front_center/front_left/front_right`、`depth_camera_*`、`hdr_front/left/right`、`zed2i_*` 相对 `box_base` 的 `rotation`+`translation` | ✅ 相机↔机体换算 |

**结论**：GrandTour 的 `odometry/tf/caminfo` 是**真值**，不是垃圾；只是本仓库当前的
训练链路（教师 → shard）只需要图像。要做 GrandTour 的米制评测时，可以直接读这些 zarr（MIT 许可）。

### 5.1 完整性核对（拿到一个 mission 先跑这个）

| 文件 | 训练必需 | 说明 |
|---|---|---|
| `images/hdr_front.tar` | **是** | 没有图像 = 完全不能用 |
| `data/cpt7_ie_tc_odometry.tar` | 否（评测用） | 有它才能算 ATE/RPE |
| `metadata/hdr_front_caminfo.yaml` | 否 | 做去畸变/重投影时需要 |
| `data/tf.tar` | 否 | 永远是空 zarr，不用管 |

一条命令核对（在 `$PROJ` 下，TartanGround + GrandTour 一起查）：

```bash
python scripts/dataset/download/check_raw_datasets.py                 # 默认扫 datasets/download/*
# 数据不在项目内时显式指定：
python scripts/dataset/download/check_raw_datasets.py --tartanground ../tartanground --grandtour ../grandtour
```

输出示例（本机实测）：

```text
=== TartanGround (..\tartanground) ===
  sequence                                              images   depth   poses  verdict
  AbandonedCable\Data_diff\P1000                           609     609     609  OK
  ...
=== GrandTour (..\grandtour) ===
  mission                       images    odom  yaml  verdict
  2024-10-01-11-29-55             3387   69601    18  OK
  2024-10-01-11-47-44               -1      -1    18  INCOMPLETE: 缺 images/hdr_front.tar（无法训练）
```

退出码：`0` = 全部可用；`2` = 有不完整序列/mission。

**当前本机实测结果**：

| mission | images/hdr_front.tar | cpt7 odometry | metadata | 结论 |
|---|---|---|---|---|
| `2024-10-01-11-29-55`（ETH-1） | ✅ 1052 MB / 3387 张 | ✅ 15.7 MB / 69601 样本 | ✅ 18 个 yaml | **可用** |
| `2024-10-01-11-47-44`（ETH-2） | ❌ `images/` 是空目录 | ❌ 没有（只有 30 KB 的空 `tf.tar`） | ✅ 18 个 yaml（与 ETH-1 几乎一致） | **不可用** |

> ETH-2 解压后只有 `metadata/` + 空的 `data/tf.tar`。这不是解压失败，而是**这份下载本身就没有图像/里程计文件**。
> 想补全（有网时）：
>
> ```bash
> python scripts/dataset/download/download_datasets.py --dataset grandtour --minimal --hf-mirror \
>   --scenes 2024-10-01-11-47-44 --yes
> ```
>
> 下载完再跑上面的核对命令；如果远程仓库确实没有这些文件（部分 mission 会为比赛做删减），就放弃这一段。
>
> 另：`depth_camera_front_lower_caminfo.yaml` / `depth_camera_rear_lower_caminfo.yaml` 在 ETH-1/ETH-2 里都只有 18 字节，
> 是数据集自带的空壳文件（这两个相机没标定数据），不是下载问题。

### 5.2 ETH-1（`2024-10-01-11-29-55`）实测清单与限制

你解压出来的 ETH-1 **文件是齐全的**：

| 项 | 实测 |
|---|---|
| `images/hdr_front.tar` | 1.03 GB，3387 张 JPEG（**1920×1280，equidistant 鱼眼**）；已解压的 `images/hdr_front/` 是同一批图 |
| `data/cpt7_ie_tc_odometry.tar` | 15.7 MB；已解压的 zarr：`pose_pos/pose_orien/pose_cov`、`twist_*`、`timestamp`、`sequence_id`，均 **69601 帧** |
| `data/cpt7_ie_tc_tf.tar` | 7.3 MB；`rotation/translation/timestamp/sequence_id`，同样 69601 帧 |
| `data/tf.tar` | 30 KB，**空 zarr**（只有 `.zattrs/.zgroup`） |
| `metadata/` | 18 个 yaml，齐全（其中 2 个 depth_camera caminfo 是 18 字节空壳） |

**能做什么 / 不能做什么**：

| 用途 | 现在能不能 | 说明 |
|---|---|---|
| 训练（教师路线：图像 → 教师 → shard） | ✅ | 3387 帧全可用；建议先 `--stride 1 --max-frames 0` 抽帧，再用 `split_frames.py` 切片跑教师（见 [datasets/train/README.md §4.3](../datasets/train/README.md)） |
| 直接用 GT 训练 | ❌ | GrandTour 是真实数据，**没有 GT 深度**，必须过教师 |
| GT 评测（ATE/RPE） | ⚠️ 需额外处理 | 真值齐全，但要先解决三件事：① `zarr + numcodecs` 读 blosc/lz4；② 用 `metadata/tf.yaml` 把 `cpt7_imu` 转到 `hdr_front` 相机系；③ **图像时间戳**——`hdr_front.tar` 里的 JPEG 只有序号、没有时间戳，需用官方 HF ZARR 版的 per-stream timestamp，或按 ~10 Hz 近似对齐 |
| 尺度校准 | ⚠️ 同上 | GT 在 `enu_origin`（米制 ENU），可作为绝对尺度参考 |

**已知坑**：

- 图像是**鱼眼（equidistant）**，且 `hdr_front_caminfo.yaml` 里 `width: 0`（数据集没填）——实际图像是 1920×1280，需自己补 width；
- `tf.tar` 永远是空 zarr，不用管；
- tar 和解压目录是**同一份数据**，会占双倍磁盘（ETH-1 约 2 GB 图像）；确认脚本能读 tar 后可以删掉解压目录。

---

## 6. 常见误解与排错

| 现象 | 原因 / 处理 |
|---|---|
| 深度 PNG 打开是彩色噪点 / 花屏 | 它是 float32 塞进 RGBA，不是彩色图。用 `IMREAD_UNCHANGED` 再 `.view("<f4")` |
| `pose_*.txt` 每行 7 个数看不懂 | `tx ty tz qx qy qz qw`（c2w，四元数在最后） |
| 为什么 6 个 `lcam_*` 的 `t` 完全一样 | 6 个相机共心安装，只有朝向不同；`rcam_*` 是右目，偏移 `(0, 0.25, 0) m` |
| 为什么 z 轴不是向上 | AirSim 用 NED（z 向下）；转成 OpenCV 相机系后才是 `z 向前` |
| 帧数 609，位姿 609 行，是否对得上 | 对得上；`num_poses` 也必须一致，不一致说明下载不完整 |
| `metadata.zip` 和外面的文件重复 | 是同一套文件；脚本会优先用已解压的，没有就从 zip 里读 |
| `convert_tartan_gt.py` 报「图像 N 帧 vs 位姿 M 行」 | 包下错了/下到一半；重新下载该序列 |
| 深度里 2000 多的值 | 天空远裁剪；`convert_tartan_gt.py` 会把它标成 conf=1（忽略）并清零 |
| 想用 `depth_rcam_*` 做双目 | 可以，但当前只下载了 `depth_lcam_front.zip`；需要再下对应相机的包 |
| GrandTour `tf.tar` 解压出来是空目录 | 该 mission 的 tf.tar 本身是空 zarr，不是解压失败 |

---

## 7. 合规

| 数据/模型 | 许可 | 对交付的影响 |
|---|---|---|
| TartanGround 数据集 | 数据集卡标注 **CC BY 4.0** | 可商用（需署名）；GT 路线**完全不使用** CC BY-NC 的教师权重 |
| GrandTour 数据集 | **MIT** | 可商用（需保留版权声明） |
| LingBot-Map 2.0 代码/权重（教师） | **CC BY-NC 4.0** | 由它蒸馏出的学生权重**不能直接商用** |

> 这也是推荐 TartanGround 走 GT 路线的原因之一：训练产物不再受教师 NC 许可约束。
> 论文页面显示的 CC BY-NC-SA 是 arXiv 论文许可，数据集许可以数据集卡/仓库为准；正式商用前请再核对一次官方页面。
