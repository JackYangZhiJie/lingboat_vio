# datasets/download · ① 下载区

> **这里只放两样东西：下载脚本 + 下载下来的原始文件。**
> 一个字节都不要删、不要改：`datasets/train/stage.py` 的每一次解压都可以从这里重来。
>
> 主流程见 [datasets/README.md](../README.md) §1；本文是下载的详细手册。

## 1. 脚本

| 脚本 | 用途 | 默认落点 |
|---|---|---|
| `download.py` | HuggingFace 数据集（TartanGround / GrandTour）+ TUM RGB-D（直链） | `datasets/download/<dataset>/`（TUM 落 `tum_rgbd/`） |

`download.py` 是 `scripts/dataset/download/download_datasets.py` 的薄封装，只注入默认输出目录；
其余参数（`--preset/--minimal/--hf-mirror/--scenes/--max-sequences-per-scene/--dry-run` …）
原样透传，用法与 `scripts/dataset/download/download_datasets.py --help` 完全一致。

TUM 专用参数（`--to-shard/--make-videos/--only/--fps/--max-frames/--frames-dir/--videos-dir/--shard-dir/--list`）
会自动转给 `scripts/dataset/download/fetch_tum_samples.py`，默认写到 `datasets/download/tum_rgbd/`。

> `--extract` 会被 `download.py` **主动拒绝**（退出码 2）：下载区只存原始文件，
> 解压统一走 `datasets/train/stage.py`，保证原文件永远可追溯。

## 2. 快速下载

```bash
# 推荐：4 段 TG + GrandTour ETH-1（约 5 GB）
python datasets/download/download.py --dataset tartanground \
  --scenes AbandonedCable AbandonedFactory --max-sequences-per-scene 2 \
  --max-download-gb 6 --hf-mirror
python datasets/download/download.py --dataset grandtour \
  --scenes 2024-10-01-11-29-55 --minimal --max-download-gb 3 --hf-mirror

# 可选：TUM RGB-D（真实动捕 GT + 对齐深度，可训练可验收，约 2 GB）
python datasets/download/download.py --dataset tum_rgbd --hf-mirror

# 只下 GrandTour 最小可用集（前视相机 + Novatel GT + tf + caminfo，约 1/3 体积）
python datasets/download/download.py --dataset grandtour --minimal --hf-mirror --yes

# 先看会下载哪些文件（不落盘）
python datasets/download/download.py --dataset tartanground --preset small --hf-mirror --dry-run

# TUM 顺带产出 shard
python datasets/download/download.py --dataset tum_rgbd --to-shard
```

## 3. 参数与体积控制

### 3.1 参数速查

| 参数 | 作用 | 什么时候用 |
|---|---|---|
| `--dataset` | `tartanground` / `grandtour` / `tum_rgbd` / `all` | 按需选 |
| `--preset` | `smoke`(2) / `small`(8) / `medium` / `full` | **只限 scene/mission 个数**，不限制子序列 |
| `--max-sequences-per-scene` | 每个 scene 最多下几段子序列 | **TartanGround 必填**，`2` = 每 scene 2 段 |
| `--max-download-gb` | 估算体积超限就中止（`0` = 不限） | 防手滑，建议 `6` / `3` |
| `--minimal` | GrandTour 只下 `hdr_front` + 真值 + 外参（约 1.1 GB/mission） | 默认就该加 |
| `--scenes <名字片段>` | 只下指定 scene/mission（**子串匹配**） | 注意 `AbandonedFactory` 也会命中 `AbandonedFactory2` |
| `--dry-run` | 只打印将下载的文件 | 大包前先确认 |
| `--yes` | 跳过大体积确认 | 确定要下时 |

> ⚠️ **`--preset` 只限制 scene 个数，不限制子序列个数**。TartanGround 一个 scene 有上百个子序列，
> `--preset smoke` 不加 `--max-sequences-per-scene` 会匹配"2 个 scene 的全部子序列"（实测 **51.6 GB**）。
> **TartanGround 必须写 `--max-sequences-per-scene`。**

> 实测：上面的 TG 命令匹配 6 段（多带 `AbandonedFactory2` 的 2 段）≈ 5.6 GB；
> GrandTour `--minimal` ≈ 1.1 GB。想严格只要那 4 段 TG，用 §4 的 `upload_raw.tgz`（4 GB，零下载）。

### 3.1.1 只想要某一段（单个 `P####`）？

下载器是「每个 scene 按名字排序取前 N 段」，**没有"只下 P1000"这种点名参数**。三条路：

1. **已经下过这一段**：不用再动下载器，转换/解压都是按段进行的（不必全量）：

   ```bash
   python scripts/dataset/convert/convert_tartan_gt.py \
     --seq-dir datasets/download/tartanground/AbandonedFactory2/Data_diff/P1000 \
     --seq tg_abandonedfactory2_p1000
   ```

   见 [train/README.md](../train/README.md) §4.0（单段 vs 几段 vs 全量）。

2. **还没下、但能接受多下几段**：先干跑看会命中哪几段，命中不含你要的那段就把 N 调大：

   ```bash
   python datasets/download/download.py --dataset tartanground \
     --scenes AbandonedFactory2 --max-sequences-per-scene 2 \
     --max-download-gb 4 --hf-mirror --dry-run
   ```

3. **必须精确只要那一段**：到 HuggingFace 仓库页/客户端只拉这三个文件
   （`image_lcam_front.zip` + `depth_lcam_front.zip` + `metadata.zip`），放到
   `datasets/download/tartanground/AbandonedFactory2/Data_diff/P1000/` 即可直接用（无需再跑下载器）。

### 3.2 磁盘与体积估算

**先确认磁盘够不够（下载前必做）**

所需空间 ≈ 原始体积 × 3（原始 + `stage.py` 解压 + 转换后 shard）。以 100 GB 为例 → 预留 **≥300 GB**。

```bash
df -h .                                                          # Linux：看 Avail 列
du -sh datasets/download datasets/train data 2>/dev/null          # 当前已占用
```

```powershell windows
Get-PSDrive -PSProvider FileSystem | Select-Object Name, @{n='FreeGB'; e={[math]::Round($_.Free/1GB,1)}}
```

判定：`Avail ≥ 300 GB` 才继续；不够就先用 `python scripts/ops/deploy/clean.py` 看占用，或把 `--max-sequences-per-scene` 调小。
`--max-download-gb` 只管“下载量”，**不包含解压和 shard**，所以磁盘必须单独确认。

**按体积定量（比如要 100 GB）**

TartanGround 每段约 **0.9 GB**（image + depth + metadata），所以：

```text
段数 ≈ 目标 GB ÷ 0.9
每个 scene 的段数 = 段数 ÷ scene 数
```

| 目标 | 命令要点 | 预计体积 |
|---|---|---|
| **~100 GB（推荐）** | `--preset small --max-sequences-per-scene 14` | 8 scene × 14 = 112 段 ≈ 100–105 GB |
| ~90 GB | `--preset small --max-sequences-per-scene 12` | 96 段 ≈ 89 GB |
| ~100 GB 混合 | TG 12 段 + `grandtour --preset small --minimal` | ≈ 89 + 9 ≈ 98 GB |

先干跑确认估算，只调整 `--max-sequences-per-scene`：

```bash
python datasets/download/download.py --dataset tartanground \
  --preset small --max-sequences-per-scene 14 --max-download-gb 110 \
  --hf-mirror --dry-run
# 看到 [size] Estimated download: ~104.x GB 后，去掉 --dry-run 再真跑
```

**100 GB 的验收**：`du -sh datasets/download/tartanground` ≈100 GB → `stage.py` → `check_raw_datasets.py`（退出码 0）→ 批量 convert（[train/README.md](../train/README.md) §4.1）→ `build_manifest.py`。
112 段转换约 2–4 小时（CPU），shard 约 50–60 GB。

### 3.3 增量补量（不重下已有文件）

下载器是「**取每个 scene 排序后的前 N 段 + 已存在文件跳过**」：
把 `--max-sequences-per-scene` 调大（或把 `--preset` 从 `small` 升到 `medium` / 加 `--scenes`）= 只补新增，已有文件不会重下。

**第 1 步：盘点现状**

```bash
# 已有段数（Scene/Data_*/P#### 三层目录，每段一个目录）
find datasets/download/tartanground -mindepth 3 -maxdepth 3 -type d | wc -l
du -sh datasets/download/tartanground
# 已有数据是否完整（残缺的先补齐，别在坏数据上继续加）
python scripts/dataset/download/check_raw_datasets.py --skip-grandtour
```

**第 2 步：算需要的新参数**

```text
还差 GB       = 目标 GB − 已有 GB
还需新增段数  = 还差 GB ÷ 0.9
新的每 scene 段数 = ceil((已有段数 + 还需新增段数) ÷ scene 数)
```

最常见的例子：**已有 4 段（~3.7 GB），目标 100 GB**

```bash
# 100 GB ≈ 112 段；8 个 scene → 14 段/scene；已有的 4 段会被自动跳过，只补 ~100 GB
python datasets/download/download.py --dataset tartanground \
  --preset small --max-sequences-per-scene 14 \
  --max-download-gb 110 --hf-mirror --dry-run
```

> ⚠️ `--max-download-gb` 比较的是「**匹配到的总量**」，不是增量。
> 上例匹配总量 ≈104 GB，所以护栏写 `110`；写成 `10`（以为只需增量）会被直接中止。
> 已有 100 GB、想再加 40 GB → 总量约 140 GB → `--max-sequences-per-scene 20`（8×20=160 段 ≈144 GB），护栏写 `150`。

**第 3 步：真跑去掉 `--dry-run`**

```bash
python datasets/download/download.py --dataset tartanground \
  --preset small --max-sequences-per-scene 14 \
  --max-download-gb 110 --hf-mirror
```

- 已存在的 zip 会跳过（不会重新下载，HF 快照只补缺失文件）；
- 上次中断留下的 `.incomplete` 会自动续传；
- 想扩大 scene 范围：把 `--preset small` 改成 `medium`，或用 `--scenes <名字>` 单独补；
- 只要 GrandTour 增量：同理调 `--preset` / `--scenes`，`--minimal` 保持。

**第 4 步：验收增量**

```bash
find datasets/download/tartanground -mindepth 3 -maxdepth 3 -type d | wc -l   # 段数增加
du -sh datasets/download/tartanground                                          # 体积达到目标
python scripts/dataset/download/check_raw_datasets.py --skip-grandtour                         # 退出码 0
```

**第 5 步：后续链路也是增量的**

- `stage.py` 幂等：已解压的自动跳过，只解新段；
- 转 shard 时跳过已有文件（`convert_tartan_gt.py` 默认遇到已存在 shard 会报错退出，所以要先判断）：

```bash
for seq in datasets/train/tartanground/*/*/*; do
  rel=${seq#datasets/train/tartanground/}
  name="tg_$(echo "$rel" | tr '/' '_' | tr 'A-Z' 'a-z')"
  [ -f "data/processed/$name.npz" ] && continue
  python scripts/dataset/convert/convert_tartan_gt.py --seq-dir "$seq" --seq "$name" || break
done
```

- 新 shard 加完后**必须重跑** `build_manifest.py`（清单是快照）。
- 想全自动（转换 → 清单 → 训练）：`bash scripts/train/run/convert_and_train.sh --select-file <清单>`（见 [../README.md](../README.md) §3.5）。

### 3.4 下载期间可以并行做什么

`snapshot_download` 是「先写临时文件，完整后才原子改名」，所以不会读到半个 zip；但新段可能在下载途中才出现。

| 操作 | 可以吗 | 说明 |
|---|---|---|
| 对已解压的 `datasets/train` 出 GT 图 / 跑 convert | ✅ | 只读训练区，与下载区互不影响 |
| `train_distill.py`、对已完成 shard 建清单 | ✅ | 只读 `data/processed`；但别和新 shard 的 convert 同时建清单 |
| `stage.py` | ⚠️ 可以，但要再跑一次 | 只处理运行那一刻已下载完的包；下载结束后重跑（幂等）即可补上新段 |
| `check_raw_datasets.py` | ⚠️ 结果会误报 | 下载中的段可能只有 image 没有 depth → 显示 INCOMPLETE；以下载完成后的结果为准 |
| 再开一个下载进程写同一目录 | ❌ | 元数据/锁冲突，可能损坏 `.incomplete` |
| `clean.py --all` / 删除 `datasets/` | ❌ | 会删掉正在下载的数据 |

> 下载建议放 `tmux` 或另一个 SSH 窗口，别占着唯一终端；并行时用 `df -h` 盯磁盘（下载 + 解压 + shard 同时写）。

**怎么把下载放进 tmux（SSH 断线也不中断）**

```bash
# 0) 没装 tmux 才需要装（Ubuntu/Debian）
sudo apt install -y tmux

# 1) 新建会话，名字叫 dl；如果提示 duplicate session 说明已存在，改用 tmux attach -t dl
tmux new -s dl

# 2) 在 tmux 里进入环境并启动下载（输出同时写日志）
cd ~/Program/lingbot_mono_vo
source .venv/bin/activate
python datasets/download/download.py --dataset tartanground \
  --preset small --max-sequences-per-scene 8 \
  --max-download-gb 110 --hf-mirror 2>&1 | tee -a logs/download.log

# 3) 脱离：先按 Ctrl+B，松开，再按 D
#    （回到普通 shell，下载继续在 tmux 后台跑；SSH 断线也不影响）

# 4) 重新登录服务器后，回到下载窗口
tmux attach -t dl

# 5) 查看所有会话 / 结束会话
tmux ls
tmux kill-session -t dl
```

- `Ctrl+B` 然后按 `[` 可翻历史输出，`q` 退出翻页；
- 不在 tmux 里时也可以 `tail -f logs/download.log` 查看进度；
- 不用 tmux 的退路：`nohup python datasets/download/download.py ... > logs/download.log 2>&1 &`；
- tmux 只扛 SSH 断线，**服务器重启仍会中断**；中断后重跑同一条命令会从 `.incomplete` 继续。

> **磁盘**：原始 + 解压 + shard ≈ 原始×3；100 GB → 预留 ≥300 GB。建议先用 4 段把链路跑通再放量。

> GrandTour 不适合用来凑体积：全模态 5.5 GB/mission，但本项目单目训练只用得到 `hdr_front`，
> 其余相机流白占空间；`--minimal`（1.1 GB/mission）只建议用于评测。

## 4. 已有原始包（upload_raw.tgz）

把原始 zip / tar 放到下载区（或直接从 `upload_raw.tgz` 解压）：

```bash
# upload_raw.tgz 的根目录 = grandtour/ + tartanground/
tar -xzf upload_raw.tgz -C datasets/download
```

以后要重新打包上传：`tar -czf upload_raw.tgz -C datasets/download grandtour tartanground`，
用 `rsync -avP` 上传，服务器解压前先 `tar -tzf upload_raw.tgz > /dev/null` 验证。

手工拷贝也可以，但目录结构必须与下载器一致（不然 `stage.py` 找不到）：

```text
datasets/download/tartanground/<Scene>/<Data_*>/<P####>/{image_*,depth_*,metadata}.zip
datasets/download/grandtour/<mission>/images/hdr_front.tar + data/*.tar + metadata/*.yaml
```

> 这里只放**解压前的原始文件**；解压后的训练数据由下一步 `stage.py` 生成。

## 5. 落盘结构与产物

```text
datasets/download/
├── tartanground/
│   └── AbandonedCable/Data_diff/P1000/
│       ├── image_lcam_front.zip     # 原文件
│       ├── depth_lcam_front.zip
│       └── metadata.zip             # 位姿 + 内参
├── grandtour/
│   └── 2024-10-01-11-29-55/
│       ├── images/hdr_front.tar
│       ├── data/cpt7_ie_tc_odometry.tar   # GT 里程计（zarr）
│       └── metadata/*.yaml
└── tum_rgbd/
    └── rgbd_dataset_freiburg2_pioneer_slam/
```

产物（**原始文件，不解压**）：

```text
datasets/download/tartanground/<Scene>/<Data_*>/<P####>/{image_*,depth_*,metadata}.zip
datasets/download/grandtour/<mission>/images/hdr_front.tar + data/*.tar + metadata/*.yaml
```

> `download.py` 会**拒绝** `--extract`：解压统一交给下一步的 `stage.py`。

## 6. 下载之后

```bash
python datasets/train/stage.py --dataset all --dry-run   # 先看会解压什么
python datasets/train/stage.py --dataset all             # 解压到 datasets/train/
python scripts/dataset/download/check_raw_datasets.py                     # 退出码 0 = 可用
```

- 解压规则、幂等/覆盖、`--skip-images` 等：见 [train/README.md](../train/README.md) §2；
- 体检退出码 `2`：有残缺序列（例如 GrandTour `2024-10-01-11-47-44` 只有 metadata，**已知不可用**）。

## 7. 注意事项

- TartanGround 单个场景有 ~1000 段序列，**必须**用 `--max-sequences-per-scene` 限流（smoke/small/medium 预设已内置上限）。
- GrandTour 个别 mission 可能只有 `metadata/`（没有 `hdr_front.tar`），下载器会打印 `[warn] ... unusable`；本仓库的 `2024-10-01-11-47-44` 就是这种情况。
- 下载中断可直接重跑：HuggingFace 快照会断点续传。
- 原始文件体积大，`.gitignore` 已忽略本目录下的数据；README 和脚本会正常入库。

## 8. 常见问题（下载）

| 现象 | 原因 / 处理 |
|---|---|
| `--preset smoke` 匹配出几十 GB | `--preset` 只限 scene 个数；TG 必须加 `--max-sequences-per-scene` |
| `--max-download-gb` 把增量补量中止了 | 它比较的是**匹配总量**，不是增量；按 §3.3 算好总量再填 |
| `2024-10-01-11-47-44` 不可用 | 只有 metadata、无图像；用 `python datasets/download/download.py --dataset grandtour --scenes 2024-10-01-11-47-44 --minimal --hf-mirror --yes` 补下 |
| 下载/解压后 checker 报 INCOMPLETE | 下载可能未完成，重跑同一命令（已存在按哈希跳过、`.incomplete` 续传）；单 scene 修复用 `--scenes <scene> --max-sequences-per-scene 30 --max-download-gb 0` |
| 磁盘不够 | 原始 + 解压 + shard ≈ 原始×3；先 `python scripts/ops/deploy/clean.py` 看占用，或调小 `--max-sequences-per-scene` |
| 想多进程/多窗口下载同一目录 | ❌ 会冲突并可能损坏 `.incomplete`；只保留一个下载进程 |

