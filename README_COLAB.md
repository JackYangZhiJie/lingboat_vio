# LingBot-Mono-VO — Google Colab 训练迁移独立项目 (`lingbot_mono_vo_colab`)

本项目是与原项目 `../lingbot_mono_vo` 同级的**独立纯净代码仓库**，包含全量 `lingbot_mono_vo` 核心代码以及针对 Google Colab（T4 / L4 / A100 / H100）训练与 Google Drive 持久化续训的完整适配。原 `../lingbot_mono_vo` 目录保持只读不动。

## 核心 Colab 适配能力

1. **跨机器便携 Manifest（`src/lingbot_mono_vo/data/dataset.py`）**：
   - `read_manifest_paths()` 自动将失效的跨机器绝对路径回退至同目录分片，直接复用本机 `train_manifest.json`（110 条）与 `val_manifest.json`（27 条），保证 train/val 划分零变化。
2. **多卡型自适应配置（`scripts/ops/deploy/colab_configure.py`）**：
   - 自动检测 Colab 分配到的 GPU 型号、Compute Capability、显存、主机 RAM 与 PyTorch 版本，生成 `configs/train_distill_colab.yaml`，始终保持 Stage 2 有效 batch = `8` 与本地 RTX 5070 Ti 数学等价：
     - **T4 (16 GB, `sm_75`)**：`fp16 + GradScaler`、关闭 `FlexAttention`、`max_vram_gb=14`、`1×8`、`chunk=12`、`save_every=250`、`workers=2`（≤16 GB RAM）。
     - **L4 (24 GB, `sm_89`)**：`bf16`、`compiled FlexAttention`、`max_vram_gb=21`、`1×8`、`chunk=28`、`workers=4`。
     - **A100 40 GB (`sm_80`)**：`bf16`、`compiled FlexAttention`、`max_vram_gb=36`、`2×4`、`chunk=48`、`workers=6`。
     - **A100/H100 80 GB**：`bf16`、`compiled FlexAttention`、`max_vram_gb=72`、`4×2`、`chunk=96`、`workers=6`。
3. **原子保存与 Drive 实时断点同步（`scripts/train/run/train_distill.py`）**：
   - `safe_torch_save()` 改为 `.tmp -> os.replace()` 原子替换，防止 Colab 突然断连写坏 `latest.pt`。
   - 新增 `--sync-dir <Google Drive 目录>`：每次保存、刷新 `best.pt` 或收到 `SIGINT`/`SIGTERM` 时，将 `latest.pt`、`best.pt`、`run_state.json` 与 `stage2.log` 原子镜像至 Drive（恒定占用约 `1.3 GB`，`step_*.pt` 留在本地 SSD）。
   - 自动检测非 BF16 卡并启用 `torch.amp.GradScaler`，支持从原 BF16 Stage 2 断点平滑续训。

---

## 快速迁移步骤

### 1. 推送本新项目至 Git 仓库（例如新建 GitHub 私有库）

```bash
cd /home/root/lingbot_mono_vo_colab
git remote add origin https://github.com/<你的用户名>/lingbot_mono_vo_colab.git
git push -u origin main
```

### 2. 在本地服务器暂停 Stage 2 并上传 41.5 GB 资产到 Google Drive

1. 优雅停止原项目正在运行的 Stage 2 训练（确保 `latest.pt` 完整落盘）：
   ```bash
   pgrep -af train_distill.py
   kill -TERM <PID>
   ```
2. 在本项目中运行只读校验并生成上传命令（默认自动扫描同级 `../lingbot_mono_vo`）：
   ```bash
   python scripts/ops/deploy/prepare_colab_bundle.py --check-only
   # 如需生成带 SHA-256 校验清单：
   python scripts/ops/deploy/prepare_colab_bundle.py --write-manifest colab_upload_manifest.json
   ```
3. 按脚本输出的 `rclone copy`（服务器直传 Drive）或 `rsync`（经本机 Drive Desktop 中转）命令，将以下三部分上传至 Google Drive 的 `MyDrive/lingbot_mono_vo/`：
   - `data/processed/`（137 个 `.npz` + `train_manifest.json` + `val_manifest.json` + `manifest_index.json`，约 `40 GB`）
   - `weights/dinov2_vits14_reg4_pretrain.pth`（`85 MB`）
   - `outputs/gct_small_vo_v1/stage2/{latest.pt,best.pt,run_state.json}`（约 `1.25 GB`）

### 3. 在 Google Colab 启动训练

- **新一代 `RelVO-E2E`（推荐，纯端到端帧间相对位姿 + 两阶段去旋转神经相关体，专为机械狗原地自旋与 180° 急转设计）**：
  - 直接在 Colab 打开 `notebooks/colab_train_relvo_e2e.ipynb`：
    `https://colab.research.google.com/github/JackYangZhiJie/lingboat_vio/blob/main/notebooks/colab_train_relvo_e2e.ipynb`
  - 复用 Google Drive 已有 137 个 `.npz` 分片与 `dinov2_vits14_reg4_pretrain.pth`，自动执行 `Stage 1 (20k) -> Stage 2 (30k)` 并独立保存在 `Drive/lingbot_mono_vo/outputs/relvo_e2e_v1/`（不覆盖 v1 断点）。
- **旧版 v1 `GCT-Small-VO` Stage 2 续训**：
  1. 在 Colab 打开 `notebooks/colab_train_stage2.ipynb`（可直接从 GitHub 导入或上传至 Drive 打开）。
2. 在左侧钥匙图标 **Secrets** 中添加：
   - `GIT_REPO_URL`：`https://github.com/<你的用户名>/lingbot_mono_vo_colab.git`
   - `GIT_TOKEN`：私有仓库的 Personal Access Token（公开仓库可不填）
3. 顶部选择 GPU 运行时（推荐 **L4** 或 **A100**），点击 **`Runtime -> Run all`**。
4. 观察 Cell 6 输出确认：
   - `[resume] Loaded outputs/gct_small_vo_v1/stage2/latest.pt (step=XXXX, ...)`（与本地停止步数一致）
   - `wait < 5%`、`oom=0`

> **重要提醒**：续训 Stage 2 时**切勿手动给 `train_distill.py` 传 `--resume`**（传 `--resume` 会触发跨阶段热启动并清空优化器与 step 计数）。Notebook 已配置为依赖 `auto_resume: true` 自动无损续训。
