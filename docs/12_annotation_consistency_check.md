# 12 · 数据集真值 vs 教师伪值校验

> 验证**原始数据集真值**（TartanGround `pose_<cam>.txt` / `metadata.zip`）与**教师输出**（`<teacher>/outputs/<seq>/*.npz` 的 `poses_c2w`）是否一致，并产出**一目了然的可视化报告**。
> 默认在**项目根目录**执行（Windows 可用 `.venv\Scripts\python.exe` 代替 `python`）。

## 1. 工具分工

| 脚本 | 用途 | 是否需要原始数据集 |
| :--- | :--- | :---: |
| `scripts/dataset/validate/check_teacher_vs_dataset_gt.py` | **首选**：对比原始 GT ↔ 教师伪值（Sim(3) 对齐 + 切片帧映射 + 可一键出可视化报告） | 是 |
| `scripts/dataset/validate/report_teacher_vs_gt.py` | 把已有 JSON + 41 列逐帧 CSV 离线渲染为 HTML / Markdown / 图表 / 精简 CSV | 否 |
| `scripts/dataset/validate/verify_annotation_consistency.py` | 全链路重型审计（教师 / shard / 学生轨迹 / 深度 / 内参 / manifest / 切片组） | 视模式 |

---

## 2. 最常用命令

```bash
# 1) 推荐：一键生成可视化报告包（双击 reports/.../index.html 即看）
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py \
  --seq tg_abandonedcable_diff_p1001_teacher \
  --report-dir reports/teacher_vs_gt_p1001

# 2) 切片组：--seq 传 base（对应 outputs/<base>_p1..pK/，不要只填 _p1）
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --report-dir reports/tg_x

# 3) 自动找不到原始 GT 时显式指定（也支持导出好的 .npz / .csv 整段 1:1 对比）
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py \
  --seq tg_abandonedcable_p1000 \
  --gt-dir datasets/train/tartanground/AbandonedCable/Data_diff/P1000

# 4) 快速抽样 / 终端紧凑输出
python scripts/dataset/validate/check_teacher_vs_dataset_gt.py --seq tg_x --sample 200 --brief

# 5) 离线重新渲染报告（只需已有 JSON + CSV，无需原始数据集）
python scripts/dataset/validate/report_teacher_vs_gt.py \
  --json reports/teacher_vs_gt_p1001/data/report.json \
  --csv reports/teacher_vs_gt_p1001/data/per_frame_full.csv \
  --out-dir reports/teacher_vs_gt_p1001
```

### `--seq` 填什么
- 填 `<teacher>/outputs/` 下的**目录名**（不要路径、不要 `.npz`）。
- 末尾带 `_teacher` 会自动去掉再匹配原始 TartanGround 序列。
- 省略 `--seq` 等价于扫描全部教师输出；找不到原始 GT 的（如自拍视频）会 `[SKIP]`（不算失败）。
- 不确定名字时运行：`ls ../lingbot-map-v2/outputs/`。

### 常用参数

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--seq` | 全部 | 教师输出目录名或切片 base（支持多个 / 逗号分隔） |
| `--report-dir` | 无 | **推荐**：输出完整可视化报告包（见 §3） |
| `--gt-dir` / `--gt-npz` / `--gt-csv` | 自动搜索 | 显式指定原始 GT 序列目录或导出的整段轨迹 |
| `--gt-root` | `datasets/train` 等 | 原始数据集搜索根目录 |
| `--teacher-root` | `../lingbot-map-v2` | 教师仓库或 `outputs` 目录 |
| `--camera` | `lcam_front` | TartanGround 相机名 |
| `--fps` | `0`（自动） | `0` = 读取 `metadata.json` 的 `time_step`（缺失按 10 Hz） |
| `--sample` | `0`（全量） | `N` 最多 N 帧；`0<f<1` 比例（帧映射仍用全量） |
| `--max-ate-ratio` / `--max-rot-deg` | `0.05` / `5.0` | PASS 门槛：ATE RMSE / GT 路径 ≤ 5%、平均朝向 ≤ 5° |
| `--out` / `--csv` / `--export-dir` | 无 | 单独导出 JSON / 41 列逐帧表 / 标准轨迹 CSV |
| `--brief` | 关 | 终端打印紧凑单行摘要 |

---

## 3. 报告产物结构与解读

使用 `--report-dir <dir>` 后目录保持清爽，原始大数据统一归档到 `data/`：

```text
<dir>/
  index.html                  # 双击即看：内嵌图表、KPI 卡片、自动风险诊断、分段表、关键帧表
  SUMMARY.md                  # 简洁 Markdown 摘要（适合 VS Code / Git 预览）
  charts/
    <stem>_01_trajectory.png       # 俯视轨迹（颜色=位置误差）+ Z 高程变化
    <stem>_02_errors_timeline.png  # 位置 / 朝向（含 R_pos 对比）/ 速度时间轴
    <stem>_03_segments_dist.png    # 分段路径长度比（抖动诊断）+ 误差 CDF
  data/
    per_frame_compact.csv     # 14 列精简逐帧表（Excel 友好，含异常标签）
    per_frame_full.csv        # 41 列完整对照表（供脚本二次分析）
    report.json               # 完整结构化 JSON
    std/                      # 标准 trajectory.csv（GT / 教师原始 / 教师对齐，自动避免 _teacher_teacher_）
```

### 关键指标怎么看
- **`scale`**：把教师任意单位换算到 GT 米制的拟合倍数，**不是误差**。
- **位置误差 (`ATE RMSE`)**：Sim(3) 对齐后的相机中心 **RMSE（均方根误差，综合平均偏离，对大误差更敏感）** 及占 GT 路径百分比（判定门槛 ≤ 5%）。
- **位置 `P95`（95% 分位误差）**：把所有帧误差从小到大排序后第 95% 处的值（即 **95% 的帧误差都不超过它**），用来看绝大多数帧的上限表现、过滤个别尖峰帧。
- **朝向误差**：全局旋转对齐 `R_ori` 后的平均/最大姿态夹角（判定门槛平均 ≤ 5°）；报告同时给出 `R_pos vs R_ori` 夹角以及统一使用单一 Sim(3) `R_pos` 时的误差，用于暴露位置与朝向对齐是否出现偏离。
- **路径长度比**：`对齐后教师总里程 / GT 总里程`。若明显 `> 1.0×`（例如 `1.12×`）而起终点位移一致，说明存在逐帧高频抖动。
- **静止帧速度**：GT 单步 `< 1 cm` 帧上教师对齐后的平均速度（仅作诊断，不参与 PASS/FAIL）。
- **时间轴**：教师无独立时间戳，按图片内容哈希绑定到匹配的 GT 帧时间。

---

## 4. 切片与退出码

- **切片支持**：`outputs/<base>_p1..pK/` 会按图片内容哈希映射到各自原始 GT 子区间，每片独立做 Sim(3) 对齐，并汇总覆盖率与段间重叠帧数。片号必须连续 `p1..pK`，且整段与切片目录不能共存。
- **退出码**：`0` = 无 FAIL（SKIP 不算失败）；`1` = 至少一个 FAIL；`2` = 参数错误或未找到教师输出。

---

## 5. 全链路审计（可选）

需要同时校验 shard schema、深度、内参、manifest、学生 `trajectory.*` 时使用：

```bash
python scripts/dataset/validate/verify_annotation_consistency.py \
  --data-root . --teacher-root ../lingbot-map-v2 \
  --seq seq_0001 --sample 200 \
  --out reports/annotation_consistency/report.json
```

---

## 6. 常见报错排查

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| `[SKIP] 没有找到对应的原始 TartanGround 序列` | 不在默认搜索目录、名字不匹配或为自拍视频 | 加 `--gt-dir <原始序列目录>`；自拍视频跳过正常 |
| `[FAIL] ATE/GT > 5%` | 轨迹形状/漂移异常，或帧映射/序列选错 | 查看 `index.html` 轨迹图与 `gt[a..b]` 帧范围 |
| `[FAIL] rot mean > 5°` | `C2W/W2C` 约定错误或局部旋转漂移 | 检查教师 `manifest.json` 的 `pose_convention` 与时间轴图 |
| `无法把教师帧按内容匹配回原始图片` | 帧被重新编码或 `--gt-dir` 指错序列 | 使用原图字节抽帧并核对 `--gt-dir` |
| `找不到教师输入帧文件` | `data/frames/<seq>/` 已删且 `image_paths` 失效 | 保留帧目录后重跑 |
| `slice numbering not contiguous` | 切片缺号/重号 | 补齐或清理异常分片 |
