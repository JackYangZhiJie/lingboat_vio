# 07 · 路线 A：公开数据集 → 训练 → 验收

> **详细参考 [datasets/README.md](../datasets/README.md)**。
> 路线 A = 用 TartanGround / GrandTour / TUM 等公开数据集训练学生模型；主流程以 `datasets/README.md` 为准，
> 详细操作分别见 `download/README.md`、`train/README.md`、`test/README.md`。

- **数据集一条龙（推荐从这里开始）**：[datasets/README.md](../datasets/README.md)
  - 下载与增量补量 → [datasets/download/README.md](../datasets/download/README.md) §2 / §3
  - 解压 / 体检 → [datasets/train/README.md](../datasets/train/README.md) §2
  - 造 shard → [datasets/train/README.md](../datasets/train/README.md) §4（A TartanGround / A2 TUM RGB-D / B GrandTour）
  - 建清单 / 训练 → [datasets/train/README.md](../datasets/train/README.md) §5
  - 测试与出图 → [datasets/test/README.md](../datasets/test/README.md) §3 / §5
- 教师 LingBot-Map 2.0 安装与权重：**[05 · LingBot-Map 2.0 setup](05_lingbot_map2_setup.md)**
- 数据集工作区（download / train / test）：**[11 · 数据集工作区](11_dataset_workspace.md)**
- 每个文件的含义：**[10 · 数据集文件说明](10_dataset_file_reference.md)**
- 数据集真值 vs 教师伪 GT（及 shard 转换校对）：**[12 · 标注一致性校验](12_annotation_consistency_check.md)**
- 路线 B（自采视频训练）：**[08 · 路线 B](08_flowB_own_videos_to_training.md)**
- 路线 C（单视频 → 里程计，**纯推理不过教师**）：**[09 · 路线 C](09_flowC_single_video_to_odometry.md)**
