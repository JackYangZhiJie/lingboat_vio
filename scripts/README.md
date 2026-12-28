# `scripts/` 模块化目录说明

所有脚本按 **业务域 → 功能子类** 两级目录组织，每个叶子目录仅包含 2–8 个同类脚本，便于快速定位和维护：

```text
scripts/
├── dataset/                    # 数据集全流程
│   ├── download/               # 下载与原始数据完整性体检
│   │   ├── download_datasets.py
│   │   ├── download_all_server.sh
│   │   ├── fetch_tum_samples.py
│   │   └── check_raw_datasets.py
│   ├── frames/                 # 抽帧与帧序列切段
│   │   ├── extract_dataset_frames.py
│   │   ├── extract_frames.py
│   │   └── split_frames.py
│   ├── convert/                # Shard 转换、GT 导出、清单与流水线编排
│   │   ├── convert_tartan_gt.py
│   │   ├── convert_tum.py
│   │   ├── convert_v2_npz.py
│   │   ├── export_gt_trajectory.py
│   │   ├── make_smoke_shard.py
│   │   ├── manage_shards.py
│   │   ├── build_manifest.py
│   │   └── prepare_all.py
│   ├── teacher/                # 教师伪 GT 生成、探针与分片拼接
│   │   ├── run_teacher.py
│   │   ├── extract_teacher_gt.py      # [LEGACY v1]
│   │   ├── probe_v2_repo.py
│   │   ├── inspect_teacher_poses.py
│   │   └── stitch_trajectories.py
│   └── validate/               # GT vs 教师校验、报告与训练区绘图辅助
│       ├── check_teacher_vs_dataset_gt.py
│       ├── report_teacher_vs_gt.py
│       ├── verify_annotation_consistency.py
│       └── dataset_train_tools.py
├── train/                      # 训练全流程
│   ├── run/                    # 训练入口、显存探测与一键转换训练
│   │   ├── train_distill.py
│   │   ├── train_vram_probe.py
│   │   └── convert_and_train.sh
│   ├── monitor/                # 训练验收与瓶颈诊断
│   │   ├── check_train_status.py
│   │   └── diagnose_vo_bottleneck.py
│   └── model/                  # 权重下载、主干校验与端侧 ONNX 导出
│       ├── download_weights.py
│       ├── verify_backbone.py
│       └── export_edge.py
├── test/                       # 测试、推理与可视化
│   ├── odometry/               # 流式里程计与视频端到端包装
│   │   ├── run_odometry.py
│   │   ├── batch_odometry.py
│   │   ├── video_to_odometry.py
│   │   ├── auto_odometry.py
│   │   └── calibration_config.py
│   ├── eval/                   # 序列推理与严格 SE(3) 评测
│   │   ├── infer_sequence.py
│   │   ├── eval_se3_metric.py
│   │   └── _tmp_rott.py
│   └── plot/                   # 轨迹与总路线图绘制
│       ├── plot_trajectory.py
│       ├── plot_route_map.py
│       └── dataset_test_tools.py
├── webui/                      # 本地 WebUI（前后端分离）
│   ├── backend/                # HTTP 服务、工作区扫描、命令白名单、任务锁、标定读写
│   │   ├── server.py
│   │   ├── actions.py
│   │   ├── workspace.py
│   │   ├── jobs.py
│   │   ├── config_io.py
│   │   └── common.py
│   └── frontend/               # 静态前端资源
│       ├── index.html
│       ├── styles.css
│       └── app.js
└── ops/                        # 运维与部署
    ├── check/                  # 环境与 GPU 健康体检
    │   ├── doctor.py
    │   └── gpu_guard.py
    └── deploy/                 # 清理、源码打包、服务器同步与 RelVO-E2E 推理服务
        ├── clean.py
        ├── pack_source.py
        ├── deploy_source.ps1
        ├── deploy_source.cmd
        ├── relvo_server.py
        ├── start_relvo_server.sh
        └── run_relvo.sh
```

## 常用入口

- **启动 RelVO-E2E 推理服务 + 教师对比网页**：`./scripts/ops/deploy/start_relvo_server.sh [start|restart|stop|status|logs]`（默认 `http://<server>:8765`）
- **启动 WebUI（工作台）**：`python scripts/webui/backend/server.py --open`（服务器建议 `--host 0.0.0.0 --port 8766`）
- **环境体检**：`python scripts/ops/check/doctor.py`
- **GPU 自检**：`python scripts/ops/check/gpu_guard.py`
- **原始数据集体检**：`python scripts/dataset/download/check_raw_datasets.py`
- **批量管理 shard**：`python scripts/dataset/convert/manage_shards.py`
- **构建清单**：`python scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio 0.2`
- **蒸馏训练**：`python scripts/train/run/train_distill.py --stage stage1`
- **训练验收**：`python scripts/train/monitor/check_train_status.py --stage stage1`
- **瓶颈诊断**：`python scripts/train/monitor/diagnose_vo_bottleneck.py --stage stage1`
- **单视频里程计**：`python scripts/test/odometry/video_to_odometry.py <video> --ckpt <best.pt>`
- **严格 SE(3) 评测**：`python scripts/test/eval/eval_se3_metric.py --pred-npz <pred.npz> --gt-npz <gt.npz>`
