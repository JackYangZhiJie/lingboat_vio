# _template · 新增测试源模板

## 用法

```bash
cp -r datasets/test/_template datasets/test/<new_name>

# 1) 改 dataset.yaml：name / dataset / data.* / gt.* / model.out_dir / plots.dir
# 2) 改写本 README：来源、提供方、许可、引用、实测数字、已知限制
# 3) 验证
python datasets/test/<new_name>/plot_gt_odometry.py --no-plot
python datasets/test/<new_name>/plot_model_odometry.py --ckpt <best.pt> --no-plot
python datasets/test/plot_route_map.py <new_name> --ckpt <best.pt> --no-plot
```

## 一个合格测试源的检查表

- [ ] **独立**：不参与训练（不是 `train_manifest.json` 里的 shard）；
- [ ] **GT 可用**：自带真值并写明坐标系/频率/来源，或明确写"无 GT，仅定性"；
- [ ] **许可清楚**：README 写明 license 与 citation，商业使用有依据；
- [ ] **数据卡可执行**：`dataset.yaml` 路径都能在本机找到（或给出下载命令）；
- [ ] **两条脚本能跑**：`plot_gt_odometry.py` 与 `plot_model_odometry.py`（可加 `--no-plot` 快速验证）；
- [ ] **尺寸有理**：大文件引用不复制；`gt/`、`model/`、`frames/` 都在 `.gitignore` 中。

## 产物位置

```text
中间轨迹  datasets/test/<new_name>/gt/ + outputs/odom/<seq>/
最终图片  datasets/plots/test/<new_name>/{gt_odometry,model_odometry,route_map}.png
指标      datasets/plots/test/<new_name>/route_map_metrics.json
手动对比  datasets/plots/compare/<自定义名>.png（plot_trajectory.py，不参与验收）
```

## dataset.yaml 最少字段

```yaml
name: <new_name>
dataset: tartanground | grandtour | tum
data:
  raw_dir: <原始数据目录>
  shard: <可选的 .npz>
gt:
  kind: tartanground | tum | grandtour | shard | precomputed
  # precomputed: 直接给 gt.trajectory: path/to/trajectory.npz|.tum|.csv
  out_dir: datasets/test/<new_name>/gt
model:
  out_dir: outputs/odom/<seq>
teacher:
  trajectory: ""      # 教师伪 GT；没有就留空
plots:
  dir: datasets/plots/test/<new_name>
```
