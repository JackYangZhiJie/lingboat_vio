#!/usr/bin/env bash
# convert_and_train.sh — 一条龙：TartanGround 原始 zip -> 训练 shard -> 清单 -> 训练
#
# 步骤：
#   1) 按选段清单逐条 convert_tartan_gt.py（已完成的跳过；自动删除被中断写坏的半截 shard）
#   2) 测试源（datasets/test/*/dataset.yaml 的 data.shard）暂时挪出 data/processed，
#      重建 train/val 清单后再挪回（任何情况下都会挪回）
#   3) gpu_guard 自检 -> 启动 train_distill.py（日志写 logs/<stage>.log）
#
# 用法（建议放在 tmux 里跑）：
#   tmux new -s pipeline
#   bash scripts/train/run/convert_and_train.sh --select-file data/tg_60g_select.txt
#
# 常用选项：
#   --no-train            只转换 + 建清单，不训练
#   --fresh               训练前把已有 stage 输出改名备份，从头训
#   --stage2              转完接着 stage2（默认接 stage1 的 best.pt）
#   --holdout PATH        额外留出序列（可重复；.npz 路径或 data/processed 下的名字）
#   --val-ratio 0.2       train/val 划分比例
#
# 退出码：0 成功 / 2 参数或输入问题 / 3 转换失败 / 4 清单失败 / 5 GPU 自检失败

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python}"
SELECT_FILE="data/tg_60g_select.txt"
VAL_RATIO="0.2"
TRAIN_STAGE="stage1"
RESUME_FROM=""
RUN_TRAIN=1
FRESH=0
EXTRA_HOLDOUTS=()

usage() {
    cat <<'EOF'
用法: bash scripts/train/run/convert_and_train.sh [选项]

  --select-file PATH   选段清单（默认 data/tg_60g_select.txt，每行一个序列目录）
  --val-ratio FLOAT    val 比例（默认 0.2）
  --holdout PATH       额外留出的测试序列（可重复；.npz 路径或 data/processed 下的名字）
  --no-train           只转换 + 建清单，不启动训练
  --fresh              训练前把已有 stage 输出改名备份，从头训
  --stage1 | --stage2  训练阶段（默认 stage1；stage2 自动接 stage1 的 best.pt）
  --resume-from PATH   stage2 的起点权重（默认 outputs/gct_small_vo_v1/stage1/best.pt）
  -h, --help           显示本帮助
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --select-file) SELECT_FILE="${2:?--select-file 缺少值}"; shift 2 ;;
        --val-ratio)   VAL_RATIO="${2:?--val-ratio 缺少值}"; shift 2 ;;
        --holdout)     EXTRA_HOLDOUTS+=("${2:?--holdout 缺少值}"); shift 2 ;;
        --no-train)    RUN_TRAIN=0; shift ;;
        --fresh)       FRESH=1; shift ;;
        --stage1)      TRAIN_STAGE="stage1"; shift ;;
        --stage2)      TRAIN_STAGE="stage2"; shift ;;
        --resume-from) RESUME_FROM="${2:?--resume-from 缺少值}"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "[error] 未知参数: $1"; usage; exit 2 ;;
    esac
done

[ -f "$SELECT_FILE" ] || { echo "[error] 选段清单不存在: $SELECT_FILE"; exit 2; }
[ -d datasets/download/tartanground ] || { echo "[error] 找不到 datasets/download/tartanground"; exit 2; }
mkdir -p data/processed logs

# ---------------------------------------------------------------- 1. 预检
echo "[1/4] 预检已有 shard（删除被中断写坏的半截文件）"
"$PY" - "$SELECT_FILE" <<'PY'
import sys
from pathlib import Path

import numpy as np

NEED = {"images", "intrinsics", "pose_c2w_metric", "depth_metric", "depth_conf"}
select = Path(sys.argv[1])
out_dir = Path("data/processed")
bad = 0
for line in select.read_text(encoding="utf-8", errors="replace").splitlines():
    seq = line.strip()
    if not seq or "/." in seq:
        continue
    rel = seq.split("tartanground/", 1)[-1].lstrip("/")
    name = "tg_" + rel.replace("/", "_").lower()
    out = out_dir / f"{name}.npz"
    if not out.is_file():
        continue
    try:
        with np.load(out) as data:
            ok = NEED <= set(data.files)
    except Exception:
        ok = False
    if not ok:
        print(f"  [bad] 删除半截 shard: {out}")
        out.unlink()
        bad += 1
print(f"  [check] 清理 {bad} 个坏 shard")
PY

# ---------------------------------------------------------------- 2. 转换
echo "[2/4] 转换 shard（已存在且完整的自动跳过）"
converted=0
skipped=0
missing=0
while IFS= read -r seq || [ -n "$seq" ]; do
    seq="${seq%$'\r'}"
    [ -z "$seq" ] && continue
    case "$seq" in
        */.cache/*|.cache/*) continue ;;
    esac
    if [ ! -d "$seq" ]; then
        echo "  [warn] 目录不存在，跳过: $seq"
        missing=$((missing + 1))
        continue
    fi
    rel="${seq#*tartanground/}"
    name="tg_$(printf '%s' "$rel" | tr '/' '_' | tr 'A-Z' 'a-z')"
    out="data/processed/$name.npz"
    if [ -f "$out" ] || compgen -G "data/processed/${name}_p*.npz" > /dev/null; then
        skipped=$((skipped + 1))
        continue
    fi
    echo "  === $name"
    if ! "$PY" scripts/dataset/convert/convert_tartan_gt.py --seq-dir "$seq" --seq "$name"; then
        echo "[error] 转换失败: $seq"
        exit 3
    fi
    converted=$((converted + 1))
done < "$SELECT_FILE"
echo "  [convert] 新转 $converted，跳过 $skipped，缺失目录 $missing"
[ $((converted + skipped)) -gt 0 ] || { echo "[error] 清单里没有可用序列"; exit 3; }

# ---------------------------------------------------------------- 3. 清单
echo "[3/4] 重建 train/val 清单（测试源 shard 暂时挪出）"
HOLDOUT_DIR="data/holdout_npz"
mkdir -p "$HOLDOUT_DIR"

mapfile -t HOLDOUTS < <("$PY" - <<'PY'
# 复用 manage_shards.holdout_files，确保分片(_p1.._pN)和别名测试集不会泄漏进训练集。
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts/dataset/convert").resolve()))
from manage_shards import holdout_files, holdout_stems

for p in holdout_files(Path("data/processed"), holdout_stems()):
    print(str(p))
PY
)
for h in ${EXTRA_HOLDOUTS[@]+"${EXTRA_HOLDOUTS[@]}"}; do
    HOLDOUTS+=("$h")
done

moved=()
restore_holdouts() {
    local f base
    for f in ${moved[@]+"${moved[@]}"}; do
        base="$(basename "$f")"
        if [ -f "$HOLDOUT_DIR/$base" ]; then
            mv -f "$HOLDOUT_DIR/$base" "$(dirname "$f")/"
            echo "  [holdout] 挪回 $f"
        fi
    done
    moved=()
}
trap restore_holdouts EXIT

for h in ${HOLDOUTS[@]+"${HOLDOUTS[@]}"}; do
    [ -n "$h" ] || continue
    case "$h" in
        */*) p="$h" ;;
        *)   p="data/processed/$h" ;;
    esac
    if [ -f "$p" ]; then
        mv -f "$p" "$HOLDOUT_DIR/"
        moved+=("$p")
        echo "  [holdout] 暂时挪出 $p"
    fi
done

if ! "$PY" scripts/dataset/convert/build_manifest.py --npz-dir data/processed --val-ratio "$VAL_RATIO"; then
    echo "[error] build_manifest 失败"
    exit 4
fi
restore_holdouts
trap - EXIT

"$PY" - <<'PY'
import json
import sys
from pathlib import Path


def count(path):
    try:
        return len(json.loads(Path(path).read_text(encoding="utf-8"))["sequences"])
    except Exception:
        return 0


train = count("data/processed/train_manifest.json")
val = count("data/processed/val_manifest.json")
print(f"[manifest] train={train} val={val}")
if train < 2:
    sys.exit("[error] 训练 shard 太少（<2），先看上面的 [skip]/[bad] 日志")
if val < 1:
    print("[warn] val 为空，训练时会用训练集兼任验证")
PY

# ---------------------------------------------------------------- 4. 训练
if [ "$RUN_TRAIN" = 0 ]; then
    echo "[4/4] --no-train：跳过训练。下一步："
    echo "      python scripts/train/run/train_distill.py --stage $TRAIN_STAGE --log-file logs/$TRAIN_STAGE.log"
    exit 0
fi

echo "[4/4] GPU 自检 -> 启动训练"
if ! "$PY" scripts/ops/check/gpu_guard.py; then
    echo "[error] GPU 自检未通过（掉卡/温度/显存占用），先排查再训练"
    exit 5
fi

OUT_DIR="outputs/gct_small_vo_v1/$TRAIN_STAGE"
if [ "$FRESH" = 1 ] && [ -d "$OUT_DIR" ]; then
    BAK="${OUT_DIR}_bak_$(date +%Y%m%d_%H%M%S)"
    mv "$OUT_DIR" "$BAK"
    echo "  [fresh] 旧输出已备份: $BAK"
fi

if [ "$TRAIN_STAGE" = "stage2" ] && [ -z "$RESUME_FROM" ]; then
    RESUME_FROM="outputs/gct_small_vo_v1/stage1/best.pt"
fi
extra=()
if [ -n "$RESUME_FROM" ]; then
    extra=(--resume "$RESUME_FROM")
fi

echo "  [train] stage=$TRAIN_STAGE log=logs/$TRAIN_STAGE.log"
echo "  [train] 另开终端: tail -f logs/$TRAIN_STAGE.log"
exec "$PY" scripts/train/run/train_distill.py --stage "$TRAIN_STAGE" \
    --log-file "logs/$TRAIN_STAGE.log" ${extra[@]+"${extra[@]}"}
