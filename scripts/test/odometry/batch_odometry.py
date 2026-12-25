#!/usr/bin/env python3
"""Batch production run: many sequences -> one continuous trajectory each + a report.

`run_odometry.py` handles a single sequence (shard or image folder). Production
needs to sweep a whole validation split and get one comparable table, so this
script reuses the exact same engine and writes:

    <out-root>/<seq_name>/trajectory.{npz,csv,tum}  + trajectory_summary.json
    <out-root>/batch_summary.csv                   one row per sequence
    <out-root>/batch_summary.json                  aggregate + provenance

Usage:

  python scripts/test/odometry/batch_odometry.py \
      --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
      --manifest data/processed/val_manifest.json \
      --window 32 --stride 1 \
      --out-root outputs/odom/stage1_val --t-base-cam

  # or sweep a directory of shards
  python scripts/test/odometry/batch_odometry.py --ckpt ... --shard-dir data/processed --limit 20

Exit code: 0 always (a bad sequence is recorded with `error` in the report), so a
CI job can still collect partial results.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_ROOT / "scripts" / "test" / "eval"))

from lingbot_mono_vo.data.dataset import load_sequence  # noqa: E402
from lingbot_mono_vo.runtime import StreamingConfig, StreamingVO, save_trajectory, to_tum  # noqa: E402

from eval_se3_metric import evaluate_se3_metric  # noqa: E402
from run_odometry import git_commit, load_model, load_t_base_cam, sha256_of  # noqa: E402


def resolve_shards(args: argparse.Namespace) -> list[Path]:
    if args.manifest is not None:
        payload = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        entries = payload.get("sequences", payload if isinstance(payload, list) else [])
        paths = [Path(e["path"] if isinstance(e, dict) else e) for e in entries]
    else:
        paths = sorted(Path(args.shard_dir).glob(args.pattern))
    paths = [p for p in paths if p.is_file()]
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit("no shards found; check --manifest / --shard-dir / --pattern")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch streaming odometry over many sequences.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="e.g. data/processed/val_manifest.json")
    source.add_argument("--shard-dir", type=Path, help="Directory of .npz shards")
    parser.add_argument("--pattern", default="**/*.npz")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N sequences.")

    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--mode", choices=["window", "incremental"], default="window")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--t-base-cam", action="store_true")
    parser.add_argument("--calib", type=Path, default=Path("configs/camera_calib.yaml"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/odom/batch"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, _, train_cfg = load_model(args.model_config, args.train_config, args.ckpt, device)

    buckets = train_cfg["data"]["train_resolutions"]
    bucket = buckets[min(1, len(buckets) - 1)]
    hw = (
        int(args.height) if args.height is not None else int(bucket[0]),
        int(args.width) if args.width is not None else int(bucket[1]),
    )
    seq_caps = [
        int(stage["seq_len_end"])
        for stage in train_cfg.get("curriculum", {}).values()
        if isinstance(stage, dict) and "seq_len_end" in stage
    ]
    if seq_caps and args.window > max(seq_caps):
        print(f"[warn] window={args.window} exceeds trained seq_len ({max(seq_caps)})")

    cfg = StreamingConfig(window=args.window, stride=args.stride, hw=hw, mode=args.mode)
    vo = StreamingVO(model, cfg, device=device)
    T_base_cam = load_t_base_cam(args.calib) if args.t_base_cam else None
    if args.t_base_cam and T_base_cam is None:
        print("[warn] --t-base-cam ignored: camera.T_base_cam missing from the calib file")

    shards = resolve_shards(args)
    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"[batch] {len(shards)} sequence(s) -> {args.out_root}  window={cfg.window} stride={cfg.stride} hw={hw}")

    rows: list[dict] = []
    started = time.perf_counter()
    for index, shard in enumerate(shards, 1):
        name = shard.stem
        row: dict = {"sequence": name, "shard": str(shard), "frames": 0, "error": ""}
        try:
            data = load_sequence(shard)
            images = data["images"]
            intrinsics = data["intrinsics"].astype(np.float32)
            gt = data["pose_c2w_metric"].astype(np.float32)

            vo.reset()
            t0 = time.perf_counter()
            poses = vo.run_frames(images, intrinsics)
            elapsed = time.perf_counter() - t0

            metrics = evaluate_se3_metric(poses, gt)
            row.update(
                {
                    "frames": int(len(poses)),
                    "forwards": vo.forwards,
                    "wall_time_s": round(elapsed, 3),
                    "fps": round(len(poses) / elapsed, 2) if elapsed > 0 else 0.0,
                    "ate_se3_m": round(metrics["ate_se3_m"], 6),
                    "gt_length_m": round(metrics["gt_length_m"], 4),
                    "pred_length_m": round(metrics["pred_length_m"], 4),
                    "scale_error_pct": round(metrics["scale_error_pct"], 4),
                    "rpe_trans_m": round(metrics["rpe_trans_m"], 6),
                    "rpe_rot_deg": round(metrics["rpe_rot_deg"], 4),
                }
            )

            out_dir = args.out_root / name
            timestamps = np.arange(len(poses), dtype=np.float64) / args.fps
            extras: dict[str, np.ndarray] = {}
            if T_base_cam is not None:
                base = np.einsum(
                    "nij,jk->nik", poses.astype(np.float64), np.linalg.inv(T_base_cam)
                ).astype(np.float32)
                extras["pose_base2world_metric"] = base
                (out_dir).mkdir(parents=True, exist_ok=True)
                (out_dir / "trajectory_base.tum").write_text(to_tum(base, timestamps), encoding="utf-8")
            save_trajectory(
                poses,
                out_dir,
                timestamps,
                meta={"shard": str(shard), "window": cfg.window, "stride": cfg.stride, **metrics},
                extras=extras,
            )
            rel_err = metrics["ate_se3_m"] / max(metrics["gt_length_m"], 1e-6)
            row["rel_ate_pct"] = round(100.0 * rel_err, 3)
        except Exception as exc:  # keep going: one bad sequence must not kill the batch
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[fail] {name}: {row['error']}")
        rows.append(row)
        print(
            f"[{index}/{len(shards)}] {name}: "
            + (
                f"ATE={row.get('ate_se3_m', float('nan')):.4f} m  "
                f"scale={row.get('scale_error_pct', float('nan')):.2f} %  "
                f"rot={row.get('rpe_rot_deg', float('nan')):.3f} deg"
                if not row["error"]
                else row["error"]
            )
        )

    ok = [r for r in rows if not r["error"]]
    summary = {
        "ckpt": str(args.ckpt),
        "ckpt_sha256_16": sha256_of(args.ckpt),
        "git_commit": git_commit(Path(__file__).resolve().parents[3]),
        "window": cfg.window,
        "stride": cfg.stride,
        "canvas_hw": list(hw),
        "sequences": len(rows),
        "failed": len(rows) - len(ok),
        "total_wall_time_s": round(time.perf_counter() - started, 2),
        "median": {k: round(statistics.median([r[k] for r in ok]), 6) for k in
                   ("ate_se3_m", "scale_error_pct", "rpe_trans_m", "rpe_rot_deg", "rel_ate_pct")
                   if ok and all(k in r for r in ok)},
        "mean": {k: round(statistics.fmean([r[k] for r in ok]), 6) for k in
                 ("ate_se3_m", "scale_error_pct", "rpe_trans_m", "rpe_rot_deg", "rel_ate_pct")
                 if ok and all(k in r for r in ok)},
    }

    csv_path = args.out_root / "batch_summary.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path = args.out_root / "batch_summary.json"
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")

    print("\n=== batch summary (median over successful sequences) ===")
    for key, value in summary["median"].items():
        print(f"  {key:16s}: {value}")
    print(f"  sequences ok    : {len(ok)}/{len(rows)}")
    print(f"\n[out] {csv_path}\n[out] {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
