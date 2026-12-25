#!/usr/bin/env python3
"""Measure peak VRAM for candidate batch/checkpoint settings and recommend one.

The probe runs REAL forward/backward/optimizer steps on the training manifest at the
worst-case shape of the selected stage (``seq_len_end`` x largest resolution bucket),
so the recommendation matches actual training instead of guesswork.

Examples
--------
    python scripts/train/run/train_vram_probe.py --target-gb 13
    python scripts/train/run/train_vram_probe.py --target-gb 14 --chunks 48,56,64,72,80 --batches 8 --hw 280x504
    python scripts/train/run/train_vram_probe.py --target-gb 14 --batches 1,2,4,8 --modes on,off
    python scripts/train/run/train_vram_probe.py --stage stage2 --seq-len 64 --batches 1,2

Notes
-----
* Nothing is written to outputs/; the probe uses throwaway models and prints a table
  plus a YAML snippet to paste into ``configs/train_distill.yaml``.
* With ``use_compiled_flex_attention: true`` the first iteration compiles (slow);
  timing rows are measured after a warmup step.
* Choose a peak ~1.5-2 GB below the card limit (e.g. 14 GB on 16 GB) so validation,
  fragmentation and other processes cannot OOM a long run. 12-13 GB is the recommended
  comfort zone on a 16 GB card.
* 显存的主旋钮是 ``backbone_frame_chunk_size``：backward 会重算一个 chunk，那个 chunk
  的激活就是峰值；batch 主要影响算力/耗时，几乎不改变峰值。用 ``--chunks`` 扫描逼近目标。
* Exit codes: 0 ok / 2 CUDA unavailable or bad arguments / 3 no candidate fits.
"""

from __future__ import annotations

import argparse
import copy
import gc
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parents[2]
for p in (str(SCRIPTS), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# `train_distill` is a sibling script, not an installed package; the isort section
# differs between the CLI and the editor, so pin this block explicitly.
from lingbot_mono_vo.data.dataset import FoldbackSequenceDataset
from lingbot_mono_vo.losses.vo_loss import CompositeVOLoss, VOLossConfig
from train_distill import apply_stage_overrides, build_model_from_yaml, load_yaml


def _parse_batches(text: str) -> list[int]:
    values = sorted({int(x) for x in text.split(",") if x.strip()})
    if not values or values[0] < 1:
        raise SystemExit("[error] --batches 需要正整数，如 1,2,4,8")
    return values


def _parse_hw(text: str) -> tuple[int, int]:
    h, _, w = text.lower().partition("x")
    if not (h.isdigit() and w.isdigit()):
        raise SystemExit(f"[error] --hw 需要 HxW，如 280x504（收到 {text!r}）")
    return int(h), int(w)


def _worst_resolution(train_cfg: dict) -> tuple[int, int]:
    buckets = [tuple(int(v) for v in hw) for hw in train_cfg["data"]["train_resolutions"]]
    return max(buckets, key=lambda hw: hw[0] * hw[1])


def _build_loss(train_cfg: dict, model_cfg: dict) -> CompositeVOLoss:
    loss_cfg = train_cfg["loss"]
    return CompositeVOLoss(
        VOLossConfig(
            lambda_abs_pose=loss_cfg["lambda_abs_pose"],
            lambda_rel_pose=loss_cfg["lambda_rel_pose"],
            lambda_rel_trans=loss_cfg["lambda_rel_trans"],
            pure_rot_trans_weight=loss_cfg["pure_rot_trans_weight"],
            pure_rot_thresh_m=loss_cfg["pure_rot_thresh_m"],
            lambda_depth=loss_cfg["lambda_depth"],
            lambda_token_distill=loss_cfg["lambda_token_distill"],
            local_window=model_cfg["model"]["memory"]["local_window"],
            iter_weights=loss_cfg["iter_weights"],
        )
    )


def _probe_one(
    model_cfg: dict,
    train_cfg: dict,
    stage_cfg: dict,
    *,
    seq_len: int,
    hw: tuple[int, int],
    batch: int,
    use_ckpt: bool,
    chunk: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float | str]:
    cfg = copy.deepcopy(train_cfg)
    cfg["hardware"]["use_gradient_checkpoint"] = use_ckpt
    if chunk > 0:
        cfg["hardware"]["backbone_frame_chunk_size"] = chunk

    model = build_model_from_yaml(model_cfg, cfg).to(device)
    model.train()

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": stage_cfg["lr_backbone"]},
            {"params": other_params, "lr": stage_cfg["lr_other"]},
        ],
        weight_decay=stage_cfg["weight_decay"],
    )
    criterion = _build_loss(train_cfg, model_cfg)

    dataset = FoldbackSequenceDataset(
        manifest_path=cfg["data"]["train_manifest"],
        seq_len=seq_len,
        target_hw=hw,
        strides=[int(s) for s in cfg["data"]["foldback_strides"]],
        is_train=True,
        augment_cfg=cfg["data"].get("augmentation"),
        seed=int(cfg.get("experiment", {}).get("seed", 42)),
    )
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    win_lo, win_hi = stage_cfg["local_window_range"]

    def run_step(data: dict[str, torch.Tensor]) -> None:
        data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
        local_win = random.randint(int(win_lo), int(win_hi))
        with torch.amp.autocast("cuda", enabled=True, dtype=dtype):
            outputs = model(data["images_5ch"], local_window=local_win, run_depth=True)
            losses = criterion(outputs, data)
            loss = losses["loss_total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    try:
        it = iter(loader)

        def next_batch():
            nonlocal it
            try:
                return next(it)
            except StopIteration:
                it = iter(loader)
                return next(it)

        run_step(next_batch())  # warmup: flex-attention compile + allocator growth
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        timed = 0
        t0 = time.time()
        for _ in range(steps):
            run_step(next_batch())
            timed += 1
        torch.cuda.synchronize()
        sec_per_step = (time.time() - t0) / max(timed, 1)
        return {
            "status": "ok",
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "sec_per_step": sec_per_step,
        }
    except torch.cuda.OutOfMemoryError:
        return {"status": "OOM"}
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return {"status": "OOM"}
        return {"status": f"ERROR: {exc}"}
    finally:
        # 释放闭包引用后再清 allocator；不用 del（Ruff 会把它当作用域内未定义）
        model = optimizer = criterion = dataset = loader = None
        gc.collect()
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe peak VRAM for training configs.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    parser.add_argument("--target-gb", type=float, default=13.0,
                        help="目标峰值显存上限（默认 13；16GB 卡推荐 12-13，留 ~3GB 余量）")
    parser.add_argument("--batches", default="1,2,4,8", help="候选微批次，逗号分隔")
    parser.add_argument("--chunks", default="32,48,64,72,80",
                        help="候选 backbone_frame_chunk_size，逗号分隔（显存主旋钮）")
    parser.add_argument("--modes", default="on,off",
                        help="on=用梯度检查点，off=不用（吃显存换速度）；逗号分隔")
    parser.add_argument("--seq-len", type=int, default=0, help="0 = 用该 stage 的 seq_len_end")
    parser.add_argument("--hw", default="", help="HxW；默认用最大分辨率 bucket")
    parser.add_argument("--chunk", type=int, default=0,
                        help="只测这一个 chunk（兼容旧用法；0 = 用 --chunks）")
    parser.add_argument("--steps", type=int, default=2, help="每个候选计时步数（不含 warmup）")
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    if not torch.cuda.is_available():
        print("[error] CUDA 不可用：本脚本需要在训练用的 GPU 机器上跑")
        return 2

    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)
    stage_cfg = train_cfg["curriculum"][args.stage]
    train_cfg = apply_stage_overrides(train_cfg, stage_cfg)
    stage_cfg = train_cfg["curriculum"][args.stage]

    seq_len = int(args.seq_len or stage_cfg["seq_len_end"])
    hw = _parse_hw(args.hw) if args.hw else _worst_resolution(train_cfg)
    batches = _parse_batches(args.batches)
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    if any(m not in ("on", "off") for m in modes):
        print("[error] --modes 只能是 on / off")
        return 2

    device = torch.device("cuda")
    dtype = torch.bfloat16 if train_cfg["hardware"]["precision"] == "bf16" else torch.float16
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    if args.chunk > 0:
        chunks = [int(args.chunk)]
    else:
        chunks = sorted({int(x) for x in args.chunks.split(",") if x.strip()})
    if not chunks or chunks[0] < 1:
        print("[error] --chunks 需要正整数，如 16,24,32")
        return 2

    print(
        f"[probe] gpu={torch.cuda.get_device_name(0)} total={total_gb:.1f}GB "
        f"target={args.target_gb:.1f}GB stage={args.stage} "
        f"seq_len={seq_len} hw={hw[0]}x{hw[1]}"
    )
    print(f"[probe] chunks={chunks} batches={batches} modes={modes} steps={args.steps} (+1 warmup)")

    rows: list[dict[str, object]] = []
    for mode in modes:
        use_ckpt = mode == "on"
        for chunk in chunks:
            for batch in batches:
                print(f"[run ] ckpt={mode:3s} chunk={chunk:3d} batch={batch} ...", flush=True)
                result = _probe_one(
                    model_cfg,
                    train_cfg,
                    stage_cfg,
                    seq_len=seq_len,
                    hw=hw,
                    batch=batch,
                    use_ckpt=use_ckpt,
                    chunk=chunk,
                    steps=max(1, args.steps),
                    device=device,
                    dtype=dtype,
                )
                result.update({"mode": mode, "chunk": chunk, "batch": batch})
                rows.append(result)
                if result["status"] == "ok":
                    print(
                        f"       peak_reserved={result['peak_reserved_gb']:.2f}GB "
                        f"peak_allocated={result['peak_allocated_gb']:.2f}GB "
                        f"{result['sec_per_step']:.2f}s/step"
                    )
                else:
                    print(f"       {result['status']}")
                    if result["status"] == "OOM":
                        break  # larger batches at this (mode, chunk) won't fit either

    ok_rows = [r for r in rows if r["status"] == "ok"]
    if not ok_rows:
        print("\n[error] 所有候选都 OOM；先把 chunk 调小（如 16）或 batch 用 1 再试")
        return 3

    print("\n=== 结果 ===")
    print(
        f"{'ckpt':5s} {'chunk':>5s} {'batch':>5s} {'peak_reserved':>14s} "
        f"{'peak_allocated':>15s} {'s/step':>8s} {'samples/s':>9s}"
    )
    for r in rows:
        if r["status"] == "ok":
            sps = int(r["batch"]) / max(float(r["sec_per_step"]), 1e-9)
            print(
                f"{r['mode']!s:5s} {int(r['chunk']):5d} {int(r['batch']):5d} "
                f"{float(r['peak_reserved_gb']):13.2f}G {float(r['peak_allocated_gb']):14.2f}G "
                f"{float(r['sec_per_step']):7.2f}s {sps:8.2f}"
            )
        else:
            print(
                f"{r['mode']!s:5s} {int(r['chunk']):5d} {int(r['batch']):5d} "
                f"{r['status']!s:>14s}"
            )

    fitting = [r for r in ok_rows if float(r["peak_reserved_gb"]) <= args.target_gb]
    if not fitting:
        best = min(ok_rows, key=lambda r: float(r["peak_reserved_gb"]))
        print(
            f"\n[warn] 没有一个候选 ≤ {args.target_gb:.1f}GB；最小峰值是 "
            f"ckpt={best['mode']} chunk={best['chunk']} batch={best['batch']} "
            f"({float(best['peak_reserved_gb']):.2f}GB)"
        )
        return 3

    def throughput(r: dict[str, object]) -> float:
        return int(r["batch"]) / max(float(r["sec_per_step"]), 1e-9)

    # 装得下的前提下吞吐最高；吞吐接近时优先更小 chunk（更安全）
    fitting.sort(key=lambda r: (throughput(r), -int(r["chunk"])), reverse=True)
    choice = fitting[0]
    batch = int(choice["batch"])
    chunk = int(choice["chunk"])
    accum = max(1, round(8 / batch))
    print(
        f"\n[recommend] ckpt={choice['mode']} chunk={chunk} batch={batch} "
        f"(peak {float(choice['peak_reserved_gb']):.2f}GB, {float(choice['sec_per_step']):.2f}s/step, "
        f"{throughput(choice):.2f} samples/s)"
    )
    print("把下面几行填进 configs/train_distill.yaml：\n")
    print(f"curriculum:\n  {args.stage}:")
    print(f"    batch_size: {batch}")
    print(f"    grad_accum_steps: {accum}   # 有效 batch = {batch} x {accum} = {batch * accum}")
    print(f"    backbone_frame_chunk_size: {chunk}   # 显存主旋钮")
    if choice["mode"] == "off":
        print("    use_gradient_checkpoint: false   # 本 stage 专用；stage2 保持 true")
    else:
        print("    use_gradient_checkpoint: true")
    if 8 % batch != 0:
        print(f"# 注意：{batch} 不能整除 8，有效 batch 会变成 {batch * accum}，需要自己权衡")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
