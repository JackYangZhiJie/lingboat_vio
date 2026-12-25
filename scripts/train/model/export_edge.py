#!/usr/bin/env python3
"""Export GCT-Small-VO Stage 1 (Multi-Resolution Frontend) to static-shape ONNX
for Jetson Orin (TensorRT FP16) and Intel Core Ultra 5 335 (OpenVINO NPU/GPU).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys
import torch

_TRAIN_DIR = str(Path(__file__).resolve().parent.parent / "run")
if _TRAIN_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_DIR)

from train_distill import build_model_from_yaml, load_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Export GCT-Small-VO frontend (backbone only) to static ONNX.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--ckpt", type=Path, default=None, help="Trained checkpoint (.pt).")
    parser.add_argument("--profile", default="balanced", choices=["fast", "balanced", "high", "ultra"])
    parser.add_argument("--output", type=Path, default=Path("outputs/export/stage1_frontend.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)
    H, W = model_cfg["model"]["resolution_profiles"][args.profile]
    model = build_model_from_yaml(model_cfg, train_cfg).eval()
    if args.ckpt is not None:
        if not args.ckpt.is_file():
            raise SystemExit(f"[error] checkpoint not found: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Allow distill_proj / depth_head omissions only; never silently drop backbone weights.
        bad_missing = [k for k in missing if k.startswith("backbone.")]
        if bad_missing:
            raise SystemExit(
                f"[error] checkpoint missing {len(bad_missing)} backbone weights (e.g. {bad_missing[:5]}); "
                "refusing to export an untrained frontend."
            )
        if missing or unexpected:
            print(f"[warn] missing={len(missing)} unexpected={len(unexpected)} (non-backbone)")

    dummy = torch.randn(1, 1, model.cfg.in_chans, H, W)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.backbone,
        (dummy,),
        str(args.output),
        input_names=["images_5ch"],
        output_names=["spatial_tokens"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"[export] Saved frontend-only static ONNX ({args.profile}: {W}x{H}) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
