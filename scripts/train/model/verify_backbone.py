#!/usr/bin/env python3
"""Verify the student backbone loads the official DINOv2-S/14 weights.

The LingbotMap v1 source tree has been retired, so ``GCT-Small-VO`` now uses a
local DINOv2 ViT-S/14 implementation (``src/lingbot_mono_vo/models/dinov2_vits.py``).
This script proves the published checkpoint maps onto it with **zero** unmatched
parameters, then runs a 5-channel forward at two deployment resolutions.

Usage:
  python scripts/train/model/verify_backbone.py \
      --weights weights/dinov2_vits14_reg4_pretrain.pth
  # or download it first:
  python scripts/train/model/verify_backbone.py --download
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from lingbot_mono_vo.models.dinov2_vits import build_dinov2_vits14_reg4, load_dinov2_state_dict  # noqa: E402
from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig  # noqa: E402

from download_weights import DINOV2_MIN_BYTES, DINOV2_VITS14_URL, _download_file  # noqa: E402


def download(dest: Path, url: str, timeout: float, retries: int) -> None:
    """Resumable download (same helper as download_weights.py)."""
    _download_file(url, dest, min_bytes=DINOV2_MIN_BYTES, timeout=timeout, retries=retries)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local DINOv2-S/14 student backbone.")
    parser.add_argument("--weights", type=Path, default=Path("weights/dinov2_vits14_reg4_pretrain.pth"))
    parser.add_argument("--download", action="store_true", help="Download the official checkpoint first.")
    parser.add_argument(
        "--dinov2-url",
        default=DINOV2_VITS14_URL,
        help="Override the checkpoint URL (use a mirror if Meta's CDN stalls).",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-read socket timeout (s).")
    parser.add_argument("--retries", type=int, default=6, help="Download attempts before giving up.")
    parser.add_argument("--resolutions", nargs="*", default=["196x336", "252x448"])
    args = parser.parse_args()

    if args.download:
        download(args.weights, args.dinov2_url, args.timeout, args.retries)
    if not args.weights.is_file():
        print(f"[error] weights not found: {args.weights} (use --download)", file=sys.stderr)
        return 2

    # 1) Architecture vs official checkpoint: no missing / unexpected keys.
    vit = build_dinov2_vits14_reg4()
    unmatched = load_dinov2_state_dict(vit, str(args.weights))
    print(f"[check] unmatched params: {len(unmatched)}")
    if unmatched:
        print("        first 10:", unmatched[:10], file=sys.stderr)
        return 1
    print("[check] pos_embed grid:", tuple(vit.pos_embed.shape), "registers:", vit.num_register_tokens)

    # 2) Full student model with 5-channel patch stem, two deployment resolutions.
    cfg = GCTSmallVOConfig(embed_dim=384, num_heads=6, depth=2, selected_idx=[0, 1])
    model = GCTSmallVO(cfg, pretrained_dino_path=str(args.weights))
    assert model.backbone.dino_vit is not None, "DINOv2 backbone was not attached"
    model.eval()

    with torch.no_grad():
        for res in args.resolutions:
            h, w = (int(v) for v in res.lower().split("x"))
            tokens = model.backbone.dino_vit.forward_features(torch.randn(1, 5, h, w))["x_norm_patchtokens"]
            expected = (h // 14) * (w // 14)
            print(f"[fwd] {h}x{w}: patch tokens {tuple(tokens.shape)} (expected {expected})")
            assert tokens.shape[1] == expected, "pos-embed interpolation mismatch"

    print("[ok] backbone verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
