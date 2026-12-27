#!/usr/bin/env python3
"""Auto-detect Colab GPU/VRAM/RAM and emit a tuned Stage 1/2 training YAML.

Supports Google Colab T4 (16 GB, sm_75, FP16+GradScaler), L4 (24 GB, sm_89, BF16),
A100 40 GB (sm_80, BF16), and A100/H100 80 GB (sm_80/90, BF16), while keeping the
effective batch size fixed at 8 so Stage 2 resumes smoothly from an RTX 5070 Ti run.

Usage:
  python scripts/ops/deploy/colab_configure.py --out configs/train_distill_colab.yaml
  python scripts/ops/deploy/colab_configure.py --dry-run --mock-gpu "Tesla T4" --mock-vram-gb 16 --mock-cc 7.5 --mock-ram-gb 12.7
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class HardwareProfile:
    gpu_name: str
    vram_gb: float
    cc_major: int
    cc_minor: int
    bf16_supported: bool
    ram_gb: float
    torch_version: Tuple[int, int]


def parse_torch_version(ver: str) -> Tuple[int, int]:
    """Parse ``'2.6.0+cu124'`` -> ``(2, 6)``."""
    parts = str(ver).split("+")[0].split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return (major, minor)
    except (ValueError, IndexError):
        return (0, 0)


def parse_cc(cc_text: str) -> Tuple[int, int]:
    """Parse ``'7.5'`` or ``'8.0'`` -> ``(7, 5)``."""
    parts = str(cc_text).strip().split(".")
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    return (major, minor)


def detect_host_ram_gb() -> float:
    """Return host MemTotal in GiB (Linux /proc/meminfo), defaulting to 16.0."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except (OSError, ValueError, IndexError):
        pass
    return 16.0


def detect_hardware(
    *,
    mock_gpu: Optional[str] = None,
    mock_vram_gb: Optional[float] = None,
    mock_cc: Optional[str] = None,
    mock_ram_gb: Optional[float] = None,
    mock_torch: Optional[str] = None,
) -> HardwareProfile:
    """Inspect live CUDA/RAM/PyTorch environment (or return a mocked profile for tests)."""
    ram_gb = float(mock_ram_gb) if mock_ram_gb is not None else detect_host_ram_gb()

    if mock_gpu is not None or mock_vram_gb is not None or mock_cc is not None:
        vram = float(mock_vram_gb) if mock_vram_gb is not None else 16.0
        cc_major, cc_minor = parse_cc(mock_cc or ("8.0" if vram >= 20 else "7.5"))
        bf16_ok = cc_major >= 8
        torch_ver = parse_torch_version(mock_torch or "2.6.0")
        return HardwareProfile(
            gpu_name=mock_gpu or f"MockGPU-{vram:g}GB",
            vram_gb=vram,
            cc_major=cc_major,
            cc_minor=cc_minor,
            bf16_supported=bf16_ok,
            ram_gb=ram_gb,
            torch_version=torch_ver,
        )

    import torch

    torch_ver = parse_torch_version(mock_torch or torch.__version__)
    if not torch.cuda.is_available():
        return HardwareProfile(
            gpu_name="CPU",
            vram_gb=0.0,
            cc_major=0,
            cc_minor=0,
            bf16_supported=False,
            ram_gb=ram_gb,
            torch_version=torch_ver,
        )

    props = torch.cuda.get_device_properties(0)
    cc_major, cc_minor = int(props.major), int(props.minor)
    vram_gb = round(props.total_memory / (1024.0**3), 2)
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported()) and cc_major >= 8
    except Exception:  # noqa: BLE001
        bf16_ok = cc_major >= 8
    return HardwareProfile(
        gpu_name=str(props.name),
        vram_gb=vram_gb,
        cc_major=cc_major,
        cc_minor=cc_minor,
        bf16_supported=bf16_ok,
        ram_gb=ram_gb,
        torch_version=torch_ver,
    )


def choose_num_workers(ram_gb: float, has_cuda: bool) -> int:
    """Keep DataLoader worker memory safely below VM RAM (each worker caches ~1-1.5 GiB)."""
    if not has_cuda:
        return 0
    if ram_gb < 16.0:
        return 2
    if ram_gb < 64.0:
        return 4
    if ram_gb < 120.0:
        return 6
    return 8


def select_colab_tier(profile: HardwareProfile) -> Dict[str, Any]:
    """Map a :class:`HardwareProfile` to concrete Colab training hyperparameters."""
    flex_ok = profile.torch_version >= (2, 5)
    workers = choose_num_workers(profile.ram_gb, has_cuda=(profile.vram_gb > 0))

    if profile.vram_gb <= 0:
        return {
            "tier": "cpu_fallback",
            "precision": "fp16",
            "use_flex_attention": False,
            "use_compiled_flex_attention": False,
            "max_vram_gb": 0,
            "num_workers": 0,
            "pin_memory": False,
            "stage1_batch_size": 1,
            "stage1_grad_accum_steps": 8,
            "stage1_chunk": 16,
            "stage2_batch_size": 1,
            "stage2_grad_accum_steps": 8,
            "stage2_chunk": 8,
            "save_every_steps": 250,
            "keep_last_k": 2,
        }

    # Non-BF16 GPUs (e.g. Colab Free T4 sm_75, 16 GB)
    if not profile.bf16_supported:
        return {
            "tier": "t4_16g",
            "precision": "fp16",
            "use_flex_attention": False,
            "use_compiled_flex_attention": False,
            "max_vram_gb": round(min(14.0, profile.vram_gb * 0.88), 1),
            "num_workers": workers,
            "pin_memory": True,
            "stage1_batch_size": 2,
            "stage1_grad_accum_steps": 4,
            "stage1_chunk": 48,
            "stage2_batch_size": 1,
            "stage2_grad_accum_steps": 8,
            "stage2_chunk": 12,
            "save_every_steps": 250,
            "keep_last_k": 2,
        }

    # High-VRAM BF16 GPUs: A100 80GB / H100 80GB
    if profile.vram_gb >= 64.0:
        return {
            "tier": "a100_80g",
            "precision": "bf16",
            "use_flex_attention": flex_ok,
            "use_compiled_flex_attention": flex_ok,
            "max_vram_gb": 74,
            "num_workers": workers,
            "pin_memory": True,
            "prefetch_factor": 3,
            "memory_target_ratio": 0.88,
            "stage1_batch_size": 4,
            "stage1_grad_accum_steps": 2,
            "stage1_chunk": 256,
            "stage2_batch_size": 4,
            "stage2_grad_accum_steps": 2,
            "stage2_chunk": 160,
            "save_every_steps": 500,
            "keep_last_k": 2,
        }

    # A100 40GB
    if profile.vram_gb >= 32.0:
        return {
            "tier": "a100_40g",
            "precision": "bf16",
            "use_flex_attention": flex_ok,
            "use_compiled_flex_attention": flex_ok,
            "max_vram_gb": 36,
            "num_workers": workers,
            "pin_memory": True,
            "prefetch_factor": 3,
            "memory_target_ratio": 0.88,
            "stage1_batch_size": 4,
            "stage1_grad_accum_steps": 2,
            "stage1_chunk": 160,
            "stage2_batch_size": 2,
            "stage2_grad_accum_steps": 4,
            "stage2_chunk": 96,
            "save_every_steps": 500,
            "keep_last_k": 2,
        }

    # L4 24GB (or RTX 3090/4090 24GB)
    if profile.vram_gb >= 20.0:
        return {
            "tier": "l4_24g",
            "precision": "bf16",
            "use_flex_attention": flex_ok,
            "use_compiled_flex_attention": flex_ok,
            "max_vram_gb": 21,
            "num_workers": workers,
            "pin_memory": True,
            "stage1_batch_size": 2,
            "stage1_grad_accum_steps": 4,
            "stage1_chunk": 96,
            "stage2_batch_size": 1,
            "stage2_grad_accum_steps": 8,
            "stage2_chunk": 28,
            "save_every_steps": 500,
            "keep_last_k": 2,
        }

    # 16GB BF16 GPUs (e.g. RTX 5070 Ti / 4080 / A4000)
    return {
        "tier": "bf16_16g",
        "precision": "bf16",
        "use_flex_attention": flex_ok,
        "use_compiled_flex_attention": flex_ok,
        "max_vram_gb": round(min(14.0, profile.vram_gb * 0.88), 1),
        "num_workers": workers,
        "pin_memory": True,
        "stage1_batch_size": 2,
        "stage1_grad_accum_steps": 4,
        "stage1_chunk": 72,
        "stage2_batch_size": 1,
        "stage2_grad_accum_steps": 8,
        "stage2_chunk": 16,
        "save_every_steps": 500,
        "keep_last_k": 2,
    }


def build_colab_config(
    base_cfg: Dict[str, Any],
    profile: HardwareProfile,
    *,
    data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(merged_yaml_dict, selected_tier_dict)`` without mutating ``base_cfg``."""
    cfg = copy.deepcopy(base_cfg)
    tier = select_colab_tier(profile)

    hw = cfg["hardware"]
    hw["precision"] = tier["precision"]
    hw["use_flex_attention"] = tier["use_flex_attention"]
    hw["use_compiled_flex_attention"] = tier["use_compiled_flex_attention"]
    hw["use_gradient_checkpoint"] = True
    hw["backbone_frame_chunk_size"] = tier["stage2_chunk"]
    hw["max_vram_gb"] = tier["max_vram_gb"]
    hw["num_workers"] = tier["num_workers"]
    hw["pin_memory"] = tier["pin_memory"]

    cfg["data"]["prefetch_factor"] = int(tier.get("prefetch_factor", 2))
    if "memory_target_ratio" in tier:
        cfg["data"]["memory_target_ratio"] = float(tier["memory_target_ratio"])
    if data_dir is not None:
        dd = Path(data_dir).as_posix().rstrip("/")
        cfg["data"]["train_manifest"] = f"{dd}/train_manifest.json"
        cfg["data"]["val_manifest"] = f"{dd}/val_manifest.json"
    if output_dir is not None:
        cfg["experiment"]["output_dir"] = Path(output_dir).as_posix().rstrip("/")

    s1 = cfg["curriculum"]["stage1"]
    s1["batch_size"] = tier["stage1_batch_size"]
    s1["grad_accum_steps"] = tier["stage1_grad_accum_steps"]
    s1["backbone_frame_chunk_size"] = tier["stage1_chunk"]

    s2 = cfg["curriculum"]["stage2"]
    s2["batch_size"] = tier["stage2_batch_size"]
    s2["grad_accum_steps"] = tier["stage2_grad_accum_steps"]
    s2["backbone_frame_chunk_size"] = tier["stage2_chunk"]

    # RelVO-E2E uses short 12-24 frame clips (peak ~6.5-10 GB VRAM, no 128-frame FlexAttention),
    # so >=20 GB GPUs (L4 / A100 / G4 / H100) run 4x2 (eff=8) with chunk>=96 ~35% faster.
    if str(base_cfg.get("experiment", {}).get("name", "")).startswith("relvo"):
        hw["use_flex_attention"] = False
        hw["use_compiled_flex_attention"] = False
        if profile.vram_gb >= 20.0 and profile.bf16_supported:
            relvo_chunk = max(int(tier["stage2_chunk"]), 96)
            hw["backbone_frame_chunk_size"] = relvo_chunk
            s2["batch_size"] = 4
            s2["grad_accum_steps"] = 2
            s2["backbone_frame_chunk_size"] = relvo_chunk

    ckpt = cfg["checkpointing"]
    ckpt["save_every_steps"] = tier["save_every_steps"]
    ckpt["keep_last_k"] = tier["keep_last_k"]
    ckpt["auto_resume"] = True

    return cfg, tier


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate GPU/RAM-tuned Colab training YAML.")
    parser.add_argument(
        "--base-config",
        type=Path,
        default=REPO_ROOT / "configs" / "train_distill.yaml",
        help="Base training YAML to derive from.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "configs" / "train_distill_colab.yaml",
        help="Output YAML path (ignored with --dry-run).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional override for directory containing train_manifest.json & val_manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for experiment.output_dir.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print summary without writing file.")
    parser.add_argument("--mock-gpu", type=str, default=None)
    parser.add_argument("--mock-vram-gb", type=float, default=None)
    parser.add_argument("--mock-cc", type=str, default=None)
    parser.add_argument("--mock-ram-gb", type=float, default=None)
    parser.add_argument("--mock-torch", type=str, default=None)
    args = parser.parse_args()

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    profile = detect_hardware(
        mock_gpu=args.mock_gpu,
        mock_vram_gb=args.mock_vram_gb,
        mock_cc=args.mock_cc,
        mock_ram_gb=args.mock_ram_gb,
        mock_torch=args.mock_torch,
    )
    cfg, tier = build_colab_config(
        base_cfg,
        profile,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )

    eff_s2 = tier["stage2_batch_size"] * tier["stage2_grad_accum_steps"]
    print(
        f"[colab] Detected: GPU={profile.gpu_name} ({profile.vram_gb:.1f} GiB, "
        f"sm_{profile.cc_major}{profile.cc_minor}, bf16={profile.bf16_supported}) | "
        f"RAM={profile.ram_gb:.1f} GiB | torch={profile.torch_version[0]}.{profile.torch_version[1]}"
    )
    print(
        f"[colab] Selected tier={tier['tier']}: precision={tier['precision']}, "
        f"flex={tier['use_flex_attention']} (compile={tier['use_compiled_flex_attention']}), "
        f"max_vram_gb={tier['max_vram_gb']}, workers={tier['num_workers']}, "
        f"stage2={tier['stage2_batch_size']}x{tier['stage2_grad_accum_steps']}(eff={eff_s2}), "
        f"chunk={tier['stage2_chunk']}, save_every={tier['save_every_steps']}"
    )

    if args.dry_run:
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Auto-generated by scripts/ops/deploy/colab_configure.py\n"
        f"# GPU: {profile.gpu_name} ({profile.vram_gb:.1f} GiB, sm_{profile.cc_major}{profile.cc_minor}) | "
        f"RAM: {profile.ram_gb:.1f} GiB | Tier: {tier['tier']}\n"
    )
    args.out.write_text(
        header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"[colab] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
