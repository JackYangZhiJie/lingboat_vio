#!/usr/bin/env python3
"""One-shot preflight check for a fresh (or freshly rebooted) training server.

Run this **before** anything else after boot / after re-creating the venv. It
creates the standard directory skeleton (``data/videos``, ``data/frames``,
``logs``, ``outputs/...``) and then reports what is missing and what to run next.
Pass ``--no-init`` for a purely read-only check.

Usage:
  python scripts/ops/check/doctor.py
  python scripts/ops/check/doctor.py --no-init                 # report only
  python scripts/ops/check/doctor.py --project-root .          # default
  python scripts/ops/check/doctor.py --skip-teacher            # ignore LingBot-Map 2.0 env

Exit code: 0 = ready to train, 1 = at least one hard blocker, 2 = warnings only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

OK, WARN, FAIL = "ok", "warn", "fail"
_MARK = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[fail]"}

DINOV2_MIN_BYTES = 80_000_000
SKYSEG_MIN_BYTES = 100_000_000


class Report:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, str]] = []

    def add(self, level: str, text: str) -> None:
        self.rows.append((level, text))
        print(f"{_MARK[level]} {text}")

    def section(self, title: str) -> None:
        print(f"\n--- {title} ---")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def check_python(report: Report, root: Path) -> None:
    report.section("Python / install")
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    report.add(OK, f"interpreter: Python {version}  ({sys.executable})")
    if sys.version_info < (3, 10):
        report.add(FAIL, "Python >= 3.10 required")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    report.add(OK if in_venv else WARN, f"virtualenv active: {in_venv} (prefix={sys.prefix})")

    sys.path.insert(0, str(root / "src"))
    try:
        import lingbot_mono_vo  # noqa: F401

        module_path = Path(lingbot_mono_vo.__file__).resolve()
        editable = root.resolve() in module_path.parents
        report.add(OK, f"import lingbot_mono_vo -> {module_path}")
        if not editable:
            report.add(WARN, f"package resolved outside {root}; run `pip install -e .` to pick up edits")
    except Exception as exc:  # pragma: no cover - diagnostic path
        report.add(FAIL, f"cannot import lingbot_mono_vo ({type(exc).__name__}: {exc}); run `pip install -e .`")


def check_torch(report: Report) -> bool:
    report.section("PyTorch / GPU")
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        report.add(FAIL, f"torch import failed ({type(exc).__name__}: {exc})")
        return False

    report.add(OK, f"torch {torch.__version__}")
    if not torch.cuda.is_available():
        report.add(WARN, "CUDA unavailable -> CPU smoke runs only (no real training)")
        return False
    try:
        index = torch.cuda.current_device()
        name = torch.cuda.get_device_name(index)
        major, minor = torch.cuda.get_device_capability(index)
        total = torch.cuda.get_device_properties(index).total_memory
        report.add(OK, f"GPU: {name} (sm_{major}{minor}, {human(total)} VRAM)")
        if major * 10 + minor >= 120 and torch.version.cuda:
            cuda_major = int(str(torch.version.cuda).split(".")[0])
            if cuda_major < 12:
                report.add(FAIL, f"Blackwell needs CUDA >= 12.8 wheels, found cu{torch.version.cuda}")
        report.add(OK, f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
        bf16 = torch.cuda.is_bf16_supported()
        report.add(OK if bf16 else WARN, f"bf16 supported: {bf16} (configs use bf16)")
        try:
            import triton

            report.add(OK, f"triton {triton.__version__} (needed for compiled FlexAttention)")
        except Exception:
            report.add(WARN, "triton not importable -> keep use_compiled_flex_attention: false")
        return True
    except Exception as exc:  # pragma: no cover
        report.add(FAIL, f"CUDA probe failed ({type(exc).__name__}: {exc})")
        return False


def check_weights(report: Report, root: Path) -> None:
    report.section("Weights")
    dinov2 = root / "weights" / "dinov2_vits14_reg4_pretrain.pth"
    if dinov2.is_file() and dinov2.stat().st_size >= DINOV2_MIN_BYTES:
        report.add(OK, f"dinov2_vits14_reg4_pretrain.pth {human(dinov2.stat().st_size)}")
    elif dinov2.is_file():
        report.add(
            FAIL,
            f"dinov2 checkpoint truncated ({human(dinov2.stat().st_size)}); "
            "re-run `python scripts/train/model/download_weights.py` (it resumes)",
        )
    else:
        report.add(FAIL, "weights/dinov2_vits14_reg4_pretrain.pth missing -> `python scripts/train/model/download_weights.py`")
    if (root / "weights" / "dinov2_vits14_reg4_pretrain.pth.part").is_file():
        part = root / "weights" / "dinov2_vits14_reg4_pretrain.pth.part"
        report.add(WARN, f"partial download kept ({human(part.stat().st_size)}); rerun download to resume")

    skyseg = root / "weights" / "skyseg_batch.onnx"
    if skyseg.is_file() and skyseg.stat().st_size >= SKYSEG_MIN_BYTES:
        report.add(OK, f"skyseg_batch.onnx {human(skyseg.stat().st_size)}")
    else:
        report.add(WARN, "skyseg_batch.onnx missing (optional: only used for sky masking)")


def check_teacher(report: Report, root: Path) -> None:
    report.section("LingBot-Map 2.0 teacher")
    repo = root.parent / "lingbot" / "lingbot-map-v2"
    if not (repo / "lingbot_map2").is_dir():
        report.add(FAIL, f"teacher repo not found at {repo} -> `git clone https://github.com/Robbyant/lingbot-map-v2`")
        return
    report.add(OK, f"teacher repo: {repo}")
    ckpt_dir = repo / "checkpoints" / "base-streaming"
    weights = ckpt_dir / "model_weights.pt"
    config = ckpt_dir / "config.json"
    if weights.is_file() and config.is_file():
        report.add(OK, f"2.0 weights {human(weights.stat().st_size)} + config.json")
    else:
        report.add(
            FAIL,
            f"2.0 weights missing -> `cd {repo} && python download_model.py --source modelscope`",
        )
    try:
        import lingbot_map2  # noqa: F401

        report.add(OK, "import lingbot_map2 works in THIS interpreter")
    except Exception as exc:
        report.add(
            WARN,
            f"lingbot_map2 not importable here ({type(exc).__name__}); use its own Python 3.11 env "
            "for teacher inference — that is expected",
        )


def check_data(report: Report, root: Path) -> None:
    report.section("Data")
    raw = root / "data" / "raw"
    report.add(OK if raw.is_dir() else WARN, f"raw datasets: {raw} ({'present' if raw.is_dir() else 'missing'})")

    processed = root / "data" / "processed"
    shards = sorted(processed.glob("**/*.npz")) if processed.is_dir() else []
    if shards:
        total = sum(p.stat().st_size for p in shards)
        report.add(OK, f"training shards: {len(shards)} npz ({human(total)}) under {processed}")
    else:
        report.add(
            WARN,
            f"no training shards under {processed} -> need teacher inference + convert_v2_npz.py",
        )

    data_cfg = root / "configs" / "train_distill.yaml"
    if data_cfg.is_file():
        text = data_cfg.read_text(encoding="utf-8")
        for name in ("train_manifest", "val_manifest"):
            line = next((ln.strip() for ln in text.splitlines() if ln.strip().startswith(name)), "")
            path_str = line.split(":", 1)[1].strip().strip('"').strip("'") if ":" in line else ""
            if not path_str:
                continue
            target = Path(path_str)
            target = target if target.is_absolute() else root / target
            if target.is_file():
                try:
                    payload = json.loads(target.read_text(encoding="utf-8"))
                    count = len(payload.get("sequences", []))
                except Exception:
                    count = -1
                report.add(OK, f"{target.name}: {count} sequences")
            else:
                report.add(WARN, f"{target} missing -> `python scripts/dataset/convert/build_manifest.py --npz-dir data/processed`")


def check_outputs(report: Report, root: Path) -> None:
    report.section("Checkpoints / disk")
    outputs = root / "outputs"
    if outputs.is_dir():
        found = sorted(outputs.glob("*/*/latest.pt"))
        if found:
            for path in found[-5:]:
                report.add(OK, f"resumable checkpoint: {path} ({human(path.stat().st_size)})")
        else:
            report.add(OK if outputs.is_dir() else WARN, "outputs/ present, no latest.pt yet (fresh start)")
    else:
        report.add(OK, "outputs/ will be created on the first checkpoint")

    free = shutil.disk_usage(str(root)).free
    report.add(OK if free > 20 * (1 << 30) else WARN, f"disk free on {root}: {human(free)}")


def bootstrap(root: Path, report: "Report") -> None:
    """Create the standard directory skeleton so nobody has to run mkdir by hand."""
    report.section("Workspace scaffold")
    try:
        src = str(root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from lingbot_mono_vo.workspace import STANDARD_DIRS, ensure_workspace
    except Exception as exc:  # pragma: no cover - only if the package is missing
        report.add(WARN, f"cannot import lingbot_mono_vo.workspace ({type(exc).__name__}); skipped mkdir")
        return
    created = ensure_workspace(root)
    if created:
        for path in created:
            report.add(OK, f"created {path.relative_to(root).as_posix()}/")
    else:
        report.add(OK, f"all {len(STANDARD_DIRS)} standard dirs already exist")


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight check for the LingBot-Mono-VO training box.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--skip-teacher", action="store_true", help="Skip the LingBot-Map 2.0 checks.")
    parser.add_argument(
        "--no-init",
        action="store_true",
        help="Do not create data/ logs/ outputs/ skeleton (default: create it).",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()

    print(f"=== LingBot-Mono-VO doctor ===\nproject root: {root}")
    report = Report()
    if not args.no_init:
        bootstrap(root, report)
    check_python(report, root)
    gpu = check_torch(report)
    check_weights(report, root)
    if not args.skip_teacher:
        check_teacher(report, root)
    check_data(report, root)
    check_outputs(report, root)

    fails = [t for lvl, t in report.rows if lvl == FAIL]
    warns = [t for lvl, t in report.rows if lvl == WARN]
    print("\n=== summary ===")
    print(f"{len(fails)} blocker(s), {len(warns)} warning(s)")
    if fails:
        print("\nFix these first:")
        for item in fails:
            print(f"  - {item}")
        return 1
    if not gpu:
        print("\nNo GPU: only the CPU smoke run is possible (configs/train_smoke.yaml).")
        return 2 if warns else 0
    if warns:
        print("\nWarnings are non-blocking; see docs/00_simple_pipeline.md.")
        return 2
    print("\nReady: `python scripts/train/run/train_distill.py --stage stage1`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
