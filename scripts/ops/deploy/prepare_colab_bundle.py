#!/usr/bin/env python3
"""Verify local training assets and prepare Google Drive upload commands for Colab.

Strictly READ-ONLY against the source project (defaults to sibling ``../lingbot_mono_vo``
when this repo has no local ``data/processed``). Validates:
  1. Whether a local trainer is currently running on ``<stage>`` (warns before snapshotting).
  2. All shards in ``train_manifest.json`` & ``val_manifest.json`` (zip integrity + schema keys).
  3. Pretrained DINOv2 backbone weight (``weights/dinov2_vits14_reg4_pretrain.pth``).
  4. Stage checkpoint handoff files (``latest.pt``, ``best.pt``, ``run_state.json``).

Usage:
  python scripts/ops/deploy/prepare_colab_bundle.py --check-only
  python scripts/ops/deploy/prepare_colab_bundle.py --write-manifest colab_upload_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lingbot_mono_vo.data.dataset import missing_training_keys, read_manifest_paths  # noqa: E402

DINOV2_MIN_BYTES = 80_000_000


@dataclass
class BundleItem:
    category: str
    src: Path
    rel_drive_path: str
    size_bytes: int
    sha256: Optional[str] = None


def default_source_root(repo_root: Path = REPO_ROOT) -> Path:
    """Prefer local ``repo_root`` if it has manifests; otherwise fall back to sibling ``../lingbot_mono_vo``."""
    if (repo_root / "data" / "processed" / "train_manifest.json").is_file():
        return repo_root
    sibling = repo_root.parent / "lingbot_mono_vo"
    if (sibling / "data" / "processed" / "train_manifest.json").is_file():
        return sibling
    return repo_root


def _pid_is_live_trainer(pid: Any) -> bool:
    try:
        pid_int = int(pid)
        if pid_int <= 0:
            return False
        os.kill(pid_int, 0)
    except (TypeError, ValueError, OSError):
        return False
    try:
        raw = Path(f"/proc/{pid_int}/cmdline").read_bytes()
        return b"train_distill" in raw
    except OSError:
        return True


def _sha256_file(path: Path, chunk_size: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _human_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TiB"


def inspect_bundle(
    source_root: Path,
    *,
    stage: str = "stage2",
    experiment: str = "gct_small_vo_v1",
    validate_keys: bool = True,
    compute_sha256: bool = False,
) -> Dict[str, Any]:
    """Read-only inspection of all files needed on Google Drive for Colab training."""
    source_root = source_root.resolve()
    items: List[BundleItem] = []
    warnings: List[str] = []
    errors: List[str] = []

    processed_dir = source_root / "data" / "processed"
    train_manifest = processed_dir / "train_manifest.json"
    val_manifest = processed_dir / "val_manifest.json"
    index_manifest = processed_dir / "manifest_index.json"

    for mf in (train_manifest, val_manifest):
        if not mf.is_file():
            errors.append(f"缺少清单文件: {mf}")
        else:
            items.append(
                BundleItem("manifest", mf, f"data/processed/{mf.name}", mf.stat().st_size)
            )
    if index_manifest.is_file():
        items.append(
            BundleItem(
                "manifest",
                index_manifest,
                f"data/processed/{index_manifest.name}",
                index_manifest.stat().st_size,
            )
        )

    shard_paths: List[Path] = []
    seen: set[Path] = set()
    train_count = 0
    val_count = 0
    if train_manifest.is_file():
        t_list = [Path(p) for p in read_manifest_paths(train_manifest)]
        train_count = len(t_list)
        for p in t_list:
            if p not in seen:
                seen.add(p)
                shard_paths.append(p)
    if val_manifest.is_file():
        v_list = [Path(p) for p in read_manifest_paths(val_manifest)]
        val_count = len(v_list)
        for p in v_list:
            if p not in seen:
                seen.add(p)
                shard_paths.append(p)

    for sp in shard_paths:
        if not sp.is_file():
            errors.append(f"分片不存在: {sp}")
            continue
        if not zipfile.is_zipfile(sp):
            errors.append(f"分片不是完整 zip/npz: {sp}")
            continue
        if validate_keys:
            missing = missing_training_keys(sp)
            if missing:
                errors.append(f"分片缺少训练字段 ({', '.join(missing)}): {sp}")
                continue
        items.append(
            BundleItem("shard", sp, f"data/processed/{sp.name}", sp.stat().st_size)
        )

    dino = source_root / "weights" / "dinov2_vits14_reg4_pretrain.pth"
    if not dino.is_file():
        warnings.append(f"未找到预训练权重 {dino}（Colab 端可自动调用 download_weights.py 下载）")
    elif dino.stat().st_size < DINOV2_MIN_BYTES:
        errors.append(f"预训练权重疑似截断 ({_human_bytes(dino.stat().st_size)}): {dino}")
    else:
        items.append(
            BundleItem("weights", dino, f"weights/{dino.name}", dino.stat().st_size)
        )

    stage_dir = source_root / "outputs" / experiment / stage
    run_state_path = stage_dir / "run_state.json"
    live_trainer_pid: Optional[int] = None
    run_state_info: Dict[str, Any] = {}
    if run_state_path.is_file():
        try:
            run_state_info = json.loads(run_state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            run_state_info = {}
        if run_state_info.get("status") in ("running", "started") and _pid_is_live_trainer(
            run_state_info.get("pid")
        ):
            live_trainer_pid = int(run_state_info["pid"])
            warnings.append(
                f"原项目 {stage} 训练进程仍在运行 (pid={live_trainer_pid}, "
                f"step={run_state_info.get('step')})。"
                f"正式上传 latest.pt 前请先执行 `kill -TERM {live_trainer_pid}` 优雅存盘，"
                "避免拷贝到写入中的断点！"
            )

    for name, required in (("latest.pt", True), ("best.pt", False), ("run_state.json", False)):
        fp = stage_dir / name
        if fp.is_file():
            items.append(
                BundleItem(
                    "checkpoint",
                    fp,
                    f"outputs/{experiment}/{stage}/{name}",
                    fp.stat().st_size,
                )
            )
        elif required:
            errors.append(f"缺少续训必需文件: {fp}")
        else:
            warnings.append(f"未找到可选断点文件: {fp}")

    if compute_sha256 and not errors:
        for idx, item in enumerate(items, 1):
            item.sha256 = _sha256_file(item.src)
            if idx % 20 == 0 or idx == len(items):
                print(f"[hash] {idx}/{len(items)} files hashed...", flush=True)

    total_bytes = sum(i.size_bytes for i in items)
    return {
        "source_root": str(source_root),
        "stage": stage,
        "experiment": experiment,
        "train_shards": train_count,
        "val_shards": val_count,
        "total_shards": len(shard_paths),
        "live_trainer_pid": live_trainer_pid,
        "run_state": run_state_info,
        "items": items,
        "total_bytes": total_bytes,
        "warnings": warnings,
        "errors": errors,
    }


def format_upload_commands(
    source_root: Path,
    *,
    stage: str = "stage2",
    experiment: str = "gct_small_vo_v1",
    rclone_remote: str = "gdrive:lingbot_mono_vo",
) -> str:
    src = source_root.resolve().as_posix()
    remote = rclone_remote.rstrip("/")
    stage_rel = f"outputs/{experiment}/{stage}"
    lines = [
        "# 方式 A：服务器直传 Google Drive（推荐，支持断点续传，需先 `rclone config` 绑定 gdrive）",
        f"rclone copy \"{src}/data/processed\" \"{remote}/data/processed\" \\",
        "  --include \"*.npz\" --include \"*_manifest.json\" --include \"manifest_index.json\" \\",
        "  --transfers 4 --drive-chunk-size 128M --progress",
        f"rclone copy \"{src}/weights/dinov2_vits14_reg4_pretrain.pth\" \"{remote}/weights\" --progress",
        f"rclone copy \"{src}/{stage_rel}\" \"{remote}/{stage_rel}\" \\",
        "  --include \"latest.pt\" --include \"best.pt\" --include \"run_state.json\" --progress",
        "",
        "# 方式 B：先 rsync 拉到本机 Google Drive Desktop 同步目录（把 <LOCAL_GDRIVE_DIR> 替换为本机目录）",
        f"rsync -avh --progress --include='*.npz' --include='*_manifest.json' --include='manifest_index.json' --exclude='*' \\",
        f"  \"<SERVER>:{src}/data/processed/\" \"<LOCAL_GDRIVE_DIR>/lingbot_mono_vo/data/processed/\"",
        f"rsync -avh --progress \"<SERVER>:{src}/weights/dinov2_vits14_reg4_pretrain.pth\" \\",
        "  \"<LOCAL_GDRIVE_DIR>/lingbot_mono_vo/weights/\"",
        f"rsync -avh --progress --include='latest.pt' --include='best.pt' --include='run_state.json' --exclude='*' \\",
        f"  \"<SERVER>:{src}/{stage_rel}/\" \"<LOCAL_GDRIVE_DIR>/lingbot_mono_vo/{stage_rel}/\"",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and prepare Colab Drive upload bundle.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Read-only source project root holding data/processed, weights, outputs "
        "(default: local repo or sibling ../lingbot_mono_vo).",
    )
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage2")
    parser.add_argument("--experiment", default="gct_small_vo_v1")
    parser.add_argument(
        "--rclone-remote",
        default="gdrive:lingbot_mono_vo",
        help="Target rclone remote path for generated upload commands.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate files and print summary + upload commands without hashing or writing manifest.",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write JSON upload manifest (with SHA-256 unless --skip-hash).",
    )
    parser.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 computation when writing manifest.")
    parser.add_argument("--fast", action="store_true", help="Skip opening each npz to check training keys.")
    args = parser.parse_args()

    src_root = (args.source_root or default_source_root(REPO_ROOT)).resolve()
    compute_hash = (args.write_manifest is not None) and (not args.check_only) and (not args.skip_hash)
    report = inspect_bundle(
        src_root,
        stage=args.stage,
        experiment=args.experiment,
        validate_keys=(not args.fast),
        compute_sha256=compute_hash,
    )

    print(f"[bundle] source_root : {report['source_root']} (read-only)")
    print(
        f"[bundle] shards      : {report['total_shards']} total "
        f"({report['train_shards']} train / {report['val_shards']} val)"
    )
    print(
        f"[bundle] files/size  : {len(report['items'])} files, "
        f"{_human_bytes(report['total_bytes'])}"
    )
    if report["run_state"]:
        rs = report["run_state"]
        print(
            f"[bundle] {args.stage} state: status={rs.get('status')} "
            f"step={rs.get('step')}/{rs.get('total_steps')} "
            f"seq={rs.get('seq_len')} updated_at={rs.get('updated_at')}"
        )

    for w in report["warnings"]:
        print(f"[warn] {w}")
    if report["errors"]:
        print("\n=== 校验失败 ===")
        for e in report["errors"]:
            print(f"  - {e}")
        return 2

    if args.write_manifest is not None and not args.check_only:
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_root": report["source_root"],
            "stage": args.stage,
            "experiment": args.experiment,
            "total_bytes": report["total_bytes"],
            "files": [
                {
                    "category": i.category,
                    "rel_drive_path": i.rel_drive_path,
                    "size_bytes": i.size_bytes,
                    **({"sha256": i.sha256} if i.sha256 else {}),
                }
                for i in report["items"]
            ],
        }
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[done] Wrote manifest -> {args.write_manifest}")

    print("\n=== 上传至 Google Drive 参考命令 ===")
    print(
        format_upload_commands(
            src_root,
            stage=args.stage,
            experiment=args.experiment,
            rclone_remote=args.rclone_remote,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
