#!/usr/bin/env python3
"""High-speed, low-disk, resumable Plan A dataset downloader & converter for Google Colab.

Designed to run on a FREE Colab CPU runtime (zero GPU compute units required!):
  1. Downloads each of the 40 TartanGround sequences (only 3 zips/seq directly via
     HuggingFace ``hf_hub_download`` + ``hf_transfer`` — no slow repo-tree scan) and
     4 TUM RGB-D sequences directly into Colab local NVMe SSD.
  2. Converts each sequence immediately to compressed ``.npz`` shards
     (``--frames-per-shard 600``, matching local Plan A filenames 1:1).
  3. Atomically syncs each finished ``.npz`` into Google Drive
     (``<drive-root>/data/processed/``) and deletes local raw zips right away,
     keeping peak Colab local disk usage under ~4–8 GiB.
  4. Overlaps Download(i+1) || Convert(i) || DriveSync(i-1) across worker threads
     for maximum throughput (~15–25 min total on Colab GCP gigabit bandwidth).
  5. Writes the exact Plan A ``train_manifest.json`` (110 shards) and
     ``val_manifest.json`` (27 shards) matching local Stage 2 checkpoints, plus
     caches ``weights/dinov2_vits14_reg4_pretrain.pth`` into ``<drive-root>/weights/``.

Usage:
  python scripts/ops/deploy/colab_fetch_datasets.py \
      --drive-root /content/drive/MyDrive/lingbot_mono_vo \
      --convert-workers 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPLIT = REPO_ROOT / "configs" / "plan_a_split.json"
TG_FILES = ("image_lcam_front.zip", "depth_lcam_front.zip", "metadata.zip")
DINOV2_MIN_BYTES = 80_000_000


def load_plan_a_split(split_path: Path = DEFAULT_SPLIT) -> Dict[str, Any]:
    return json.loads(Path(split_path).read_text(encoding="utf-8"))


def is_valid_npz(path: Path) -> bool:
    """Fast structural check: file exists, non-empty, and valid zip archive."""
    try:
        return path.is_file() and path.stat().st_size > 1024 and zipfile.is_zipfile(path)
    except OSError:
        return False


def sequence_already_complete(drive_processed: Path, expected_shards: Sequence[str]) -> bool:
    """True when ALL expected shards for this sequence already exist and are valid on Drive."""
    if not expected_shards:
        return False
    return all(is_valid_npz(drive_processed / name) for name in expected_shards)


def atomic_copy_to_dir(src: Path, dst_dir: Path) -> Path:
    """Atomically copy ``src`` into ``dst_dir`` via ``.tmp`` + ``os.replace``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    tmp = dst_dir / f".{src.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return dst
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _enable_hf_transfer_if_available() -> bool:
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        return os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
    return False


def _download_hf_file(
    repo_id: str,
    filename: str,
    local_dir: Path,
    token: Optional[str],
    retries: int = 4,
) -> Path:
    from huggingface_hub import hf_hub_download

    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            out = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=filename,
                local_dir=str(local_dir),
                token=token,
            )
            return Path(out)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            # If hf_transfer fails on an edge case, fall back to standard HTTP client
            if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1" and attempt >= 2:
                os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
                print(f"  [warn] hf_transfer retry fallback for {filename}: {exc}", flush=True)
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 10.0))
    raise RuntimeError(f"Failed to download {repo_id}/{filename} after {retries} attempts: {last_exc}")


def download_tartanground_sequence(
    repo_id: str,
    entry: Dict[str, Any],
    work_dir: Path,
    token: Optional[str] = None,
) -> Path:
    """Download the 3 zip files for one TartanGround sequence concurrently."""
    rel = entry["rel"]
    seq_work = work_dir / "raw" / entry["seq"]
    seq_work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(TG_FILES)) as pool:
        futs = [
            pool.submit(_download_hf_file, repo_id, f"{rel}/{fname}", seq_work, token)
            for fname in TG_FILES
        ]
        for fut in as_completed(futs):
            fut.result()
    return seq_work / rel


def download_tum_sequence(entry: Dict[str, Any], work_dir: Path, retries: int = 4) -> Path:
    """Download and extract one TUM RGB-D .tgz archive into ``work_dir``."""
    seq_work = work_dir / "raw" / entry["name"]
    seq_work.mkdir(parents=True, exist_ok=True)
    url = entry["url"]
    tgz_path = seq_work / Path(url).name
    tmp_path = tgz_path.with_suffix(tgz_path.suffix + ".part")

    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            existing = tmp_path.stat().st_size if tmp_path.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={existing}-"} if existing else {})
            with urllib.request.urlopen(req, timeout=90) as resp:
                mode = "ab" if resp.status == 206 else "wb"
                with open(tmp_path, mode) as f:
                    while True:
                        chunk = resp.read(4 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            os.replace(tmp_path, tgz_path)
            with tarfile.open(tgz_path, "r:gz") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(seq_work, filter="data")
                else:
                    tf.extractall(seq_work)
            tgz_path.unlink(missing_ok=True)
            return seq_work / entry["folder"]
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            tgz_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(3.0 * attempt, 12.0))
    raise RuntimeError(f"Failed to download/extract TUM {entry['name']}: {last_exc}")


def infer_tum_camera(name_or_folder: str) -> str:
    """Infer official TUM intrinsics preset (freiburg1/2/3) from sequence name/folder."""
    lower = name_or_folder.lower()
    for cam in ("freiburg1", "freiburg2", "freiburg3"):
        if cam in lower:
            return cam
    raise ValueError(f"Cannot infer TUM camera preset from {name_or_folder!r}")


def build_converter_cmd(
    kind: str,
    entry: Dict[str, Any],
    seq_dir: Path,
    shard_out_dir: Path,
    frames_per_shard: int = 600,
) -> List[str]:
    if kind == "tartanground":
        return [
            sys.executable,
            str(REPO_ROOT / "scripts" / "dataset" / "convert" / "convert_tartan_gt.py"),
            "--seq-dir",
            str(seq_dir),
            "--seq",
            entry["seq"],
            "--out-dir",
            str(shard_out_dir),
            "--frames-per-shard",
            str(frames_per_shard),
            "--overwrite",
        ]
    if kind == "tum":
        seq_stem = Path(entry["shards"][0]).stem
        camera = entry.get("camera") or infer_tum_camera(entry.get("folder") or entry.get("name", ""))
        return [
            sys.executable,
            str(REPO_ROOT / "scripts" / "dataset" / "convert" / "convert_tum.py"),
            "--seq-dir",
            str(seq_dir),
            "--seq",
            seq_stem,
            "--camera",
            camera,
            "--out-dir",
            str(shard_out_dir),
            "--overwrite",
        ]
    raise ValueError(f"Unknown dataset kind: {kind}")


def convert_sequence(
    kind: str,
    entry: Dict[str, Any],
    seq_dir: Path,
    shard_out_dir: Path,
    frames_per_shard: int = 600,
) -> List[Path]:
    """Run existing converter script on ``seq_dir`` and verify all expected shards."""
    shard_out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_converter_cmd(kind, entry, seq_dir, shard_out_dir, frames_per_shard=frames_per_shard)

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout)[-1200:]
        raise RuntimeError(f"Converter failed ({kind} {entry.get('seq') or entry.get('name')}):\n{tail}")

    produced: List[Path] = []
    for name in entry["shards"]:
        p = shard_out_dir / name
        if not is_valid_npz(p):
            raise RuntimeError(f"Expected shard missing or invalid after convert: {p}")
        produced.append(p)
    return produced


def write_plan_a_manifests(
    split: Dict[str, Any],
    drive_processed: Path,
) -> Dict[str, Any]:
    """Write ``train_manifest.json`` & ``val_manifest.json`` preserving the exact Plan A split."""
    drive_processed.mkdir(parents=True, exist_ok=True)
    train_present = [name for name in split["train"] if is_valid_npz(drive_processed / name)]
    val_present = [name for name in split["val"] if is_valid_npz(drive_processed / name)]
    missing_train = [name for name in split["train"] if name not in set(train_present)]
    missing_val = [name for name in split["val"] if name not in set(val_present)]

    # Store bare shard filenames so read_manifest_paths() resolves sibling files
    # identically on Google Drive, Colab local NVMe SSD, or any Linux server.
    for fname, items in (("train_manifest.json", train_present), ("val_manifest.json", val_present)):
        tmp = drive_processed / f".{fname}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps({"sequences": items}, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, drive_processed / fname)

    return {
        "train_present": len(train_present),
        "train_total": len(split["train"]),
        "val_present": len(val_present),
        "val_total": len(split["val"]),
        "missing_train": missing_train,
        "missing_val": missing_val,
    }


def ensure_dinov2_weight(drive_root: Path, work_dir: Path) -> None:
    """Ensure ``weights/dinov2_vits14_reg4_pretrain.pth`` exists on Drive."""
    weights_dir = drive_root / "weights"
    target = weights_dir / "dinov2_vits14_reg4_pretrain.pth"
    if target.is_file() and target.stat().st_size >= DINOV2_MIN_BYTES:
        print(f"[weights] Already exists on Drive: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return
    tmp_w = work_dir / "weights_tmp"
    tmp_w.mkdir(parents=True, exist_ok=True)
    print("[weights] Downloading DINOv2-S/14 pretrained weight -> Drive...", flush=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train" / "model" / "download_weights.py"),
        "--weights-dir",
        str(tmp_w),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    local_dino = tmp_w / "dinov2_vits14_reg4_pretrain.pth"
    if local_dino.is_file() and local_dino.stat().st_size >= DINOV2_MIN_BYTES:
        atomic_copy_to_dir(local_dino, weights_dir)
        print(f"[weights] Synced -> {target}")
    shutil.rmtree(tmp_w, ignore_errors=True)


def build_task_list(
    split: Dict[str, Any],
    *,
    only_tartanground: bool = False,
    only_tum: bool = False,
    limit: int = 0,
) -> List[Tuple[str, Dict[str, Any]]]:
    tasks: List[Tuple[str, Dict[str, Any]]] = []
    if not only_tartanground:
        for entry in split["tum"]:
            tasks.append(("tum", entry))
    if not only_tum:
        for entry in split["tartanground"]:
            tasks.append(("tartanground", entry))
    if limit > 0:
        tasks = tasks[:limit]
    return tasks


def run_pipeline(
    *,
    split: Dict[str, Any],
    drive_root: Path,
    work_dir: Path,
    convert_workers: int = 2,
    only_tartanground: bool = False,
    only_tum: bool = False,
    limit: int = 0,
    hf_token: Optional[str] = None,
    skip_weights: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    drive_processed = drive_root / "data" / "processed"
    drive_processed.mkdir(parents=True, exist_ok=True)
    tasks = build_task_list(
        split,
        only_tartanground=only_tartanground,
        only_tum=only_tum,
        limit=limit,
    )

    pending: List[Tuple[str, Dict[str, Any]]] = []
    skipped = 0
    for kind, entry in tasks:
        if sequence_already_complete(drive_processed, entry["shards"]):
            skipped += 1
        else:
            pending.append((kind, entry))

    hf_fast = _enable_hf_transfer_if_available()
    print(
        f"[plan] Total sequences={len(tasks)} | already on Drive={skipped} | "
        f"remaining={len(pending)} | convert_workers={convert_workers} | "
        f"hf_transfer={'ON' if hf_fast else 'off'}"
    )
    print(f"[dest] Google Drive output : {drive_processed}")
    print(f"[work] Local SSD scratch   : {work_dir}")

    if dry_run:
        for idx, (kind, entry) in enumerate(pending[:10], 1):
            label = entry.get("rel") or entry.get("name")
            print(f"  [dry {idx}/{len(pending)}] {kind}: {label} -> {len(entry['shards'])} shard(s)")
        if len(pending) > 10:
            print(f"  ... and {len(pending) - 10} more sequence(s)")
        return {"total": len(tasks), "skipped": skipped, "completed": 0, "failed": []}

    if not skip_weights:
        try:
            ensure_dinov2_weight(drive_root, work_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] DINOv2 weight sync failed (non-fatal): {exc}", flush=True)

    if not pending:
        stats = write_plan_a_manifests(split, drive_processed)
        print(
            f"[done] All sequences already on Drive! Manifests updated: "
            f"{stats['train_present']}/{stats['train_total']} train, "
            f"{stats['val_present']}/{stats['val_total']} val"
        )
        return {"total": len(tasks), "skipped": skipped, "completed": 0, "failed": [], "manifests": stats}

    repo_id = split["tartanground_repo"]
    frames_per_shard = int(split.get("frames_per_shard", 600))
    work_dir.mkdir(parents=True, exist_ok=True)

    # Bounded queues keep peak local SSD usage low (~2-4 active sequences at once)
    dl_queue: "queue.Queue[Optional[Tuple[str, Dict[str, Any], Path, Path]]]" = queue.Queue(
        maxsize=max(2, convert_workers + 1)
    )
    sync_queue: "queue.Queue[Optional[Tuple[str, str, List[Path], Path]]]" = queue.Queue(
        maxsize=max(2, convert_workers + 1)
    )

    lock = threading.Lock()
    completed = 0
    synced_bytes = 0
    failed: List[Tuple[str, str]] = []
    t_start = time.monotonic()

    def _downloader() -> None:
        for kind, entry in pending:
            label = entry.get("rel") or entry.get("name")
            seq_key = entry.get("seq") or entry.get("name")
            raw_root = work_dir / "raw" / seq_key
            try:
                t0 = time.monotonic()
                if kind == "tartanground":
                    seq_dir = download_tartanground_sequence(repo_id, entry, work_dir, token=hf_token)
                else:
                    seq_dir = download_tum_sequence(entry, work_dir)
                dt = time.monotonic() - t0
                print(f"[dl  ] {label} downloaded in {dt:.1f}s", flush=True)
                dl_queue.put((kind, entry, seq_dir, raw_root))
            except Exception as exc:  # noqa: BLE001
                shutil.rmtree(raw_root, ignore_errors=True)
                with lock:
                    failed.append((label, f"download: {exc}"))
                print(f"[fail] {label} download failed: {exc}", flush=True)
        for _ in range(convert_workers):
            dl_queue.put(None)

    def _converter(worker_id: int) -> None:
        while True:
            item = dl_queue.get()
            if item is None:
                dl_queue.task_done()
                return
            kind, entry, seq_dir, raw_root = item
            label = entry.get("rel") or entry.get("name")
            seq_key = entry.get("seq") or entry.get("name")
            local_shards_dir = work_dir / "shards" / seq_key
            try:
                t0 = time.monotonic()
                shards = convert_sequence(
                    kind,
                    entry,
                    seq_dir,
                    local_shards_dir,
                    frames_per_shard=frames_per_shard,
                )
                dt = time.monotonic() - t0
                mb = sum(p.stat().st_size for p in shards) / (1024 ** 2)
                print(
                    f"[conv] (w{worker_id}) {label} -> {len(shards)} shard(s) ({mb:.0f} MiB) in {dt:.1f}s",
                    flush=True,
                )
                # Raw zips are no longer needed once npz conversion finishes!
                shutil.rmtree(raw_root, ignore_errors=True)
                sync_queue.put((label, seq_key, shards, local_shards_dir))
            except Exception as exc:  # noqa: BLE001
                shutil.rmtree(raw_root, ignore_errors=True)
                shutil.rmtree(local_shards_dir, ignore_errors=True)
                with lock:
                    failed.append((label, f"convert: {exc}"))
                print(f"[fail] {label} convert failed: {exc}", flush=True)
            finally:
                dl_queue.task_done()

    def _syncer() -> None:
        nonlocal completed, synced_bytes
        while True:
            item = sync_queue.get()
            if item is None:
                sync_queue.task_done()
                return
            label, _seq_key, shards, local_shards_dir = item
            try:
                t0 = time.monotonic()
                seq_bytes = 0
                for sp in shards:
                    seq_bytes += sp.stat().st_size
                    atomic_copy_to_dir(sp, drive_processed)
                    sp.unlink(missing_ok=True)
                shutil.rmtree(local_shards_dir, ignore_errors=True)
                dt = time.monotonic() - t0
                with lock:
                    completed += 1
                    synced_bytes += seq_bytes
                    done_total = skipped + completed
                    elapsed = max(time.monotonic() - t_start, 1e-6)
                    rem = max(0, len(pending) - completed - len(failed))
                    eta_min = (rem * (elapsed / max(completed, 1))) / 60.0
                    print(
                        f"[sync] [{done_total}/{len(tasks)}] {label} -> Drive "
                        f"({seq_bytes / (1024**2):.0f} MiB in {dt:.1f}s | "
                        f"total synced {synced_bytes / (1024**3):.2f} GiB | ETA ~{eta_min:.1f} min)",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001
                shutil.rmtree(local_shards_dir, ignore_errors=True)
                with lock:
                    failed.append((label, f"sync: {exc}"))
                print(f"[fail] {label} Drive sync failed: {exc}", flush=True)
            finally:
                sync_queue.task_done()

    dl_thread = threading.Thread(target=_downloader, name="downloader", daemon=True)
    conv_threads = [
        threading.Thread(target=_converter, args=(i + 1,), name=f"converter-{i + 1}", daemon=True)
        for i in range(max(1, convert_workers))
    ]
    sync_thread = threading.Thread(target=_syncer, name="drive-syncer", daemon=True)

    try:
        dl_thread.start()
        for t in conv_threads:
            t.start()
        sync_thread.start()

        dl_thread.join()
        for t in conv_threads:
            t.join()
        sync_queue.put(None)
        sync_thread.join()
    finally:
        stats = write_plan_a_manifests(split, drive_processed)
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"\n[done] Finished: {skipped + completed}/{len(tasks)} sequences ready on Drive "
        f"(newly synced {synced_bytes / (1024**3):.2f} GiB, failed={len(failed)})."
    )
    print(
        f"[manifest] {drive_processed}/train_manifest.json ({stats['train_present']}/{stats['train_total']}), "
        f"val_manifest.json ({stats['val_present']}/{stats['val_total']})"
    )
    if failed:
        print("[warn] Failed sequences (re-run the exact same command to resume/retry):")
        for lbl, err in failed:
            print(f"  - {lbl}: {err}")
    return {
        "total": len(tasks),
        "skipped": skipped,
        "completed": completed,
        "failed": failed,
        "manifests": stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="High-speed resumable Plan A dataset downloader & converter -> Google Drive."
    )
    parser.add_argument(
        "--drive-root",
        type=Path,
        default=Path("/content/drive/MyDrive/lingbot_mono_vo"),
        help="Target Google Drive project directory (writes shards to <drive-root>/data/processed).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/content/tmp_dataset_work"),
        help="Local NVMe scratch directory (cleaned after each sequence; peak ~4-8 GiB).",
    )
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--convert-workers",
        type=int,
        default=2,
        help="Parallel CPU sequence converters (default 2; use 2-4 on High-RAM CPU VMs).",
    )
    parser.add_argument("--only-tartanground", action="store_true")
    parser.add_argument("--only-tum", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N sequences (for testing).")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional HF token to raise rate limits.")
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    split = load_plan_a_split(args.split_file)
    token = args.hf_token or os.environ.get("HF_TOKEN") or None
    result = run_pipeline(
        split=split,
        drive_root=args.drive_root,
        work_dir=args.work_dir,
        convert_workers=max(1, int(args.convert_workers)),
        only_tartanground=args.only_tartanground,
        only_tum=args.only_tum,
        limit=max(0, int(args.limit)),
        hf_token=token,
        skip_weights=args.skip_weights,
        dry_run=args.dry_run,
    )
    return 1 if result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
