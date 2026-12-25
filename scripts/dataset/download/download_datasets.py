#!/usr/bin/env python3
"""Server-ready, resumable dataset downloader for LingBot-Mono-VO.

Supported datasets:
  - tartanground : CMU AirLab TartanGround (HuggingFace: theairlabcmu/TartanGround)
  - grandtour    : ETH Zurich ANYmal-D GrandTour (HuggingFace: leggedrobotics/grand_tour_dataset)
  - tum_rgbd     : TUM RGB-D indoor & Pioneer ground-robot sequences (direct HTTPS)

Examples:
  # This repo's 4 TartanGround sequences + GrandTour ETH-1 (~5 GB) via China mirror:
  #   --dataset tartanground --scenes AbandonedCable AbandonedFactory \
  #       --max-sequences-per-scene 2 --max-download-gb 6 --hf-mirror
  #   --dataset grandtour --scenes 2024-10-01-11-29-55 --minimal --hf-mirror
  # NOTE: --preset only caps the number of top-level scenes/missions, NOT the
  # sub-sequences inside a scene. TartanGround holds hundreds of sub-sequences
  # per scene, so ALWAYS pass --max-sequences-per-scene (otherwise "smoke"
  # means two whole scenes, measured at ~51.6 GB).

  # Inspect matched remote files without downloading:
  python scripts/dataset/download/download_datasets.py --dataset tartanground --preset small --hf-mirror --dry-run

  # Download medium TartanGround (front RGB + metric depth + poses only, skips LiDAR/semantics):
  python scripts/dataset/download/download_datasets.py --dataset tartanground --preset medium --hf-mirror --workers 8
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DOWNLOAD_DIR = REPO_ROOT.parent / "datasets"
PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)


TUM_SEQUENCES = {
    "smoke": [
        (
            "freiburg1_desk",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        ),
        (
            "freiburg2_pioneer_slam",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam.tgz",
        ),
    ],
    "small": [
        (
            "freiburg1_desk",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        ),
        (
            "freiburg2_pioneer_slam",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_slam.tgz",
        ),
        (
            "freiburg2_pioneer_360",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_360.tgz",
        ),
        (
            "freiburg3_long_office_household",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz",
        ),
    ],
}

# Number of top-level scene/mission folders to pull per preset for huge HF datasets
PRESET_SCENE_LIMITS = {
    "smoke": 2,
    "small": 8,
    "medium": 20,
    "full": None,
}

# TartanGround ships ONE ZIP PER MODALITY (verified against the HF tree):
#   scene/Data_omni/P0000/image_lcam_front.zip
#   scene/Data_omni/P0000/depth_lcam_front.zip
#   scene/Data_omni/P0000/metadata.zip      <-- poses + intrinsics live here
# There is NO `pose_lcam_front` / `cam_info` file, so those patterns matched nothing.
TARTANGROUND_MODALITY_PATTERNS = [
    "*/image_lcam_front.zip",
    "*/depth_lcam_front.zip",
    "*/metadata.zip",
    "README*",
]

# GrandTour ships per-sensor TARs under <mission>/data and <mission>/images.
# Ground truth is `cpt7_ie_tc_odometry` (Novatel Inertial Explorer tightly coupled
# solution in ENU, the highest-precision reference); there is no `*gt*` file.
# `tf.tar` is an empty zarr in practice (only .zattrs/.zgroup) — not useful.
GRANDTOUR_MODALITY_PATTERNS = [
    "*/images/hdr_front.tar",
    "*/images/alphasense_front_center.tar",
    "*/images/zed2i_left_images.tar",
    "*/data/cpt7_ie_tc_odometry.tar",
    "*/data/cpt7_ie_tc_tf.tar",
    "*/data/dlio_odometry.tar",
    "*/data/tf.tar",
    "*/metadata/*caminfo.yaml",
    "*/metadata/tf.yaml",
    "README*",
]

# `--minimal`: one camera + ground truth + transforms only. Drops the two extra
# camera streams (alphasense/zed2i) and the Dlio odometry TAR, which roughly
# cuts the download to a third. Enough to build monocular VO shards.
GRANDTOUR_MINIMAL_PATTERNS = [
    "*/images/hdr_front.tar",
    "*/data/cpt7_ie_tc_odometry.tar",
    "*/data/cpt7_ie_tc_tf.tar",
    "*/data/tf.tar",
    "*/metadata/*caminfo.yaml",
    "*/metadata/tf.yaml",
    "README*",
]

# How many leading path components identify one independent sequence.
#   TartanGround: scene/Data_omni/P0000  -> 3
#   GrandTour   : 2024-10-01-11-29-55    -> 1
SEQUENCE_KEY_DEPTH = {
    "tartanground": 3,
    "grandtour": 1,
}

# Rough per-sequence byte estimate used when remote sizes cannot be sampled.
FALLBACK_SEQ_GB = {
    "tartanground": 1.6,
    "grandtour": 4.0,
}


def _configure_proxy(no_proxy: bool) -> None:
    if not no_proxy:
        return
    cleared = [k for k in PROXY_ENV_KEYS if os.environ.pop(k, None) is not None]
    os.environ["no_proxy"] = "*"
    os.environ["NO_PROXY"] = "*"
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    print(f"[net] Proxy disabled (cleared: {', '.join(cleared) if cleared else 'none'})")


def _patch_httpx2_brotli() -> None:
    """Work around httpx2 2.18+ passing output_buffer_limit kwarg to brotli 1.1.0."""
    try:
        import brotli
        from httpx2 import _decoders  # type: ignore[import-not-found]
    except Exception:
        return
    try:
        brotli.Decompressor().process(b"", output_buffer_limit=1024)
        return  # brotli already supports output_buffer_limit
    except TypeError:
        pass

    orig_init = _decoders.BrotliDecoder.__init__

    def _compat_init(self) -> None:
        orig_init(self)
        proc = self._decompress
        self._decompress = lambda data, output_buffer_limit=0: proc(data)

    _decoders.BrotliDecoder.__init__ = _compat_init  # type: ignore[method-assign]


def _configure_hf_env(use_mirror: bool, token: str | None) -> None:
    _patch_httpx2_brotli()
    if use_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[HF] Using mirror: https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    if token:
        os.environ["HF_TOKEN"] = token


def _download_url_resumable(url: str, dest: Path, dry_run: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] Already exists: {dest}")
        return
    if dry_run:
        print(f"  [dry-run] Would download {url} -> {dest}")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    req = urllib.request.Request(url, headers=headers)
    print(f"  [get] {url} -> {dest} (resume={existing} bytes)")

    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if resp.status == 206 else "wb"
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) + (existing if resp.status == 206 else 0) if total else None
        downloaded = existing if resp.status == 206 else 0
        t0 = time.monotonic()
        session_bytes = 0
        with open(tmp, mode) as f:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                session_bytes += len(chunk)
                elapsed = max(time.monotonic() - t0, 1e-3)
                speed_mbs = session_bytes / elapsed / (1024 * 1024)
                if total_bytes:
                    pct = 100.0 * downloaded / total_bytes
                    print(
                        f"\r    {downloaded / 1e6:7.1f} / {total_bytes / 1e6:7.1f} MB "
                        f"({pct:5.1f}%, {speed_mbs:5.2f} MB/s)",
                        end="",
                        flush=True,
                    )
        print()
    if total_bytes is not None and downloaded < total_bytes:
        raise IOError(
            f"Truncated download for {dest.name}: got {downloaded} / {total_bytes} bytes; "
            "keeping .part for resume."
        )
    tmp.replace(dest)


def download_tum_rgbd(output_dir: Path, preset: str, dry_run: bool) -> None:
    target = output_dir / "tum_rgbd"
    seq_list = TUM_SEQUENCES["smoke"] if preset == "smoke" else TUM_SEQUENCES["small"]
    print(f"\n=== [TUM RGB-D] preset={preset}, {len(seq_list)} sequence(s) -> {target} ===")
    for name, url in seq_list:
        archive = target / f"{name}.tgz"
        _download_url_resumable(url, archive, dry_run=dry_run)
        if not dry_run and archive.exists():
            extract_marker = target / f".extracted_{name}"
            if not extract_marker.exists():
                print(f"  [extract] {archive} -> {target}")
                try:
                    with tarfile.open(archive, "r:gz") as tf:
                        tf.extractall(path=target)
                    extract_marker.touch()
                except (EOFError, tarfile.TarError, OSError) as exc:
                    print(f"  [warn] Corrupted archive {archive} ({exc}); removing so next retry re-downloads it")
                    archive.unlink(missing_ok=True)
                    raise


def _select_hf_patterns(
    repo_id: str,
    preset: str,
    modality_patterns: Sequence[str],
    explicit_scenes: Sequence[str],
    all_modalities: bool,
    sequence_depth: int = 1,
    max_sequences: int | None = None,
) -> List[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    print(f"  [hf] Listing remote repository structure: {repo_id} ...")
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")

    top_dirs = sorted({f.split("/")[0] for f in all_files if "/" in f and not f.startswith(".")})
    limit = PRESET_SCENE_LIMITS[preset]

    if explicit_scenes:
        selected_dirs = [d for d in top_dirs if any(s in d for s in explicit_scenes)]
    elif limit is not None:
        selected_dirs = top_dirs[:limit]
    else:
        selected_dirs = top_dirs

    print(
        f"  [hf] Found {len(all_files)} total files across {len(top_dirs)} top-level dirs; "
        f"selected {len(selected_dirs)} dir(s): {selected_dirs[:6]}"
        + (" ..." if len(selected_dirs) > 6 else "")
    )

    matched: List[str] = []
    for f in all_files:
        # Always include root metadata files
        if "/" not in f:
            if any(fnmatch.fnmatch(f, p) for p in ("*.json", "*.yaml", "*.txt", "*.md", "*.parquet")):
                matched.append(f)
            continue
        top = f.split("/")[0]
        if top not in selected_dirs:
            continue
        if all_modalities or any(fnmatch.fnmatch(f.lower(), p.lower()) for p in modality_patterns):
            matched.append(f)

    # Limit the number of SUB-sequences per scene. Without this, a single
    # TartanGround scene expands to ~1000 sequences x ~1.6 GB = >1 TB.
    if max_sequences is not None and max_sequences > 0:
        def seq_key(path: str) -> str:
            return "/".join(path.split("/")[:sequence_depth])

        per_scene: dict[str, set[str]] = {d: set() for d in selected_dirs}
        for f in matched:
            if "/" not in f:
                continue
            per_scene.setdefault(f.split("/")[0], set()).add(seq_key(f))

        kept: dict[str, set[str]] = {
            scene: set(sorted(keys)[:max_sequences]) for scene, keys in per_scene.items()
        }
        before = len(matched)
        matched = [
            f
            for f in matched
            if "/" not in f or (seq_key(f) in kept.get(f.split("/")[0], set()))
        ]
        print(
            f"  [hf] Sequence cap {max_sequences}/scene applied: "
            f"{before} -> {len(matched)} file(s), "
            f"{sum(len(v) for v in kept.values())} sequence(s) total."
        )

    return matched


def _estimate_total_gb(repo_id: str, files: Sequence[str], fallback_per_seq_gb: float) -> float:
    """Sum real remote file sizes for the matched subset.

    ``list_repo_files`` returns no sizes, and HEAD requests through the mirror do
    not expose ``x-linked-size`` for LFS blobs (that made the first version report
    ~0.2 GB for a ~6 GB GrandTour download). ``list_repo_tree`` on the *selected*
    scene/mission directories only is cheap and returns exact sizes.
    """
    import urllib.request

    top_dirs = sorted({f.split("/")[0] for f in files if "/" in f})
    if not top_dirs:
        return 0.0

    total = 0
    try:
        from huggingface_hub import HfApi

        wanted = set(files)
        api = HfApi()
        for d in top_dirs:
            for entry in api.list_repo_tree(
                repo_id=repo_id,
                repo_type="dataset",
                path_in_repo=d,
                recursive=True,
                expand=True,
            ):
                size = getattr(entry, "size", None)
                if size and getattr(entry, "path", None) in wanted:
                    total += int(size)
        if total > 0:
            return total / 1e9
    except Exception as exc:
        print(f"  [size] Remote size lookup failed ({exc}); falling back to sampling.")

    # Fallback: sample HEAD requests (best effort).
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    sample = [f for f in files if "/" in f]
    step = max(1, len(sample) // 12)
    sizes: List[int] = []
    for f in sample[::step][:12]:
        url = f"{base}/datasets/{repo_id}/resolve/main/{f}"
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                length = resp.headers.get("Content-Length") or resp.headers.get("x-linked-size")
                if length:
                    sizes.append(int(length))
        except Exception:
            continue

    if not sizes:
        return fallback_per_seq_gb
    return len(files) * (sum(sizes) / len(sizes)) / 1e9


def _warn_incomplete_grandtour(target: Path) -> None:
    """Print a loud warning when a downloaded GrandTour mission has no images.

    Some missions (or interrupted downloads) end up with only ``metadata/`` and the
    empty ``tf.tar``; they cannot be trained on, so say it right after the download
    instead of letting the user discover it later.
    """
    missions = sorted(p for p in target.iterdir() if p.is_dir())
    broken = [m.name for m in missions if not (m / "images" / "hdr_front.tar").is_file()]
    if not broken:
        return
    print(
        f"  [warn] {len(broken)} mission(s) missing images/hdr_front.tar (unusable): "
        f"{', '.join(broken)}"
    )
    print(
        "         fill one with: python scripts/dataset/download/download_datasets.py --dataset grandtour "
        "--minimal --hf-mirror --scenes <mission> --yes"
    )


def _extract_archives(target: Path) -> None:
    """Extract downloaded .zip / .tar archives in-place (TartanGround ships zips)."""
    import zipfile

    for archive in sorted(target.rglob("*")):
        if not archive.is_file():
            continue
        out = archive.with_suffix("")
        if archive.suffix.lower() == ".zip" and not out.exists():
            print(f"  [unzip] {archive.name}")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(path=out)
        elif archive.suffix.lower() in {".tar"} and not out.exists():
            print(f"  [untar] {archive.name}")
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tf:
                tf.extractall(path=out)


def download_hf_dataset(
    repo_id: str,
    local_subdir: str,
    output_dir: Path,
    preset: str,
    modality_patterns: Sequence[str],
    explicit_scenes: Sequence[str],
    all_modalities: bool,
    workers: int,
    dry_run: bool,
    max_sequences: int | None = None,
    max_download_gb: float = 0.0,
    assume_yes: bool = False,
    extract: bool = False,
) -> None:
    from huggingface_hub import snapshot_download

    target = output_dir / local_subdir
    print(f"\n=== [{local_subdir}] repo={repo_id}, preset={preset} -> {target} ===")
    matched = _select_hf_patterns(
        repo_id=repo_id,
        preset=preset,
        modality_patterns=modality_patterns,
        explicit_scenes=explicit_scenes,
        all_modalities=all_modalities,
        sequence_depth=SEQUENCE_KEY_DEPTH.get(local_subdir, 1),
        max_sequences=max_sequences,
    )
    print(f"  [hf] Matched {len(matched)} file(s) for download.")

    est_gb = _estimate_total_gb(repo_id, matched, FALLBACK_SEQ_GB.get(local_subdir, 2.0))
    print(f"  [size] Estimated download: ~{est_gb:.1f} GB")

    if dry_run:
        for sample in matched[:20]:
            print(f"    - {sample}")
        if len(matched) > 20:
            print(f"    ... ({len(matched) - 20} more files)")
        return

    if not matched:
        print("  [warn] No files matched the filter patterns. Try passing --all-modalities.")
        return

    if max_download_gb > 0 and est_gb > max_download_gb and not assume_yes:
        print(
            f"  [ABORT] Estimated {est_gb:.1f} GB exceeds --max-download-gb {max_download_gb:.1f}.\n"
            f"          Lower --max-sequences-per-scene / --preset, or re-run with --yes."
        )
        return

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=matched,
        max_workers=workers,
    )
    print(f"  [done] Downloaded {local_subdir} -> {target}")

    if local_subdir == "grandtour":
        _warn_incomplete_grandtour(target)

    if extract:
        print("  [extract] Unpacking archives ...")
        _extract_archives(target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download open-source quadruped & ground-robot VO datasets on a server."
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        choices=["tartanground", "grandtour", "tum_rgbd", "all"],
        help="Datasets to download.",
    )
    parser.add_argument(
        "--preset",
        default="smoke",
        choices=["smoke", "small", "medium", "full"],
        help="Top-level scene/mission count (default: smoke = 2). Does NOT cap "
        "sub-sequences; TartanGround also needs --max-sequences-per-scene.",
    )
    parser.add_argument(
        "--scenes",
        nargs="*",
        default=[],
        help="Optional substring filter for specific scene/mission folder names.",
    )
    parser.add_argument(
        "--all-modalities",
        action="store_true",
        help="Download all modalities (including LiDAR/rear cameras). Default fetches front RGB+depth+pose only.",
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Smallest usable subset. GrandTour: only hdr_front + Novatel IE GT + tf + caminfo "
        "(skips alphasense/zed2i cameras and Dlio odometry, ~1/3 the size).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DOWNLOAD_DIR,
        help=f"Root directory to save raw datasets (default: {DEFAULT_DOWNLOAD_DIR}).",
    )
    parser.add_argument(
        "--hf-mirror",
        action="store_true",
        help="Use https://hf-mirror.com for fast HuggingFace downloads in mainland China.",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Bypass HTTP(S)/ALL proxy environment variables for direct downloads.",
    )
    parser.add_argument("--hf-token", type=str, default=None, help="Optional HuggingFace token.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers.")
    parser.add_argument(
        "--max-sequences-per-scene",
        type=int,
        default=None,
        help="Cap sub-sequences downloaded per scene/mission (REQUIRED for TartanGround: "
        "one scene holds ~1000 sequences x ~1.6 GB).",
    )
    parser.add_argument(
        "--max-download-gb",
        type=float,
        default=0.0,
        help="Abort if the estimated download exceeds this size (0 = no limit).",
    )
    parser.add_argument("--yes", action="store_true", help="Skip the size guard confirmation.")
    parser.add_argument("--extract", action="store_true", help="Unpack downloaded .zip/.tar archives in place.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matched files without downloading.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _configure_proxy(args.no_proxy)
    _configure_hf_env(args.hf_mirror, args.hf_token)

    datasets = ["tum_rgbd", "tartanground", "grandtour"] if "all" in args.dataset else args.dataset

    for ds in datasets:
        if ds == "tum_rgbd":
            download_tum_rgbd(args.output_dir, args.preset, args.dry_run)
        elif ds == "tartanground":
            download_hf_dataset(
                repo_id="theairlabcmu/TartanGround",
                local_subdir="tartanground",
                output_dir=args.output_dir,
                preset=args.preset,
                modality_patterns=TARTANGROUND_MODALITY_PATTERNS,
                explicit_scenes=args.scenes,
                all_modalities=args.all_modalities,
                workers=args.workers,
                dry_run=args.dry_run,
                max_sequences=args.max_sequences_per_scene,
                max_download_gb=args.max_download_gb,
                assume_yes=args.yes,
                extract=args.extract,
            )
        elif ds == "grandtour":
            download_hf_dataset(
                repo_id="leggedrobotics/grand_tour_dataset",
                local_subdir="grandtour",
                output_dir=args.output_dir,
                preset=args.preset,
                modality_patterns=(
                    GRANDTOUR_MINIMAL_PATTERNS if args.minimal else GRANDTOUR_MODALITY_PATTERNS
                ),
                explicit_scenes=args.scenes,
                all_modalities=args.all_modalities,
                workers=args.workers,
                dry_run=args.dry_run,
                max_sequences=args.max_sequences_per_scene,
                max_download_gb=args.max_download_gb,
                assume_yes=args.yes,
                extract=args.extract,
            )

    print("\nAll requested dataset operations finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
