#!/usr/bin/env python3
"""Download Apache-2.0 pretrained weights required by LingBot-Mono-VO.

Weights downloaded:
  1. DINOv2 ViT-S/14 w/ registers (Student init, ~88 MB, Apache-2.0)
  2. Sky segmentation ONNX        (Outdoor sky mask filter, ~176 MB, ships in robbyant/lingbot-map)
  3. LingBot-Map v1 checkpoint    (LEGACY, ~4.6 GB, only with --with-legacy-teacher)

LingBot-Map 2.0 teacher weights are NOT fetched here: they ship inside the 2.0 repo
(``checkpoints/base-streaming/model_weights.pt`` + ``config.json``).
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DINOV2_VITS14_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth"
)
DINOV2_MIN_BYTES = 80_000_000  # real file is ~88.3 MB; anything smaller is truncated
# SkySeg ONNX ships inside the LingBot-Map v1 repo (file name: skyseg_batch.onnx).
# The previously referenced `JianyuanWang/skyseg` repo returns HTTP 401 and has no `skyseg.onnx`.
SKYSEG_HF_REPO = "robbyant/lingbot-map"
SKYSEG_FILENAME = "skyseg_batch.onnx"


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _download_file(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 1,
    timeout: float = 60.0,
    retries: int = 6,
    chunk_size: int = 1 << 20,
) -> None:
    """Resumable download with per-read timeout and retry/backoff.

    ``dl.fbaipublicfiles.com`` frequently stalls mid-transfer from mainland China and
    ``urllib.request.urlretrieve`` has no timeout, so it hangs forever. This version
    keeps a ``.part`` file, resumes with an HTTP ``Range`` header, and gives up after
    ``retries`` consecutive failures instead of blocking the whole setup.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        # A previous run left a truncated file (e.g. killed download). Resume it.
        print(f"[repair] {dest.name} is truncated ({_human(dest.stat().st_size)}); resuming")
        if tmp.exists() and tmp.stat().st_size >= dest.stat().st_size:
            dest.unlink()
        else:
            dest.replace(tmp)

    print(f"[get] {url} -> {dest}")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        offset = tmp.stat().st_size if tmp.exists() else 0
        request = urllib.request.Request(url)
        if offset > 0:
            request.add_header("Range", f"bytes={offset}-")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                mode = "ab"
                if offset and getattr(response, "status", 200) != 206:
                    print("[warn] server ignored Range; restarting from byte 0")
                    offset, mode = 0, "wb"
                total = response.headers.get("Content-Length")
                total = int(total) + offset if total else None
                done = offset
                if offset:
                    print(f"[resume] from {_human(offset)} ({'?' if total is None else _human(total)})")
                with open(tmp, mode) as handle:
                    while True:
                        block = response.read(chunk_size)
                        if not block:
                            break
                        handle.write(block)
                        done += len(block)
                        if total:
                            pct = 100.0 * done / total
                            print(f"\r  {pct:5.1f}%  {_human(done)} / {_human(total)}", end="")
                if done:
                    print()
            final = tmp.stat().st_size
            if final < min_bytes:
                raise IOError(f"downloaded only {_human(final)} (< {_human(min_bytes)})")
            tmp.replace(dest)
            print(f"[done] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # Range not satisfiable -> .part is already complete/bogus
                tmp.replace(dest)
                print(f"[done] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
                return
            last_error = exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
        kept = tmp.stat().st_size if tmp.exists() else 0
        print(
            f"[warn] attempt {attempt}/{retries} failed ({type(last_error).__name__}: {last_error}); "
            f"kept {_human(kept)}"
        )
        if attempt < retries:
            time.sleep(min(2.0 * attempt, 10.0))
    raise SystemExit(
        f"[error] could not download {url} after {retries} attempts. "
        f"Partial data kept at {tmp}. Retry this command (it resumes), or pass a mirror "
        f"with --dinov2-url / copy the file in manually."
    )


def download_dinov2(weights_dir: Path, url: str = DINOV2_VITS14_URL, **kwargs: object) -> None:
    _download_file(url, weights_dir / "dinov2_vits14_reg4_pretrain.pth", min_bytes=DINOV2_MIN_BYTES, **kwargs)  # type: ignore[arg-type]


def download_skyseg(weights_dir: Path, hf_mirror: bool) -> None:
    dest = weights_dir / SKYSEG_FILENAME
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest}")
        return
    if hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=SKYSEG_HF_REPO,
            filename=SKYSEG_FILENAME,
            local_dir=str(weights_dir),
        )
        print(f"[done] Saved {dest}")
    except Exception as exc:  # non-fatal: sky mask is optional in the data pipeline
        print(f"[warn] SkySeg download failed ({exc}); continuing without sky mask.")


def download_lingbot_map(weights_dir: Path, filename: str, source: str, hf_mirror: bool) -> None:
    dest = weights_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / 1e9:.2f} GB)")
        return

    weights_dir.mkdir(parents=True, exist_ok=True)
    if source == "modelscope":
        print(f"[modelscope] Downloading Robbyant/lingbot-map ({filename}) -> {weights_dir}")
        cmd = [
            "modelscope",
            "download",
            "--model",
            "Robbyant/lingbot-map",
            filename,
            "--local_dir",
            str(weights_dir),
        ]
        try:
            subprocess.run(cmd, check=True)
            return
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(f"[warn] ModelScope download failed ({exc}); falling back to HuggingFace...")

    if hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    from huggingface_hub import hf_hub_download

    print(f"[hf] Downloading robbyant/lingbot-map ({filename}) -> {weights_dir}")
    hf_hub_download(
        repo_id="robbyant/lingbot-map",
        filename=filename,
        local_dir=str(weights_dir),
    )
    print(f"[done] Saved {dest}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained weights for LingBot-Mono-VO.")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument(
        "--teacher-ckpt",
        default="lingbot-map.pt",
        choices=["lingbot-map.pt", "lingbot-map-long.pt"],
        help="LingBot-Map v1 checkpoint variant (Apache-2.0).",
    )
    parser.add_argument(
        "--source",
        default="modelscope",
        choices=["modelscope", "huggingface"],
        help="Preferred download source for LingBot-Map Teacher checkpoint.",
    )
    parser.add_argument("--hf-mirror", action="store_true", help="Use https://hf-mirror.com.")
    parser.add_argument(
        "--dinov2-url",
        default=DINOV2_VITS14_URL,
        help="Override the DINOv2-S/14 checkpoint URL (use a mirror if Meta's CDN stalls).",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-read socket timeout in seconds.")
    parser.add_argument("--retries", type=int, default=6, help="Download attempts before giving up.")
    parser.add_argument(
        "--with-legacy-teacher",
        action="store_true",
        help="Also download the RETIRED LingBot-Map v1 teacher checkpoint (4.6 GB). "
        "Not needed for the LingBot-Map 2.0 pipeline: 2.0 weights ship inside the 2.0 repo "
        "(checkpoints/base-streaming/model_weights.pt + config.json).",
    )
    args = parser.parse_args()

    download_dinov2(args.weights_dir, url=args.dinov2_url, timeout=args.timeout, retries=args.retries)
    download_skyseg(args.weights_dir, hf_mirror=args.hf_mirror)
    if args.with_legacy_teacher:
        download_lingbot_map(args.weights_dir, args.teacher_ckpt, args.source, args.hf_mirror)
    else:
        print(
            "[skip] LingBot-Map v1 teacher checkpoint not downloaded "
            "(v1 source is retired; use the 2.0 repo weights). "
            "Pass --with-legacy-teacher only if you still need it."
        )

    print("\nAll requested weights are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
