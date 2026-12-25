#!/usr/bin/env python3
"""Dataset downloader whose default output is the sibling ``../datasets`` folder.

Thin wrapper around ``scripts/dataset/download/download_datasets.py``: it injects
``--output-dir <repo_parent>/datasets`` unless the caller passes ``--output-dir``
explicitly.

TUM RGB-D is handled here too: plain ``--dataset tum_rgbd`` goes through the
HuggingFace/direct-link downloader, while TUM-only extras (``--to-shard``,
``--make-videos``, ``--only``, ``--frames-dir``, ``--videos-dir``,
``--shard-dir``, ``--fps``, ``--max-frames``, ``--list``) are routed to
``scripts/dataset/download/fetch_tum_samples.py`` with
``--raw-dir <repo_parent>/datasets/tum_rgbd``.

``--extract`` is deliberately rejected: the download zone stores originals
only. Extraction belongs to ``datasets/train/stage.py``, which keeps the
originals readable for reproducibility.

Examples
--------
    python datasets/download/download.py --dataset tartanground --preset smoke --hf-mirror
    python datasets/download/download.py --dataset grandtour --minimal --hf-mirror --yes
    python datasets/download/download.py --dataset all --preset small --dry-run
    python datasets/download/download.py --dataset tum_rgbd --hf-mirror
    python datasets/download/download.py --dataset tum_rgbd --to-shard
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOWNLOAD_DIR = ROOT.parent / "datasets"
DOWNLOADER = ROOT / "scripts" / "dataset" / "download" / "download_datasets.py"
TUM_FETCHER = ROOT / "scripts" / "dataset" / "download" / "fetch_tum_samples.py"
TUM_DIR = DOWNLOAD_DIR / "tum_rgbd"

DEFAULT_ARGS: tuple[tuple[str, str], ...] = (("--output-dir", str(DOWNLOAD_DIR)),)

# Options understood by scripts/dataset/download/fetch_tum_samples.py only.
TUM_BOOL_FLAGS = {"--to-shard", "--make-videos", "--list"}
# Shared bool flags forwarded to both downloaders without forcing TUM routing.
SHARED_BOOL_FLAGS = {"--no-proxy"}
TUM_VALUE_FLAGS = {
    "--only",
    "--fps",
    "--max-frames",
    "--raw-dir",
    "--frames-dir",
    "--shard-dir",
    "--videos-dir",
}
TUM_FLAGS = TUM_BOOL_FLAGS | TUM_VALUE_FLAGS


def build_command(
    argv: Sequence[str],
    script: Path = DOWNLOADER,
    defaults: Iterable[tuple[str, str]] = DEFAULT_ARGS,
) -> list[str]:
    """Inject default flags only when the caller did not pass them."""
    args = list(argv)
    provided = {arg.split("=", 1)[0] for arg in args if arg.startswith("--")}
    for flag, value in reversed(list(defaults)):
        if flag not in provided:
            args = [flag, value, *args]
    return [sys.executable, str(script), *args]


def dataset_values(argv: Sequence[str]) -> list[str]:
    """Read the values after ``--dataset`` (``nargs='+'`` in the underlying CLI)."""
    args = list(argv)
    for index, arg in enumerate(args):
        if arg == "--dataset":
            values: list[str] = []
            for nxt in args[index + 1:]:
                if nxt.startswith("--"):
                    break
                values.append(nxt)
            return values
        if arg.startswith("--dataset="):
            return arg.split("=", 1)[1].replace(",", " ").split()
    return []


def tum_args(argv: Sequence[str]) -> list[str]:
    """Keep only the options understood by ``scripts/dataset/download/fetch_tum_samples.py``.

    HF-only flags (``--dataset``, ``--hf-mirror``, ``--preset``, ...) and their
    values are dropped so the TUM fetcher receives a clean argv.
    """
    args = list(argv)
    kept: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if not arg.startswith("--"):
            index += 1
            continue
        name, has_inline, _ = arg.partition("=")
        takes_value = name in TUM_VALUE_FLAGS
        if name in TUM_BOOL_FLAGS or name in SHARED_BOOL_FLAGS or takes_value:
            kept.append(arg)
        index += 1
        if not has_inline:
            while index < len(args) and not args[index].startswith("--"):
                if takes_value:
                    kept.append(args[index])
                index += 1
    return kept


def build_tum_command(argv: Sequence[str]) -> list[str]:
    """Command for ``scripts/dataset/download/fetch_tum_samples.py`` with the download-zone raw dir."""
    defaults = (("--raw-dir", str(TUM_DIR)),)
    return build_command(tum_args(argv), script=TUM_FETCHER, defaults=defaults)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--extract" in args:
        print(
            "[error] 下载区只存放原始文件，不在下载目录就地解压。\n"
            "        解压到训练区：python datasets/train/stage.py --dataset all"
        )
        return 2

    requested = {arg.split("=", 1)[0] for arg in args if arg.startswith("--")}
    tum_only = requested & TUM_FLAGS
    if tum_only:
        if dataset_values(args) != ["tum_rgbd"]:
            print(
                "[error] TUM 专用参数只能与 --dataset tum_rgbd 一起使用："
                f"{', '.join(sorted(tum_only))}"
            )
            return 2
        command = build_tum_command(args)
    else:
        command = build_command(args)
    print("[run] " + " ".join(command))
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
