#!/usr/bin/env python3
"""Extract an ordered frame folder from a raw dataset archive (TartanGround / GrandTour).

Why this exists
---------------
The training pipeline consumes ``data/frames/<seq>/*.jpg|png``, but both raw
datasets ship images *inside* archives:

    TartanGround : <scene>/Data_omni/P0000/image_lcam_front.zip   (png, id-like names)
    GrandTour    : <mission>/images/hdr_front.tar                 (jpeg, 000000.jpeg ...)

Downstream tools (``run_teacher.py`` -> ``convert_v2_npz.py``) rely on the file
*sort order* being the temporal order. This script extracts the images in sorted
order and renames them to zero-padded sequential names.

By default every frame is kept (``--stride 1 --max-frames 0``). Subsampling is
only a cost knob for the teacher path: TartanGround ships real depth *and* real
poses, so it should go through ``scripts/dataset/convert/convert_tartan_gt.py`` instead (no
teacher, no frame loss) — see ``datasets/train/README.md`` §4.3 and ``docs/10``.

Examples
--------
# GrandTour: all 3387 jpegs (staged directory; the tar in datasets/download also works)
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
    --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
    --seq gt_20241001_112955 --overwrite

# TartanGround teacher path (prefer convert_tartan_gt.py): all 609 pngs
python scripts/dataset/frames/extract_dataset_frames.py --dataset tartanground \
    --src datasets/train/tartanground/AbandonedCable/Data_diff/P1000/image_lcam_front \
    --seq tg_abandonedcable_p1000 --overwrite

# Only inspect what would be extracted
python scripts/dataset/frames/extract_dataset_frames.py --dataset grandtour \
    --src datasets/train/grandtour/2024-10-01-11-29-55/images/hdr_front \
    --seq gt_demo --list
"""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path
from typing import List

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_FRAMES_DIR = Path("data/frames")


class _Source:
    """Open one archive/directory once and read only the selected members.

    Keeping the archive open for the whole extraction avoids holding all image
    bytes in memory (GrandTour's hdr_front.tar is ~1 GB of jpegs).
    """

    def __init__(self, src: Path) -> None:
        self.src = src
        self._zip: zipfile.ZipFile | None = None
        self._tar: tarfile.TarFile | None = None
        self._members: dict[str, tarfile.TarInfo] = {}

    def __enter__(self) -> "_Source":
        if self.src.is_dir():
            return self
        if zipfile.is_zipfile(self.src):
            self._zip = zipfile.ZipFile(self.src)
        elif tarfile.is_tarfile(self.src):
            self._tar = tarfile.open(self.src)
            self._members = {
                m.name: m
                for m in self._tar.getmembers()
                if m.isfile() and Path(m.name).suffix.lower() in IMAGE_SUFFIXES
            }
        else:
            raise SystemExit(f"[error] {self.src} 既不是目录，也不是 zip/tar 压缩包")
        return self

    def __exit__(self, *exc: object) -> None:
        if self._zip is not None:
            self._zip.close()
        if self._tar is not None:
            self._tar.close()

    def names(self) -> List[str]:
        if self.src.is_dir():
            files = sorted(
                (p for p in self.src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                key=str,
            )
            return [str(p) for p in files]
        if self._zip is not None:
            return sorted(n for n in self._zip.namelist() if Path(n).suffix.lower() in IMAGE_SUFFIXES)
        return sorted(self._members)

    def read(self, name: str) -> bytes:
        if self.src.is_dir():
            return Path(name).read_bytes()
        if self._zip is not None:
            return self._zip.read(name)
        assert self._tar is not None
        handle = self._tar.extractfile(self._members[name])
        return handle.read() if handle is not None else b""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract a sorted, renumbered, optionally subsampled frame folder from a raw dataset archive."
    )
    parser.add_argument("--dataset", choices=["tartanground", "grandtour"], required=True)
    parser.add_argument("--src", type=Path, required=True, help="image zip / tar / directory")
    parser.add_argument("--seq", required=True, help="输出序列名（data/frames/<seq>/）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FRAMES_DIR, help="帧根目录（默认 data/frames）")
    parser.add_argument("--stride", type=int, default=1, help="每 N 帧取 1 帧（默认 1 = 全取）")
    parser.add_argument("--max-frames", type=int, default=0, help="最多取多少帧（0 = 不限制）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的帧目录")
    parser.add_argument("--list", action="store_true", help="只打印将提取的文件，不写盘")
    args = parser.parse_args()

    if args.stride < 1:
        raise SystemExit("--stride 必须 >= 1")
    if not args.src.exists():
        raise SystemExit(f"[error] 找不到 {args.src}")

    with _Source(args.src) as source:
        names = source.names()
        if not names:
            raise SystemExit(f"[error] {args.src} 里没有 png/jpg 图片")

        picked = names[:: args.stride]
        if args.max_frames and len(picked) > args.max_frames:
            picked = picked[: args.max_frames]

        out_dir = args.out_dir / args.seq
        print(f"[src ] {args.src}")
        print(f"[info] 共 {len(names)} 张，stride={args.stride} -> 选中 {len(picked)} 张")
        print(f"[out ] {out_dir}")

        if args.list:
            for name in picked[:10]:
                print(f"    {name}")
            if len(picked) > 10:
                print(f"    ... ({len(picked) - 10} more)")
            return 0

        existing = (
            sorted(p for p in out_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if out_dir.is_dir()
            else []
        )
        if existing:
            if not args.overwrite:
                raise SystemExit(
                    f"[error] {out_dir} 已有 {len(existing)} 张图片；加 --overwrite 覆盖，或换一个 --seq"
                )
            for old in existing:
                old.unlink()

        out_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(picked):
            suffix = Path(name).suffix.lower()
            if suffix == ".jpeg":
                suffix = ".jpg"
            (out_dir / f"{i:06d}{suffix}").write_bytes(source.read(name))

    written = len(list(out_dir.iterdir()))
    print(f"[done] {args.dataset}: {args.seq} -> {written} frames")
    print(f"       下一步: python scripts/dataset/teacher/run_teacher.py --seq {args.seq} --conda-env lingbot-map2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
