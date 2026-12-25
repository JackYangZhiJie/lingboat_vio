#!/usr/bin/env python3
"""Stage datasets/download -> datasets/train (extracted, training-ready).

Why this exists
---------------
The download zone keeps the **originals** exactly as downloaded (zip/tar).
Training and plotting want **extracted folders**. This script performs that
one-way staging step with three rules:

1. archives are never moved or deleted from ``datasets/download``;
2. extraction is idempotent (skip an archive whose own top-level output
   already exists unless ``--overwrite``);
3. every member path is validated (no absolute paths, no ``..`` traversal).

TartanGround
    ``<download>/tartanground/<Scene>/<Data_*>/<P####>/*.zip``
    -> ``<train>/tartanground/<Scene>/<Data_*>/<P####>/image_<cam>/``
    The small ``metadata.zip`` is copied unchanged because
    ``convert_tartan_gt.py`` / ``export_gt_trajectory.py`` read poses directly
    from it (zero extra disk).

GrandTour
    ``<download>/grandtour/<mission>/images/hdr_front.tar``
    -> ``<train>/grandtour/<mission>/images/hdr_front/``
    ``metadata/`` and ``data/cpt7_ie_tc_*`` are copied (not extracted):
    the GT export reads the zarr tar in place. Use ``--skip-images`` for
    plots-only staging.

TUM RGB-D
    ``<download>/tum_rgbd/<rgbd_dataset_*>.tgz``
    -> ``<train>/tum_rgbd/<rgbd_dataset_*>/``
    ``download.py`` already unpacked the tgz in place; those folders are copied
    instead of re-extracted so the staging stays idempotent.

Auto test sources
-----------------
Every selected sequence also gets a ``datasets/test/<name>/`` data card
(unless ``--no-test-sources``). Existing cards with the same ``raw_dir`` are
left untouched (legacy auto-generated TartanGround cards are renamed once to the
descriptive scheme).

Naming (TartanGround): ``<Scene>/<Data_route>/<P####>`` ->
``tg_<scene>_<route>_<seq>`` with the ``Data_`` prefix dropped, e.g.
``AbandonedSchool/Data_omni/P0002`` -> ``tg_abandonedschool_omni_p0002``.
GrandTour stays ``grandtour_<mission>`` and TUM stays ``tum_<seq>``.

Examples
--------
    python datasets/train/stage.py --dataset tartanground
    python datasets/train/stage.py --dataset grandtour --only 2024-10-01-11-29-55
    python datasets/train/stage.py --dataset tum_rgbd
    python datasets/train/stage.py --dataset all --list-unextracted
    python datasets/train/stage.py --dataset all --select
    python datasets/train/stage.py --dataset all --all-unextracted
    python datasets/train/stage.py --dataset all --from data/raw --dry-run
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tarfile
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_ROOT = Path(__file__).resolve().parent
DOWNLOAD_ROOT = REPO_ROOT.parent / "datasets"
LEGACY_DOWNLOAD_ROOT = REPO_ROOT / "datasets" / "download"
TEST_ROOT = REPO_ROOT / "datasets" / "test"
TEST_TEMPLATE = TEST_ROOT / "_template"


# --------------------------------------------------------------------- helpers
def _unsafe_member(name: str) -> bool:
    cleaned = name.replace("\\", "/")
    parts = Path(cleaned).parts
    return Path(cleaned).is_absolute() or any(part == ".." for part in parts)


def _common_top(names: Iterable[str]) -> str | None:
    tops = {Path(name.replace("\\", "/")).parts[0] for name in names if Path(name).parts}
    return tops.pop() if len(tops) == 1 else None


def extract_zip(archive: Path, target: Path, overwrite: bool = False) -> bool:
    """Extract ``archive`` into ``target``; return True when files were written.

    Idempotency is checked on the archive's own top-level folder (or the
    archive-stem folder when the zip has no common top level), so several zips
    can be staged into the same sequence folder.
    """
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        safe = [m for m in members if not _unsafe_member(m.filename)]
        if len(safe) != len(members):
            print(f"  [warn] {archive.name}: 跳过 {len(members) - len(safe)} 个不安全成员")
        top = _common_top(m.filename for m in safe)
        dest = target if top else target / archive.stem
        marker = (target / top) if top else dest
        already = marker.is_file() or (marker.is_dir() and any(marker.iterdir()))
        if already and not overwrite:
            print(f"  [skip] {marker} 已存在（--overwrite 可重解）")
            return False
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(path=dest, members=safe)
    print(f"  [unzip] {archive.name} -> {target}")
    return True


def extract_tar(archive: Path, target: Path, overwrite: bool = False) -> bool:
    """Extract ``archive`` into ``target`` with path-traversal protection."""
    with tarfile.open(archive) as tf:
        members = [m for m in tf.getmembers() if not _unsafe_member(m.name)]
        skipped = len(tf.getmembers()) - len(members)
        if skipped:
            print(f"  [warn] {archive.name}: 跳过 {skipped} 个不安全成员")
        top = _common_top(m.name for m in members if m.isfile())
        dest = target if top else target / archive.stem
        marker = (target / top) if top else dest
        already = marker.is_file() or (marker.is_dir() and any(marker.iterdir()))
        if already and not overwrite:
            print(f"  [skip] {marker} 已存在（--overwrite 可重解）")
            return False
        dest.mkdir(parents=True, exist_ok=True)
        try:
            tf.extractall(path=dest, members=members, filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(path=dest, members=members)
    print(f"  [untar] {archive.name} -> {target}")
    return True


def _copy_small(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == source.stat().st_size:
        print(f"  [skip] {target.name} 已存在")
        return
    shutil.copy2(source, target)
    print(f"  [copy] {source.name} -> {target}")


def _copy_tree(source: Path, target: Path) -> bool:
    """Copy an already-extracted zarr/tree (e.g. download --extract)."""
    if target.exists() and any(target.iterdir()):
        print(f"  [skip] {target} 已存在")
        return False
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, dirs_exist_ok=True)
    print(f"  [copy] {source.name}/ -> {target}")
    return True


# ---------------------------------------------------------- test-source helpers
class StageItem:
    __slots__ = ("dataset", "key", "source", "target", "extracted")

    def __init__(self, dataset: str, key: str, source: Path, target: Path, extracted: bool):
        self.dataset = dataset
        self.key = key
        self.source = source
        self.target = target
        self.extracted = extracted


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _tartanground_parts(key: str) -> tuple[str, str, str] | None:
    """Split a TartanGround stage key ``Scene/Data_route/P####``."""
    parts = [part for part in key.replace("\\", "/").split("/") if part]
    if len(parts) < 3:
        return None
    return parts[0], parts[1], parts[-1]


def _display_path(path: Path) -> str:
    """Repo-relative when possible, absolute otherwise (temp test roots)."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _has_files(folder: Path) -> bool:
    return folder.is_dir() and any(p.is_file() for p in folder.iterdir())


def _first_file(paths: Sequence[Path]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def _tg_extracted(target: Path) -> bool:
    return any(
        p.is_dir() and p.name.startswith(("image_", "depth_")) and _has_files(p)
        for p in target.iterdir()
    ) if target.is_dir() else False


def _test_sources_by_raw(test_root: Path) -> dict[Path, str]:
    """Map resolved raw_dir -> existing test-source directory name."""
    found: dict[Path, str] = {}
    if not test_root.is_dir():
        return found
    for cfg_path in test_root.glob("*/dataset.yaml"):
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(cfg, dict):
            continue
        data = cfg.get("data") or {}
        raw = data.get("raw_dir") if isinstance(data, dict) else None
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        for value in values:
            if not value:
                continue
            path = Path(str(value))
            path = path if path.is_absolute() else REPO_ROOT / path
            found[path.resolve()] = cfg_path.parent.name
    return found


def _test_base_name(item: StageItem) -> str:
    """Dataset-qualified default test-source name.

    TartanGround keys carry the full ``Scene/Data_route/P####`` path, so encode
    all three components (dropping the ``Data_`` prefix):
    ``AbandonedSchool/Data_omni/P0002`` -> ``tg_abandonedschool_omni_p0002``.
    """
    if item.dataset == "tartanground":
        parts = _tartanground_parts(item.key)
        if parts is not None:
            scene, route, seq = parts
            route_slug = _slug(route).removeprefix("data_")
            tokens = ["tg", _slug(scene)]
            if route_slug:
                tokens.append(route_slug)
            tokens.append(_slug(seq))
            return "_".join(token for token in tokens if token)
        return f"tg_{_slug(item.target.name)}"
    if item.dataset == "grandtour":
        return f"grandtour_{_slug(item.target.name)}"
    return f"tum_{_slug(item.target.name)}"


def _unique_test_source_name(base: str, test_root: Path, existing: dict[Path, str]) -> str:
    name = base
    index = 2
    while (test_root / name).exists() or name in existing.values():
        name = f"{base}_{index}"
        index += 1
    return name


def _test_name(item: StageItem, existing: dict[Path, str], test_root: Path) -> str | None:
    """Return existing/derived test-source name; None means already present."""
    if item.target.resolve() in existing:
        return existing[item.target.resolve()]
    return _unique_test_source_name(_test_base_name(item), test_root, existing)


def _legacy_tartanground_name(item: StageItem, old_name: str) -> bool:
    """True for old auto-generated names like ``tartanground_p0002[_2]``."""
    if item.dataset != "tartanground":
        return False
    seq = _slug(item.target.name)
    return re.fullmatch(rf"tartanground_{re.escape(seq)}(?:_\d+)?", old_name) is not None


def _migrate_legacy_test_source(
    item: StageItem,
    old_name: str,
    test_root: Path,
    existing: dict[Path, str],
    dry_run: bool = False,
) -> bool:
    """Rename an old auto-generated TG card to the descriptive scene/route/seq name.

    Only cards without a ``README.md`` are migrated: auto-created cards never got
    one, while hand-curated cards (e.g. ``tartanground_p1000``) keep their name.
    Returns True when the card is renamed (or would be in ``dry_run``).
    """
    if not _legacy_tartanground_name(item, old_name):
        return False
    old_dir = test_root / old_name
    if not old_dir.is_dir() or (old_dir / "README.md").is_file():
        return False
    base = _test_base_name(item)
    new_name = base
    index = 2
    while (test_root / new_name).exists() or (
        new_name in existing.values() and new_name != old_name
    ):
        new_name = f"{base}_{index}"
        index += 1
    if new_name == old_name:
        return False
    print(f"[test] {'would rename' if dry_run else 'rename'} {old_name} -> {new_name}")
    if dry_run:
        return True

    new_dir = test_root / new_name
    old_dir.rename(new_dir)
    yaml_path = new_dir / "dataset.yaml"
    if yaml_path.is_file():
        try:
            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            cfg = {}
        if isinstance(cfg, dict):
            cfg["name"] = new_name
            gt = cfg.get("gt") if isinstance(cfg.get("gt"), dict) else {}
            gt["out_dir"] = _display_path(new_dir / "gt")
            cfg["gt"] = gt
            plots = cfg.get("plots") if isinstance(cfg.get("plots"), dict) else {}
            old_plots_value = str(plots.get("dir") or "")
            if old_plots_value:
                old_plots = Path(old_plots_value)
                old_plots = old_plots if old_plots.is_absolute() else REPO_ROOT / old_plots
                if old_plots.is_dir() and old_plots.name == old_name:
                    new_plots = old_plots.with_name(new_name)
                    if not new_plots.exists():
                        old_plots.rename(new_plots)
                    plots["dir"] = _display_path(new_plots)
                else:
                    plots["dir"] = f"datasets/plots/test/{new_name}"
            cfg["plots"] = plots
            teacher = cfg.get("teacher")
            if isinstance(teacher, dict):
                trajectory = teacher.get("trajectory")
                if isinstance(trajectory, str) and old_name in trajectory:
                    teacher["trajectory"] = trajectory.replace(old_name, new_name)
            yaml_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
    existing[item.target.resolve()] = new_name
    return True


def _test_config(item: StageItem, name: str, test_root: Path) -> dict:
    """Build a dataset.yaml for one automatically generated test source."""
    raw_dir = _display_path(item.target)
    data: dict[str, object] = {
        "raw_dir": raw_dir,
        "shard": "",
        "images": "",
        "images_archive": "",
        "images_archive_kind": "",
        "calib": "configs/camera_calib.yaml",
    }
    if item.dataset == "tartanground":
        rel = item.key.replace("\\", "/")
        parts = rel.split("/")
        image_dir = item.target / "image_lcam_front"
        archive = item.source / "image_lcam_front.zip"
        shard = _first_file([
            REPO_ROOT / "data" / "processed" / f"{name}.npz",
            REPO_ROOT / "data" / "processed" / f"tg_{_slug(rel)}.npz",
            REPO_ROOT / "data" / "processed" / f"tg_{_slug(parts[0])}_{_slug(parts[2])}.npz",
        ])
        data.update(
            shard=_display_path(shard) if shard is not None else "",
            images=_display_path(image_dir) if _has_files(image_dir) else "",
            images_archive=_display_path(archive) if archive.is_file() else "",
            images_archive_kind="tartanground",
        )
        gt = {
            "kind": "tartanground",
            "camera": "lcam_front",
            "fps": 0,
            "stride": 1,
            "out_dir": _display_path(test_root / name / "gt"),
        }
        model_out = f"outputs/odom/tg_{_slug(parts[0])}_{_slug(parts[2])}"
        title = f"TartanGround · {rel}"
        origin = {"scene": parts[0], "route": parts[1], "sequence": parts[2]}
        dataset_name = "tartanground"
    elif item.dataset == "grandtour":
        mission = item.target.name
        compact = mission.replace("-", "")
        image_dir = item.target / "images" / "hdr_front"
        archive = item.source / "images" / "hdr_front.tar"
        shard = _first_file([
            REPO_ROOT / "data" / "processed" / f"gt_{compact}_p1.npz",
            REPO_ROOT / "data" / "processed" / f"gt_{compact}.npz",
        ])
        data.update(
            shard=_display_path(shard) if shard is not None else "",
            images=_display_path(image_dir) if _has_files(image_dir) else "",
            images_archive=_display_path(archive) if archive.is_file() else "",
            images_archive_kind="grandtour",
        )
        gt = {
            "kind": "grandtour",
            "stream": "cpt7_ie_tc_odometry",
            "stride": 10,
            "quat_order": "xyzw",
            "orien": "b2w",
            "out_dir": _display_path(test_root / name / "gt"),
        }
        model_out = f"outputs/odom/{_slug(name)}"
        title = f"GrandTour · {mission}"
        origin = {"mission": mission}
        dataset_name = "grandtour"
    else:
        seq = item.target.name
        seq_slug = _slug(seq)
        short = seq_slug.removeprefix("rgbd_dataset_").removeprefix("freiburg2_")
        image_dir = item.target / "rgb"
        shard = _first_file([
            REPO_ROOT / "data" / "processed" / f"{name}.npz",
            REPO_ROOT / "data" / "processed" / f"tum_{seq_slug}.npz",
            REPO_ROOT / "data" / "processed" / f"tum_{short}.npz",
        ])
        data.update(
            shard=_display_path(shard) if shard is not None else "",
            images=_display_path(image_dir) if _has_files(image_dir) else "",
        )
        gt = {
            "kind": "tum",
            "stride": 1,
            "out_dir": _display_path(test_root / name / "gt"),
        }
        model_out = f"outputs/odom/{_slug(name)}"
        title = f"TUM RGB-D · {seq}"
        origin = {"sequence": seq}
        dataset_name = "tum"

    teacher = REPO_ROOT / "data" / "processed" / f"{name}_teacher.npz"
    return {
        "name": name,
        "title": title,
        "dataset": dataset_name,
        "origin": origin,
        "data": data,
        "gt": gt,
        "model": {
            "out_dir": model_out,
            "ckpt": "",
            "mode": "incremental",
            "window": 32,
        },
        "teacher": {"trajectory": _display_path(teacher) if teacher.is_file() else ""},
        "plots": {"dir": f"datasets/plots/test/{name}"},
    }


def create_test_sources(
    items: Sequence[StageItem],
    test_root: Path = TEST_ROOT,
    template: Path = TEST_TEMPLATE,
    dry_run: bool = False,
) -> list[str]:
    """Create/refresh one test source per staged sequence; skip existing raw dirs."""
    if not template.is_dir():
        print(f"[test] 模板不存在，跳过: {template}")
        return []
    test_root = test_root.resolve()
    existing = _test_sources_by_raw(test_root)
    created: list[str] = []
    for item in items:
        if not item.target.is_dir() and not dry_run:
            print(f"[test] skip {item.key}: 目标不存在 {item.target}")
            continue
        if item.target.resolve() in existing:
            old_name = existing[item.target.resolve()]
            if _migrate_legacy_test_source(
                item, old_name, test_root, existing, dry_run=dry_run
            ):
                continue
            print(f"[test] exists {old_name}: {item.target}")
            continue
        name = _test_name(item, existing, test_root)
        if name is None:
            continue
        dest = test_root / name
        if dry_run:
            print(f"[test] would create {dest}")
            created.append(name)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for script in ("plot_gt_odometry.py", "plot_model_odometry.py"):
            shutil.copy2(template / script, dest / script)
        (dest / "dataset.yaml").write_text(
            yaml.safe_dump(_test_config(item, name, test_root), sort_keys=False,
                           allow_unicode=True),
            encoding="utf-8",
        )
        existing[item.target.resolve()] = name
        created.append(name)
        print(f"[test] created {dest}")
    return created


# ------------------------------------------------------------ candidate finding
def _matches(key: str, only: Sequence[str] | None) -> bool:
    return not only or any(token.lower() in key.lower() for token in only)


def discover_stage_items(
    dataset: str,
    source: Path,
    target: Path,
    only: Sequence[str] | None = None,
) -> list[StageItem]:
    """List archive-backed sequences and whether their extracted target exists."""
    items: list[StageItem] = []
    root = source / dataset
    if not root.is_dir():
        return items

    if dataset == "tartanground":
        for seq in sorted(root.glob("*/*/*")):
            if not seq.is_dir() or not any(seq.glob("*.zip")):
                continue
            key = seq.relative_to(root).as_posix()
            if not _matches(key, only):
                continue
            dst = target / "tartanground" / key
            items.append(StageItem("tartanground", key, seq, dst, _tg_extracted(dst)))
    elif dataset == "grandtour":
        for mission in sorted(p for p in root.iterdir() if p.is_dir()):
            # ETH-2-style incomplete missions (no hdr_front.tar) are not selectable.
            if not (mission / "images" / "hdr_front.tar").is_file():
                continue
            key = mission.name
            if not _matches(key, only):
                continue
            dst = target / "grandtour" / key
            extracted = (dst / "images" / "hdr_front").is_dir()
            items.append(StageItem("grandtour", key, mission, dst, extracted))
    else:
        for entry in sorted(root.iterdir()):
            if entry.is_file() and entry.name.endswith((".tgz", ".tar.gz", ".tar")):
                name = entry.name
                for suffix in (".tar.gz", ".tgz", ".tar"):
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                        break
                key = entry.name
                dst = target / "tum_rgbd" / name
            elif entry.is_dir() and (entry / "groundtruth.txt").is_file():
                key = entry.name
                dst = target / "tum_rgbd" / key
            else:
                continue
            if not _matches(key, only):
                continue
            extracted = (dst / "groundtruth.txt").is_file()
            items.append(StageItem("tum_rgbd", key, entry, dst, extracted))
    return items


def select_items(items: Sequence[StageItem], answer: str) -> list[StageItem]:
    """Parse ``1,3`` / ``all`` / empty (= all) into selected items."""
    text = answer.strip().lower()
    if text in {"", "all", "*"}:
        return list(items)
    chosen: list[StageItem] = []
    for token in text.replace("，", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit() or not (1 <= int(token) <= len(items)):
            raise ValueError(f"无效序号: {token}")
        chosen.append(items[int(token) - 1])
    return chosen


# ---------------------------------------------------------------- tartanground
def stage_tartanground(source: Path, target: Path, only: Sequence[str] | None, overwrite: bool) -> int:
    root = source / "tartanground"
    if not root.is_dir():
        print(f"[error] {root} 不存在；先运行 datasets/download/download.py")
        return 2
    sequences: list[Path] = []
    for seq in sorted(root.glob("*/*/*")):
        if not seq.is_dir():
            continue
        if any(seq.glob("*.zip")):
            sequences.append(seq)
    if only:
        sequences = [s for s in sequences if any(token.lower() in s.as_posix().lower() for token in only)]
    if not sequences:
        extracted = [
            s for s in sorted(root.glob("*/*/*"))
            if s.is_dir() and any(
                p.is_dir() and p.name.startswith(("image_", "depth_")) for p in s.iterdir()
            )
        ]
        if extracted:
            print(
                f"[info] {len(extracted)} 段序列已是解压状态（{root}）；\n"
                "       无需 stage，绘图/转换脚本直接读该目录即可。"
            )
    print(f"[tartanground] {len(sequences)} sequence(s) from {root}")

    written = 0
    for seq in sequences:
        rel = seq.relative_to(root)
        dst_seq = target / "tartanground" / rel
        dst_seq.mkdir(parents=True, exist_ok=True)
        for archive in sorted(seq.glob("*.zip")):
            if archive.name == "metadata.zip":
                _copy_small(archive, dst_seq / archive.name)
                continue
            if extract_zip(archive, dst_seq, overwrite=overwrite):
                written += 1
        for extra in sorted(seq.glob("*.json")):
            _copy_small(extra, dst_seq / extra.name)
        for extra in sorted(seq.glob("*.yaml")):
            _copy_small(extra, dst_seq / extra.name)
    print(f"[done] {written} archive(s) extracted into {target / 'tartanground'}")
    return 0


# ------------------------------------------------------------------- grandtour
def stage_grandtour(
    source: Path,
    target: Path,
    only: Sequence[str] | None,
    overwrite: bool,
    skip_images: bool,
) -> int:
    root = source / "grandtour"
    if not root.is_dir():
        print(f"[error] {root} 不存在；先运行 datasets/download/download.py")
        return 2
    missions = sorted(m for m in root.iterdir() if m.is_dir())
    if only:
        missions = [m for m in missions if any(token.lower() in m.name.lower() for token in only)]
    print(f"[grandtour] {len(missions)} mission(s) from {root}")

    extracted = 0
    for mission in missions:
        dst = target / "grandtour" / mission.name
        dst.mkdir(parents=True, exist_ok=True)

        image_tar = mission / "images" / "hdr_front.tar"
        if not skip_images and not image_tar.is_file():
            print(f"  [warn] {mission.name}: 缺少 images/hdr_front.tar（不可用于训练/推理）")
        if not skip_images and image_tar.is_file():
            if extract_tar(image_tar, dst / "images", overwrite=overwrite):
                extracted += 1

        metadata = mission / "metadata"
        if metadata.is_dir():
            for yaml_file in sorted(metadata.glob("*.yaml")):
                _copy_small(yaml_file, dst / "metadata" / yaml_file.name)

        data_dir = mission / "data"
        if data_dir.is_dir():
            for item in sorted(data_dir.iterdir()):
                if item.is_file() and item.suffix == ".tar":
                    _copy_small(item, dst / "data" / item.name)
                elif item.is_dir():
                    _copy_tree(item, dst / "data" / item.name)

        readme = mission / "README.md"
        if readme.is_file():
            _copy_small(readme, dst / "README.md")

    print(f"[done] {extracted} image tar(s) extracted into {target / 'grandtour'}")
    return 0


# --------------------------------------------------------------------- tum_rgbd
def stage_tum(source: Path, target: Path, only: Sequence[str] | None, overwrite: bool) -> int:
    """Stage TUM RGB-D (``tum_rgbd/*.tgz`` or extracted folders) into the train zone."""
    root = source / "tum_rgbd"
    if not root.is_dir():
        print(f"[error] {root} 不存在；先运行 datasets/download/download.py --dataset tum_rgbd")
        return 2

    def _keep(name: str) -> bool:
        return not only or any(token.lower() in name.lower() for token in only)

    archives = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.name.endswith((".tgz", ".tar.gz", ".tar")) and _keep(p.name)
    )
    folders = sorted(
        p for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "groundtruth.txt").is_file() and _keep(p.name)
    )
    print(f"[tum_rgbd] {len(archives)} archive(s) + {len(folders)} extracted folder(s) from {root}")

    staged = 0
    for archive in archives:
        if extract_tar(archive, target / "tum_rgbd", overwrite=overwrite):
            staged += 1
    for folder in folders:
        if _copy_tree(folder, target / "tum_rgbd" / folder.name):
            staged += 1
    print(f"[done] {staged} TUM item(s) staged into {target / 'tum_rgbd'}")
    return 0


# ------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage raw dataset archives (datasets/download) into extracted folders (datasets/train)."
    )
    parser.add_argument("--dataset", choices=["tartanground", "grandtour", "tum_rgbd", "all"], default="all")
    parser.add_argument("--from", dest="source", type=Path, default=None,
                        help="Raw root containing tartanground/, grandtour/ or tum_rgbd/. "
                             "Default: datasets/download, auto-falls back to data/raw when empty.")
    parser.add_argument("--to", dest="target", type=Path, default=TRAIN_ROOT,
                        help="Extracted root (default: datasets/train).")
    parser.add_argument("--only", nargs="*", default=None, help="Substring filter for scene/mission names.")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract non-empty targets.")
    parser.add_argument("--skip-images", action="store_true", help="GrandTour: copy GT/metadata only.")
    parser.add_argument("--dry-run", action="store_true", help="List what would be staged.")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--select", action="store_true",
                        help="Interactively choose from not-yet-extracted sequences.")
    select.add_argument("--all-unextracted", action="store_true",
                        help="Stage every not-yet-extracted sequence.")
    parser.add_argument("--list-unextracted", action="store_true",
                        help="Only list sequences that are not extracted yet.")
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT,
                        help="Where auto-created test sources go (default: datasets/test).")
    parser.add_argument("--no-test-sources", action="store_true",
                        help="Do not auto-create datasets/test/<source> data cards.")
    return parser


def _looks_populated(root: Path, datasets: Sequence[str]) -> bool:
    """True when ``root`` contains at least one stage-able dataset item."""
    for name in datasets:
        base = root / name
        if not base.is_dir():
            continue
        if name == "tartanground" and any(base.glob("*/*/*/*.zip")):
            return True
        if name == "grandtour" and any(base.glob("*/images/*.tar")):
            return True
        if name == "grandtour" and any(base.glob("*/data/*")):
            return True
        if name == "tum_rgbd" and (any(base.glob("*.tgz")) or any(base.glob("*/groundtruth.txt"))):
            return True
    return False


def _resolve_source(explicit: Path | None, datasets: Sequence[str]) -> tuple[Path, str | None]:
    """Explicit ``--from`` wins; otherwise prefer ../datasets, then legacy dirs."""
    if explicit is not None:
        return explicit, None
    legacy_raw = REPO_ROOT / "data" / "raw"
    if _looks_populated(DOWNLOAD_ROOT, datasets):
        return DOWNLOAD_ROOT, None
    if _looks_populated(LEGACY_DOWNLOAD_ROOT, datasets):
        return LEGACY_DOWNLOAD_ROOT, f"[info] {DOWNLOAD_ROOT} 为空，自动使用旧下载区: {LEGACY_DOWNLOAD_ROOT}"
    if _looks_populated(legacy_raw, datasets):
        return legacy_raw, f"[info] {DOWNLOAD_ROOT} 为空，自动使用旧数据位置: {legacy_raw}"
    return DOWNLOAD_ROOT, None


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = ["tartanground", "grandtour", "tum_rgbd"] if args.dataset == "all" else [args.dataset]

    all_items: list[StageItem] = []
    for name in datasets:
        source, note = _resolve_source(args.source, [name])
        if note:
            print(note)
        all_items.extend(discover_stage_items(name, source, args.target, args.only))
    pending = [item for item in all_items if not item.extracted]

    if args.list_unextracted:
        if not pending:
            print("[select] 所有序列都已解压")
        for index, item in enumerate(pending, 1):
            print(f"  {index:3d}. {item.dataset:12s} {item.key}  ->  {item.target}")
        return 0

    selected: list[StageItem] | None = None
    if args.select:
        if not pending:
            print("[select] 所有序列都已解压，没有可选项")
            return 0
        for index, item in enumerate(pending, 1):
            print(f"  {index:3d}. {item.dataset:12s} {item.key}")
        if args.dry_run:
            print("[dry] 选择 `python datasets/train/stage.py ... --select` 时不进入交互")
            return 0
        try:
            selected = select_items(pending, input("选择序号（逗号分隔，all=全部，回车=全部）: "))
        except ValueError as exc:
            print(f"[error] {exc}")
            return 2
        args.only = [item.key for item in selected]
    elif args.all_unextracted:
        selected = pending
        if not selected:
            print("[select] 所有序列都已解压")
            return 0
        args.only = [item.key for item in selected]

    if args.dry_run:
        for item in (selected if selected is not None else all_items):
            print(f"[dry] {item.dataset}: {item.key} -> {item.target}")
        if not args.no_test_sources:
            create_test_sources(selected if selected is not None else pending,
                                test_root=args.test_root, dry_run=True)
        return 0

    rc = 0
    for name in datasets:
        # Resolve per dataset: TG may live in datasets/download while GrandTour
        # is still in data/raw (or vice versa) on a migrated server.
        source, note = _resolve_source(args.source, [name])
        if note:
            print(note)
        if name == "tartanground":
            rc = max(rc, stage_tartanground(source, args.target, args.only, args.overwrite))
        elif name == "tum_rgbd":
            rc = max(rc, stage_tum(source, args.target, args.only, args.overwrite))
        else:
            rc = max(
                rc,
                stage_grandtour(source, args.target, args.only, args.overwrite, args.skip_images),
            )

    if not args.no_test_sources:
        if (args.target.resolve() != TRAIN_ROOT.resolve()
                and args.test_root.resolve() == TEST_ROOT.resolve()):
            print("[test] --to 不是默认 datasets/train，跳过自动测试源；可加 --test-root 指定位置")
        else:
            if selected is not None or args.only:
                test_items = selected if selected is not None else all_items
            else:
                test_items = [item for item in all_items if not item.extracted]
            create_test_sources(test_items, test_root=args.test_root)
    return rc


if __name__ == "__main__":
    sys.exit(main())
