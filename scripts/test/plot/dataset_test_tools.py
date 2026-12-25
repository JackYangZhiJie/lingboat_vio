#!/usr/bin/env python3
"""Shared implementation for the ``datasets/test/<source>/`` wrapper scripts.

Each test source is a folder with:

* ``README.md``      — where the data comes from (dataset, license, citation)
* ``dataset.yaml``   — machine-readable data card (paths + GT kind + model defaults)
* ``plot_gt_odometry.py``    — dataset-native GT -> PNG
* ``plot_model_odometry.py`` — model inference -> PNG
* ``gt/`` / ``model/``       — generated artifacts (gitignored)

Everything lives here so the per-source scripts stay 5-line thin wrappers and a
new test source only needs a copied ``_template`` folder + edited YAML.

Entry points
------------
``plot_gt_main(dataset_dir)``
    Export the dataset's own GT odometry (TartanGround pose file, TUM mocap,
    GrandTour zarr, or a shard) to ``<dataset_dir>/gt/trajectory.*`` and draw it.

``plot_model_main(dataset_dir)``
    Reuse ``<model.out_dir>/trajectory.npz`` if present, otherwise run
    ``scripts/test/odometry/run_odometry.py`` (shard first, image folder second, image archive
    auto-extracted last) and draw the model trajectory.

``route_map_main(test_root)``
    Combined route map per test source: dataset GT + teacher pseudo-GT +
    model inference, plus a strict SE(3) metrics JSON. When the source has a
    teacher it also writes ``teacher_odometry.png`` (``--no-teacher-plot``
    disables it). Accepts ``--all``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
CONVERT_SCRIPTS = ROOT / "scripts" / "dataset" / "convert"
FRAMES_SCRIPTS = ROOT / "scripts" / "dataset" / "frames"
ODOM_SCRIPTS = ROOT / "scripts" / "test" / "odometry"
for _p in (SCRIPTS, CONVERT_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import export_gt_trajectory as egt
import plot_route_map as prm
import plot_trajectory as pt

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
GT_KINDS = {"tartanground", "tum", "grandtour", "shard", "precomputed"}


# --------------------------------------------------------------------- helpers
def resolve_repo_path(value: object) -> Path | None:
    """Turn a YAML path into an absolute path (relative values are repo-relative)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    path = Path(str(value))
    return path if path.is_absolute() else (ROOT / path)


def resolve_existing(value: object) -> Path | None:
    """Like ``resolve_repo_path`` but accepts a list and returns the first existing path.

    This lets a data card list the canonical location first and a legacy copy
    second (``datasets/train/...`` -> ``data/raw/...``), so the same YAML works
    before and after ``stage.py`` has run.
    """
    if isinstance(value, (list, tuple)):
        for item in value:
            candidate = resolve_existing(item)
            if candidate is not None:
                return candidate
        return None
    path = resolve_repo_path(value)
    return path if path is not None and path.exists() else None


def _candidates_text(value: object) -> str:
    if isinstance(value, (list, tuple)):
        return " 或 ".join(str(item) for item in value)
    return str(value)


def load_dataset_config(dataset_dir: Path) -> dict[str, object]:
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / "dataset.yaml"
    if not path.is_file():
        raise SystemExit(
            f"[error] {dataset_dir} 下没有 dataset.yaml。\n"
            f"        新建测试源：复制 datasets/test/_template/ 并修改 dataset.yaml"
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"[error] {path} 顶层必须是键值映射")
    data.setdefault("name", dataset_dir.name)
    return data


def _section(cfg: dict[str, object], key: str) -> dict[str, object]:
    value = cfg.get(key) or {}
    if not isinstance(value, dict):
        raise SystemExit(f"[error] dataset.yaml: {key} 必须是键值映射")
    return value


def plots_dir(cfg: dict[str, object], dataset_dir: Path) -> Path:
    configured = resolve_repo_path(_section(cfg, "plots").get("dir"))
    return configured or (ROOT / "datasets" / "plots" / "test" / str(cfg.get("name") or dataset_dir.name))


def _image_folder_ready(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in path.iterdir())


# ---------------------------------------------------------------- GT exporting
def export_dataset_gt(
    dataset_dir: Path,
    cfg: dict[str, object] | None = None,
    force: bool = False,
    stride: int | None = None,
    max_frames: int | None = None,
) -> Path:
    """Ensure ``<dataset_dir>/gt/trajectory.npz`` exists; return its path."""
    dataset_dir = Path(dataset_dir)
    cfg = cfg or load_dataset_config(dataset_dir)
    gt = _section(cfg, "gt")
    data = _section(cfg, "data")

    out_dir = resolve_repo_path(gt.get("out_dir")) or (dataset_dir / "gt")
    npz_path = out_dir / "trajectory.npz"
    if npz_path.is_file() and not force:
        print(f"[gt] reuse {npz_path}")
        return npz_path

    kind = str(gt.get("kind") or "").strip()
    if kind not in GT_KINDS:
        raise SystemExit(f"[error] dataset.yaml: gt.kind={kind!r} 不在 {sorted(GT_KINDS)}")
    effective_stride = int(stride if stride is not None else gt.get("stride", 1) or 1)
    effective_max = int(max_frames if max_frames is not None else gt.get("max_frames", 0) or 0)

    if kind == "precomputed":
        source = resolve_existing(gt.get("trajectory"))
        if source is None or not source.is_file():
            raise SystemExit(
                f"[error] gt.kind=precomputed 但 gt.trajectory 不存在: "
                f"{_candidates_text(gt.get('trajectory'))}"
            )
        poses, times = pt.load_trajectory(source)
        print(f"[gt] precomputed {source}: {len(poses)} frames")
        return Path(egt.export_poses(poses, times, out_dir, meta={"kind": "precomputed", "source": str(source)})["npz"])

    if kind == "shard":
        shard = resolve_existing(gt.get("shard")) or resolve_existing(data.get("shard"))
        if shard is None or not shard.is_file():
            raise SystemExit(
                f"[error] gt.kind=shard 但找不到 shard: "
                f"{_candidates_text(gt.get('shard') or data.get('shard'))}"
            )
        return Path(
            egt.export("shard", out_dir, shard=shard, stride=effective_stride, max_frames=effective_max)["npz"]
        )

    raw_value = gt.get("raw_dir") or data.get("raw_dir")
    raw_dir = resolve_existing(raw_value)
    if raw_dir is None or not raw_dir.is_dir():
        raise SystemExit(
            f"[error] 找不到测试源原始目录: {_candidates_text(raw_value)}\n"
            f"        先下载：python datasets/download/download.py --dataset {cfg.get('dataset')} --hf-mirror"
        )

    if kind == "tartanground":
        return Path(
            egt.export(
                "tartanground",
                out_dir,
                seq_dir=raw_dir,
                camera=str(gt.get("camera") or "lcam_front"),
                fps=float(gt.get("fps", 0.0) or 0.0),
                stride=effective_stride,
                max_frames=effective_max,
            )["npz"]
        )
    if kind == "tum":
        return Path(
            egt.export("tum", out_dir, seq_dir=raw_dir, stride=effective_stride, max_frames=effective_max)["npz"]
        )
    return Path(
        egt.export(
            "grandtour",
            out_dir,
            mission_dir=raw_dir,
            stream=str(gt.get("stream") or "cpt7_ie_tc_odometry"),
            quat_order=str(gt.get("quat_order") or "xyzw"),
            orien=str(gt.get("orien") or "b2w"),
            stride=effective_stride,
            max_frames=effective_max,
        )["npz"]
    )


# -------------------------------------------------------------- model running
def resolve_ckpt(cfg: dict[str, object], cli_value: str | None) -> Path:
    model = _section(cfg, "model")
    candidates = [
        Path(cli_value) if cli_value else None,
        resolve_repo_path(model.get("ckpt")),
        Path(os.environ["LINGBOT_CKPT"]) if os.environ.get("LINGBOT_CKPT") else None,
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    raise SystemExit(
        "[error] 找不到模型权重 ckpt。三选一：\n"
        "        1) --ckpt outputs/gct_small_vo_v1/stage1/best.pt\n"
        "        2) 在 dataset.yaml 的 model.ckpt 写上路径\n"
        "        3) export LINGBOT_CKPT=/path/to/best.pt\n"
        "        权重在服务器训练产出，见 datasets/train/README.md §5.3。"
    )


def prepare_image_frames(
    dataset_dir: Path,
    cfg: dict[str, object],
    max_frames: int = 0,
) -> Path | None:
    """Return a ready image folder, extracting ``data.images_archive`` if needed."""
    data = _section(cfg, "data")
    images = resolve_existing(data.get("images"))
    if _image_folder_ready(images):
        return images

    archive = resolve_existing(data.get("images_archive"))
    if archive is None or not archive.is_file():
        return None

    target = dataset_dir / "frames"
    if _image_folder_ready(target):
        return target

    kind = str(data.get("images_archive_kind") or cfg.get("dataset") or "").strip()
    if kind not in {"tartanground", "grandtour"}:
        raise SystemExit("[error] data.images_archive_kind 必须是 tartanground 或 grandtour")
    cmd = [
        sys.executable,
        str(FRAMES_SCRIPTS / "extract_dataset_frames.py"),
        "--dataset",
        kind,
        "--src",
        str(archive),
        "--seq",
        "frames",
        "--out-dir",
        str(dataset_dir),
    ]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    print("[frames] " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    if not _image_folder_ready(target):
        raise SystemExit(f"[error] 解帧失败：{target} 仍为空")
    return target


def model_out_dir(cfg: dict[str, object], dataset_dir: Path, override: Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    configured = resolve_repo_path(_section(cfg, "model").get("out_dir"))
    return configured or (dataset_dir / "model")


def ensure_model_trajectory(
    dataset_dir: Path,
    cfg: dict[str, object] | None = None,
    ckpt: str | None = None,
    rerun: bool = False,
    mode: str | None = None,
    window: int | None = None,
    max_frames: int = 0,
    out_dir: Path | None = None,
    calib: Path | None = None,
) -> Path:
    """Return ``trajectory.npz`` for the model, running inference when needed.

    ``mode`` / ``window`` default to ``dataset.yaml`` (``model.mode`` /
    ``model.window``), so the data card is the single source of truth.
    """
    dataset_dir = Path(dataset_dir)
    cfg = cfg or load_dataset_config(dataset_dir)
    data = _section(cfg, "data")
    model_cfg = _section(cfg, "model")
    mode = mode or str(model_cfg.get("mode") or "incremental")
    window = int(window if window is not None else (model_cfg.get("window", 32) or 32))
    run_dir = model_out_dir(cfg, dataset_dir, out_dir)
    trajectory = run_dir / "trajectory.npz"
    if trajectory.is_file() and not rerun:
        print(f"[model] reuse {trajectory}")
        return trajectory

    ckpt_path = resolve_ckpt(cfg, ckpt)
    shard = resolve_existing(data.get("shard"))
    if shard is not None and shard.is_file():
        source_args = ["--shard", str(shard)]
    else:
        images = prepare_image_frames(dataset_dir, cfg, max_frames=max_frames)
        if images is None:
            raise SystemExit(
                "[error] 没有任何可推理的输入：\n"
                f"        data.shard 不存在（{shard}），data.images 不存在，data.images_archive 也没有。\n"
                "        先准备数据：datasets/train/README.md §4"
            )
        calib_path = calib or resolve_existing(data.get("calib")) or (ROOT / "configs" / "camera_calib.yaml")
        source_args = ["--images", str(images), "--calib", str(calib_path)]

    cmd = [
        sys.executable,
        str(ODOM_SCRIPTS / "run_odometry.py"),
        "--ckpt",
        str(ckpt_path),
        "--out-dir",
        str(run_dir),
        "--mode",
        mode,
        "--window",
        str(window),
        "--plot",
        *source_args,
    ]
    if max_frames:
        cmd += ["--max-frames", str(max_frames)]
    print("[model] " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    if not trajectory.is_file():
        raise SystemExit(f"[error] run_odometry 未产出 {trajectory}")
    return trajectory


# ------------------------------------------------------------------ entry points
def plot_gt_main(dataset_dir: Path, argv: Sequence[str] | None = None) -> int:
    dataset_dir = Path(dataset_dir)
    parser = argparse.ArgumentParser(
        description=f"{dataset_dir.name}: dataset-native GT odometry -> PNG."
    )
    parser.add_argument("--refresh", action="store_true", help="Re-export GT even if gt/ exists.")
    parser.add_argument("--stride", type=int, default=None, help="Override dataset.yaml gt.stride.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Override gt/data raw_dir (e.g. another server sequence).")
    parser.add_argument("--camera", default=None, help="Override gt.camera (TartanGround).")
    parser.add_argument("--stream", default=None, help="Override gt.stream (GrandTour).")
    parser.add_argument("--plane", choices=["xz", "xy", "yz"], default="xz")
    parser.add_argument("--out", type=Path, default=None, help="Default: <plots.dir>/gt_odometry.png")
    parser.add_argument("--no-plot", action="store_true", help="Export GT files only.")
    args = parser.parse_args(argv)

    try:
        cfg = load_dataset_config(dataset_dir)
        gt_cfg = _section(cfg, "gt")
        if args.raw_dir is not None:
            gt_cfg["raw_dir"] = str(args.raw_dir)
        if args.camera:
            gt_cfg["camera"] = args.camera
        if args.stream:
            gt_cfg["stream"] = args.stream
        npz_path = export_dataset_gt(
            dataset_dir, cfg, force=args.refresh, stride=args.stride, max_frames=args.max_frames
        )
    except (SystemExit, FileNotFoundError, ValueError) as exc:
        print(_system_exit_text(exc))
        return _exit_code(exc)

    if args.no_plot:
        print(f"[plot] skipped (--no-plot); GT at {npz_path}")
        return 0
    out_png = args.out or (plots_dir(cfg, dataset_dir) / "gt_odometry.png")
    try:
        poses, _ = pt.load_trajectory(npz_path)
        pt.plot_curves(
            [("dataset GT", pt.align_origin(poses))],
            out_png,
            plane=args.plane,
            title=f"Dataset GT odometry · {cfg.get('name', dataset_dir.name)}",
        )
    except RuntimeError as exc:
        print(f"[plot] {exc}")
        return 3
    return 0


def _system_exit_text(exc: BaseException) -> str:
    if isinstance(exc, SystemExit):
        if isinstance(exc.code, int):
            return f"[error] 退出码 {exc.code}（详见上方日志）"
        if exc.code is not None:
            return str(exc.code)
        return "[error] SystemExit"
    return f"[error] {exc}"


def _exit_code(exc: BaseException) -> int:
    """Preserve meaningful exit codes (e.g. 3 = optional dependency missing)."""
    if isinstance(exc, SystemExit) and isinstance(exc.code, int):
        return exc.code
    return 2


def plot_model_main(dataset_dir: Path, argv: Sequence[str] | None = None) -> int:
    dataset_dir = Path(dataset_dir)
    parser = argparse.ArgumentParser(
        description=f"{dataset_dir.name}: model inference odometry -> PNG."
    )
    parser.add_argument("--trajectory", type=Path, default=None, help="Plot an existing trajectory.")
    parser.add_argument("--ckpt", default=None, help="Path to best.pt (or set $LINGBOT_CKPT).")
    parser.add_argument("--shard", type=Path, default=None, help="Override data.shard for inference.")
    parser.add_argument("--images", type=Path, default=None, help="Override data.images (frame folder).")
    parser.add_argument("--images-archive", type=Path, default=None,
                        help="Override data.images_archive (zip/tar; extracted automatically).")
    parser.add_argument("--rerun", action="store_true", help="Force re-running inference.")
    parser.add_argument("--mode", choices=["incremental", "window"], default=None,
                        help="Default: dataset.yaml model.mode (or incremental).")
    parser.add_argument("--window", type=int, default=None,
                        help="Default: dataset.yaml model.window (or 32).")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None, help="Override model.out_dir.")
    parser.add_argument("--calib", type=Path, default=None)
    parser.add_argument("--plane", choices=["xz", "xy", "yz"], default="xz")
    parser.add_argument("--out", type=Path, default=None, help="Default: <plots.dir>/model_odometry.png")
    parser.add_argument("--with-gt", action="store_true", help="Overlay dataset GT if available.")
    parser.add_argument("--no-plot", action="store_true", help="Produce trajectory.npz only.")
    args = parser.parse_args(argv)

    try:
        cfg = load_dataset_config(dataset_dir)
        data_cfg = _section(cfg, "data")
        if args.shard is not None:
            data_cfg["shard"] = str(args.shard)
            data_cfg["images"] = ""
            data_cfg["images_archive"] = ""
        elif args.images is not None:
            data_cfg["shard"] = ""
            data_cfg["images"] = str(args.images)
            data_cfg["images_archive"] = ""
        elif args.images_archive is not None:
            data_cfg["shard"] = ""
            data_cfg["images"] = ""
            data_cfg["images_archive"] = str(args.images_archive)
        trajectory = args.trajectory or ensure_model_trajectory(
            dataset_dir,
            cfg,
            ckpt=args.ckpt,
            rerun=args.rerun,
            mode=args.mode,
            window=args.window,
            max_frames=args.max_frames,
            out_dir=args.out_dir,
            calib=args.calib,
        )
    except (SystemExit, FileNotFoundError, ValueError) as exc:
        print(_system_exit_text(exc))
        return _exit_code(exc)
    except subprocess.CalledProcessError as exc:
        print(f"[error] run_odometry 退出码 {exc.returncode}；先修日志里的报错再重跑")
        return 2

    if args.no_plot:
        print(f"[plot] skipped (--no-plot); model trajectory at {trajectory}")
        return 0

    curves = []
    try:
        poses, _ = pt.load_trajectory(trajectory)
        curves.append(("model inference", pt.align_origin(poses)))
        if args.with_gt:
            try:
                gt_npz = export_dataset_gt(dataset_dir, cfg)
            except (SystemExit, FileNotFoundError, ValueError) as exc:
                print(f"[warn] GT 不可用，只画模型曲线: {_system_exit_text(exc)}")
            else:
                gt_poses, _ = pt.load_trajectory(gt_npz)
                curves.insert(0, ("dataset GT", pt.align_origin(gt_poses)))
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}")
        return 2

    out_png = args.out or (plots_dir(cfg, dataset_dir) / "model_odometry.png")
    colors = ["#000000" if label == "dataset GT" else "#0072B2" for label, _ in curves]
    try:
        pt.plot_curves(
            curves,
            out_png,
            plane=args.plane,
            title=f"Model odometry · {cfg.get('name', dataset_dir.name)}",
            colors=colors,
        )
    except RuntimeError as exc:
        print(f"[plot] {exc}")
        return 3
    return 0


def route_map_main(test_root: Path, argv: Sequence[str] | None = None) -> int:
    test_root = Path(test_root)
    parser = argparse.ArgumentParser(
        description="Route map: dataset GT + teacher pseudo-GT + model inference (per test source)."
    )
    parser.add_argument("dataset", nargs="?", help="Folder name under datasets/test/.")
    parser.add_argument("--all", action="store_true", help="Run every test source with dataset.yaml.")
    parser.add_argument("--teacher", type=Path, default=None, help="Override teacher pseudo-GT path.")
    parser.add_argument("--trajectory", type=Path, default=None, help="Override model trajectory path.")
    parser.add_argument("--no-model", action="store_true",
                        help="Only GT + teacher; skip model inference/trajectory.")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--refresh-gt", action="store_true")
    parser.add_argument("--plane", choices=["xz", "xy", "yz"], default="xz")
    parser.add_argument(
        "--align",
        choices=["auto", "origin", "none", "scale", "sim3"],
        default="auto",
        help="auto=第 0 帧对齐 + 仅任意尺度线做 Sim(3) 显示对齐；"
        "origin=仅第 0 帧对齐（严格指标）；scale/sim3 仅用于显示",
    )
    parser.add_argument(
        "--gt-window",
        nargs=2,
        type=int,
        default=None,
        metavar=("START", "END"),
        help="GT sample window covered by the clip (comparison reference; figure still draws full GT).",
    )
    parser.add_argument(
        "--no-gt-window",
        action="store_true",
        help="Ignore the teacher's embedded gt_window; compare it against the full GT.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Fail when teacher/pred is missing.")
    parser.add_argument("--no-teacher-plot", action="store_true",
                        help="Don't write <plots.dir>/teacher_odometry.png.")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    if args.no_model and args.strict:
        print("[error] --no-model 与 --strict 不能同时使用（--strict 要求三条线齐全）")
        return 2

    if args.all:
        if args.dataset:
            print("[error] 不能同时给 <dataset> 和 --all")
            return 2
        if args.out or args.metrics_json:
            print("[error] --all 时每个测试源写到各自 plots.dir，不支持统一的 --out/--metrics-json")
            return 2
        targets = sorted(
            p.parent
            for p in test_root.glob("*/dataset.yaml")
            if not p.parent.name.startswith("_")
        )
        if not targets:
            print(f"[error] {test_root} 下没有 dataset.yaml")
            return 2
    else:
        if not args.dataset:
            print("[error] 用法：plot_route_map.py <dataset> 或 --all")
            return 2
        target = test_root / args.dataset
        if not (target / "dataset.yaml").is_file():
            print(f"[error] {target} 不是测试源（缺少 dataset.yaml）")
            return 2
        targets = [target]

    rc = 0
    for dataset_dir in targets:
        rc = max(rc, _route_map_one(dataset_dir, args))
    return rc


def _route_map_one(dataset_dir: Path, args: argparse.Namespace) -> int:
    try:
        cfg = load_dataset_config(dataset_dir)
        gt_npz = export_dataset_gt(dataset_dir, cfg, force=args.refresh_gt)
    except (SystemExit, FileNotFoundError, ValueError) as exc:
        print(f"[error] {dataset_dir.name} GT: {_system_exit_text(exc)}")
        return _exit_code(exc)

    teacher_value = _section(cfg, "teacher").get("trajectory")
    teacher = args.teacher or resolve_existing(teacher_value)
    if teacher is not None and not teacher.is_file():
        print(f"[warn] teacher.trajectory 不存在，忽略: {teacher}")
        teacher = None
    if teacher is not None:
        print(f"[teacher] {teacher}")
    elif teacher_value and args.teacher is None:
        print(f"[warn] teacher.trajectory 未找到，忽略: {_candidates_text(teacher_value)}")

    if args.no_model:
        pred = None
    else:
        pred = args.trajectory
        if pred is None:
            try:
                pred = ensure_model_trajectory(dataset_dir, cfg, ckpt=args.ckpt)
            except (SystemExit, FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
                print(f"[warn] {dataset_dir.name} 模型轨迹不可用: {_system_exit_text(exc)}")
                pred = None
    if args.strict and (teacher is None or pred is None):
        print(f"[error] --strict 要求 GT + 教师 + 模型三条线齐全（{dataset_dir.name}）")
        return 2

    plots = plots_dir(cfg, dataset_dir)
    out_png = args.out or (plots / "route_map.png")
    metrics_json = args.metrics_json or (plots / "route_map_metrics.json")
    command: list[str] = ["--gt", str(gt_npz), "--out", str(out_png),
                          "--metrics-json", str(metrics_json), "--plane", args.plane,
                          "--align", args.align]
    if args.gt_window:
        command += ["--gt-window", str(int(args.gt_window[0])), str(int(args.gt_window[1]))]
    if args.no_gt_window:
        command += ["--no-gt-window"]
    if teacher is not None:
        command += ["--teacher", str(teacher)]
    if pred is not None:
        command += ["--pred", str(pred)]
    if teacher is not None and not args.no_plot and not args.no_teacher_plot:
        command += ["--teacher-out", str(plots / "teacher_odometry.png")]
    if args.no_plot:
        command += ["--no-plot"]
    print(f"\n=== {dataset_dir.name} ===")
    return prm.main(command)
