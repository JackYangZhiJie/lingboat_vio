#!/usr/bin/env python3
"""End-to-end streaming odometry: image stream -> ONE continuous metric trajectory.

Unlike ``infer_sequence.py`` (which dumps a single clip and restarts the origin at
its first frame), this script keeps a running world frame, so frame ``t`` is
composed onto the trajectory built from frames ``< t``. That is a real odometer:

    frame 0 ──► T0 = I
    frame 1 ──► T1 = T0 @ ΔT(0→1)
    ...
    frame t ──► Tt = T(t-k) @ inv(T_local[0]) @ T_local[t]

Usage (shard with ground truth -> metrics as well):

  python scripts/test/odometry/run_odometry.py \
      --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
      --shard data/processed/shard_0012.npz \
      --window 32 --stride 1 \
      --out-dir outputs/odom/shard_0012

Usage (plain image folder, no ground truth):

  python scripts/test/odometry/run_odometry.py \
      --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
      --images ~/Program/lingbot_mono_vo/data/frames/seq_0000 \
      --calib configs/camera_calib.yaml --fps 10 \
      --out-dir outputs/odom/seq_0000 --plot

Usage (plain image folder for model input + external shard for GT/metrics):

  python scripts/test/odometry/run_odometry.py \
      --ckpt outputs/gct_small_vo_v1/stage1/best.pt \
      --images data/frames/seq_0000 \
      --gt-shard data/processed/seq_0000.npz \
      --calib configs/camera_calib.yaml --fps 10 \
      --out-dir outputs/odom_teacher/seq_0000

``--gt-shard`` decouples the model input from the teacher pseudo-GT so the
student can run on the exact deployment inputs (raw frames + camera_calib.yaml)
while teacher metrics/plots are still available.

Outputs (in ``--out-dir``):
  trajectory.npz          pose_c2w_metric [N,4,4] + timestamps + path_length_m
                          (+ pose_base2world_metric when --t-base-cam)
  trajectory.csv          frame,t,x,y,z,qx,qy,qz,qw,speed_mps
  trajectory.tum          evo-compatible (camera frame)
  trajectory_base.tum     base_link frame, REP-103 friendly (with --t-base-cam)
  trajectory_summary.json frame count, path length, window/stride, ATE/RPE (if GT),
                          plus provenance: ckpt sha256, config sha256, git commit
  trajectory.png          top view X-Z (with --plot; filename overridable via --plot-name)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_ROOT / "scripts" / "test" / "eval"))
sys.path.insert(0, str(_ROOT / "scripts" / "test" / "plot"))
sys.path.insert(0, str(_ROOT / "scripts" / "train" / "run"))

from lingbot_mono_vo.data.dataset import load_sequence  # noqa: E402
from lingbot_mono_vo.runtime import StreamingConfig, StreamingVO, save_trajectory, to_tum  # noqa: E402

from eval_se3_metric import evaluate_se3_metric  # noqa: E402
from train_distill import build_model_from_yaml, load_yaml  # noqa: E402


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def git_commit(start: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(start),
            capture_output=True,
            text=True,
            timeout=5,
        )
        text = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(start), capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return f"{text}{'-dirty' if dirty else ''}" if text else "unknown"
    except Exception:
        return "unknown"


def load_t_base_cam(calib_path: Path) -> np.ndarray | None:
    """Read ``camera.T_base_cam`` (camera -> base_link) as a 4x4 matrix."""
    try:
        with open(calib_path, "r", encoding="utf-8") as handle:
            cam = yaml.safe_load(handle).get("camera", {})
        block = cam.get("T_base_cam")
        if not block:
            return None
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(block["rotation_matrix"], dtype=np.float64)
        T[:3, 3] = np.asarray(block["translation"], dtype=np.float64)
        return T
    except Exception as exc:
        print(f"[warn] cannot read T_base_cam from {calib_path}: {exc}")
        return None


def load_model(model_cfg_path: Path, train_cfg_path: Path, ckpt_path: Path, device: torch.device):
    model_cfg = load_yaml(model_cfg_path)
    train_cfg = load_yaml(train_cfg_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    has_dino_weights = any(k.startswith("backbone.dino_vit.") for k in state.keys())
    # Inference is deterministic by construction (eval mode, no dropout), but the
    # model constructor still draws random init for parameters that the checkpoint
    # may not cover; fix the seed so even a partial load is reproducible run-to-run.
    torch.manual_seed(0)
    model = build_model_from_yaml(model_cfg, train_cfg, skip_pretrained_load=has_dino_weights)
    missing, unexpected = model.load_state_dict(state, strict=False)
    step = ckpt.get("step", "?") if isinstance(ckpt, dict) else "?"
    best_val = ckpt.get("best_val", float("nan")) if isinstance(ckpt, dict) else float("nan")
    print(f"[ckpt] {ckpt_path} step={step} best_val={best_val}")
    model._ckpt_meta = {
        "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "best_val": ckpt.get("best_val") if isinstance(ckpt, dict) else None,
        "path": str(ckpt_path),
    }
    if isinstance(step, (int, float)) and step < 10000:
        print(
            f"[warn] ckpt step={step} < 10000：大概率是冒烟/中间权重，"
            f"轨迹只能看格式，不能用于精度验收。"
        )
    if missing or unexpected:
        print(f"[warn] missing={list(missing)[:6]} unexpected={list(unexpected)[:6]}")
    return model, model_cfg, train_cfg


def parse_teacher_meta(raw_meta) -> dict:
    """Decode the ``teacher_meta_json`` scalar stored in a shard, if any."""
    if raw_meta is None:
        return {}
    try:
        value = raw_meta.item() if hasattr(raw_meta, "item") else raw_meta
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def load_gt_shard(path: Path) -> tuple[np.ndarray, dict, bool | None]:
    """Read only GT/metadata fields from a shard (avoid loading RGB/depth)."""
    with np.load(str(path), allow_pickle=False) as data:
        if "pose_c2w_metric" not in data.files:
            raise SystemExit(f"[error] --gt-shard 缺少 pose_c2w_metric: {path}")
        gt = np.array(data["pose_c2w_metric"], dtype=np.float32)
        raw_meta = np.array(data["teacher_meta_json"]) if "teacher_meta_json" in data.files else None
        raw_valid = np.array(data["scale_valid"]) if "scale_valid" in data.files else None
    teacher_meta = parse_teacher_meta(raw_meta)
    scale_valid = bool(raw_valid.item()) if raw_valid is not None else None
    return gt, teacher_meta, scale_valid


def print_gt_provenance(label: str, teacher_meta: dict, scale_valid: bool | None) -> None:
    print(f"[gt] source={label}")
    if teacher_meta:
        print(
            f"[gt] teacher policy={teacher_meta.get('keyframe_policy')} "
            f"interval={teacher_meta.get('keyframe_interval')} "
            f"persistent={teacher_meta.get('persistent_count')}"
        )
        if teacher_meta.get("keyframe_policy") == "fixed_interval":
            count = teacher_meta.get("input_count")
            official = (int(count) + 319) // 320 if count else "?"
            print(
                f"[warn] 这是实验性关键帧策略（interval="
                f"{teacher_meta.get('keyframe_interval')}），官方 Uniform320 "
                f"约为 {official}；伪 GT 与官方配方不可比。"
            )
    else:
        print(
            "[gt] 未找到 teacher manifest（真实 GT shard，或旧版教师 shard）；"
            "不同批次产出的 GT 可能不可比。"
        )
    print(f"[gt] scale_valid={scale_valid}")


def read_images(folder: Path, max_frames: int | None) -> list[Path]:
    import cv2  # local import: only needed for the image-folder path

    files = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not files:
        raise SystemExit(f"no images found in {folder}")
    return files[:max_frames] if max_frames else files


def calib_intrinsics(calib_path: Path, first_image: Path) -> tuple[float, float, float, float]:
    """Read (fx, fy, cx, cy) from configs/camera_calib.yaml, rescaled to the real image size."""
    import cv2

    with open(calib_path, "r", encoding="utf-8") as handle:
        cam = yaml.safe_load(handle)["camera"]
    image = cv2.imread(str(first_image))
    if image is None:
        raise SystemExit(f"cannot read {first_image}")
    h, w = image.shape[:2]
    sx = w / float(cam.get("width", w))
    sy = h / float(cam.get("height", h))
    fx, fy = float(cam["fx"]) * sx, float(cam["fy"]) * sy
    cx, cy = float(cam["cx"]) * sx, float(cam["cy"]) * sy
    print(f"[calib] {calib_path.name}: {w}x{h}, fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    return fx, fy, cx, cy


def drift_table(pred: np.ndarray, gt: np.ndarray) -> list[dict]:
    """ATE at 25/50/75/100 % of the trajectory — the classic drift curve."""
    rows = []
    n = min(len(pred), len(gt))
    for frac in (0.25, 0.5, 0.75, 1.0):
        k = max(2, int(round(n * frac)))
        res = evaluate_se3_metric(pred[:k], gt[:k])
        rows.append({"fraction": frac, "frames": k, **{k2: round(v, 6) for k2, v in res.items()}})
    return rows


def maybe_plot(poses: np.ndarray, gt: np.ndarray | None, out_png: Path) -> None:
    """Top-view X-Z plot rendered with the same core as ``plot_trajectory.py``.

    Both curves are expressed in their own frame 0 (``inv(T0) @ T``), matching
    ``evaluate_se3_metric`` and ``teacher_vs_model.png``. Plotting raw world
    coordinates used to make this figure disagree with the frame-0 aligned
    comparison whenever the GT/teacher poses did not start at identity.
    """
    try:
        import plot_trajectory as pt
        import matplotlib  # noqa: F401  (fail fast if the optional dep is missing)
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[plot] skipped ({type(exc).__name__}: {exc}); pip install matplotlib to enable")
        return

    curves: list[tuple[str, np.ndarray]] = []
    linestyles: list[str] = []
    if gt is not None:
        n = min(len(poses), len(gt))
        if n != len(poses) or n != len(gt):
            print(
                f"[plot] 轨迹帧数不一致 (odometry={len(poses)}, gt={len(gt)})，"
                f"仅绘制前 {n} 帧"
            )
        if n >= 2:
            curves.append(("odometry", pt.align_origin(np.asarray(poses[:n], dtype=np.float64))))
            curves.append(("ground truth", pt.align_origin(np.asarray(gt[:n], dtype=np.float64))))
            linestyles = ["-", "--"]
    if not curves:
        curves = [("odometry", pt.align_origin(np.asarray(poses, dtype=np.float64)))]
        linestyles = ["-"]

    try:
        pt.plot_curves(
            curves,
            out_png,
            plane="xz",
            title="Streaming metric odometry (top view)",
            linestyles=linestyles,
        )
    except RuntimeError as exc:
        print(f"[plot] skipped ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Causal streaming metric odometry.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)

    parser.add_argument("--shard", type=Path, help="npz shard (provides model images/intrinsics and GT).")
    parser.add_argument("--images", type=Path, help="Folder of ordered RGB frames (model input).")
    parser.add_argument(
        "--gt-shard",
        type=Path,
        default=None,
        help="With --images: read GT/metrics from this shard without using its images/intrinsics.",
    )

    parser.add_argument("--calib", type=Path, default=Path("configs/camera_calib.yaml"))
    parser.add_argument("--window", type=int, default=32, help="Frames per forward (<= trained seq).")
    parser.add_argument("--stride", type=int, default=1, help="Frames emitted per forward (1 = strict).")
    parser.add_argument(
        "--mode",
        choices=["window", "incremental"],
        default="window",
        help="window = re-run a sliding clip; incremental = KV-cached single-frame steps (~window x faster).",
    )
    parser.add_argument(
        "--max-segment-frames",
        type=int,
        default=0,
        help="Incremental mode: re-anchor KV cache after N frames (0 = auto rope_max_frames-8; set 24~32 for Stage-1 ckpts).",
    )
    parser.add_argument("--height", type=int, default=None, help="Canvas height (default: config bucket).")
    parser.add_argument("--width", type=int, default=None, help="Canvas width (default: config bucket).")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=10.0, help="Only used for --images timestamps.")
    parser.add_argument("--depth", action="store_true", help="Also decode metric depth per window.")
    parser.add_argument(
        "--keyframe-gating",
        action="store_true",
        help="Incremental mode: freeze KV cache when robot is stationary.",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.0,
        help="Optional fixed per-camera metric scale calibration multiplier s_cal (default: 1.0).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/odom/run"))
    parser.add_argument("--plot", action="store_true", help="Save a top-view PNG (needs matplotlib).")
    parser.add_argument(
        "--plot-name",
        default="trajectory.png",
        help="PNG filename under --out-dir when --plot is set (default: trajectory.png).",
    )
    parser.add_argument(
        "--t-base-cam",
        action="store_true",
        help="Also emit the trajectory in the robot base_link frame (uses calib T_base_cam).",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if (args.shard is None) == (args.images is None):
        parser.error("exactly one of --shard or --images is required")
    if args.gt_shard is not None and args.images is None:
        parser.error("--gt-shard requires --images (use --shard alone to read model inputs from a shard)")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, model_cfg, train_cfg = load_model(
        args.model_config, args.train_config, args.ckpt, device
    )

    buckets = train_cfg["data"]["train_resolutions"]
    bucket = buckets[min(1, len(buckets) - 1)]
    hw = (
        int(args.height) if args.height is not None else int(bucket[0]),
        int(args.width) if args.width is not None else int(bucket[1]),
    )
    seq_caps = [
        int(stage["seq_len_end"])
        for stage in train_cfg.get("curriculum", {}).values()
        if isinstance(stage, dict) and "seq_len_end" in stage
    ]
    if not getattr(model, "is_relative_vo", False) and seq_caps and args.window > max(seq_caps):
        print(
            f"[warn] window={args.window} exceeds every trained seq_len ({max(seq_caps)}); "
            f"the model will extrapolate beyond its curriculum"
        )

    cfg = StreamingConfig(
        window=args.window,
        stride=args.stride,
        hw=hw,
        run_depth=args.depth,
        mode=args.mode,
        max_segment_frames=args.max_segment_frames,
        keyframe_gating=args.keyframe_gating,
        scale_factor=args.scale_factor,
    )
    vo = StreamingVO(model, cfg, device=device)
    print(
        f"[odom] device={device.type} mode={cfg.mode} window={cfg.window} "
        f"stride={cfg.stride} hw={hw} max_seg={cfg.max_segment_frames} "
        f"kf_gate={cfg.keyframe_gating} scale={cfg.scale_factor}"
    )

    gt_poses = None
    gt_source: str | None = None
    teacher_meta: dict = {}
    scale_valid: bool | None = None
    if args.shard is not None:
        data = load_sequence(args.shard)
        images = data["images"]
        intrinsics = data["intrinsics"].astype(np.float32)
        gt_poses = data["pose_c2w_metric"].astype(np.float32)
        teacher_meta = parse_teacher_meta(data.get("teacher_meta_json"))
        raw_valid = data.get("scale_valid")
        scale_valid = bool(raw_valid.item()) if raw_valid is not None else None
        gt_source = "shard"
        print_gt_provenance(gt_source, teacher_meta, scale_valid)
        if args.max_frames:
            images = images[: args.max_frames]
            intrinsics = intrinsics[: args.max_frames]
            gt_poses = gt_poses[: args.max_frames]
        timestamps = np.arange(len(images), dtype=np.float64) / args.fps
        print(f"[data] shard {args.shard.name}: {len(images)} frames, canvas {images.shape[1:3]}")
    else:
        files = read_images(args.images, args.max_frames)
        fx, fy, cx, cy = calib_intrinsics(args.calib, files[0])
        intrinsics = np.tile(np.array([fx, fy, cx, cy], dtype=np.float32), (len(files), 1))
        timestamps = np.arange(len(files), dtype=np.float64) / args.fps
        print(f"[data] {len(files)} frames from {args.images}")

        if args.gt_shard is not None:
            gt_poses, teacher_meta, scale_valid = load_gt_shard(args.gt_shard)
            if len(gt_poses) < len(files):
                raise SystemExit(
                    f"[error] --gt-shard 只有 {len(gt_poses)} 帧，但图像有 {len(files)} 帧: {args.gt_shard}"
                )
            if len(gt_poses) > len(files):
                print(
                    f"[gt] trim GT {len(gt_poses)} -> {len(files)} frames to match --images / --max-frames"
                )
                gt_poses = gt_poses[: len(files)]
            gt_source = f"shard:{args.gt_shard}"
            print_gt_provenance(gt_source, teacher_meta, scale_valid)

        import cv2

        def _iter():
            for path in files:
                img = cv2.imread(str(path))
                if img is None:
                    raise SystemExit(f"cannot read {path}")
                yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        images = _iter()

    start = time.perf_counter()
    poses = vo.run_frames(images, intrinsics)
    elapsed = time.perf_counter() - start
    n = len(poses)
    fps = n / elapsed if elapsed > 0 else 0.0
    print(f"[odom] {n} poses, {vo.forwards} window forward(s), {elapsed:.2f}s ({fps:.2f} fps)")

    meta = {
        "ckpt": str(args.ckpt),
        "ckpt_sha256_16": sha256_of(args.ckpt),
        "ckpt_step": getattr(model, "_ckpt_meta", {}).get("step"),
        "ckpt_best_val": getattr(model, "_ckpt_meta", {}).get("best_val"),
        "model_config": str(args.model_config),
        "model_config_sha256_16": sha256_of(args.model_config),
        "train_config": str(args.train_config),
        "train_config_sha256_16": sha256_of(args.train_config),
        "git_commit": git_commit(Path(__file__).resolve().parents[3]),
        "torch": torch.__version__,
        "device": str(device),
        "source": str(args.shard or args.images),
        "input_mode": "shard" if args.shard is not None else "images",
        "intrinsics_source": "shard" if args.shard is not None else f"calib:{args.calib}",
        "gt_source": gt_source,
        "scale_factor": float(args.scale_factor),
        "max_segment_frames": int(cfg.max_segment_frames),
        "keyframe_gating": bool(cfg.keyframe_gating),
        "calib_sha256_16": sha256_of(args.calib) if args.calib.is_file() else None,
        "gt_teacher": teacher_meta,
        "gt_scale_valid": scale_valid,
        "window": cfg.window,
        "stride": cfg.stride,
        "mode": cfg.mode,
        "segments": vo.segments,
        "keyframes_committed": vo.keyframes_committed,
        "effective_scale": round(vo.effective_scale, 4),
        "canvas_hw": list(hw),
        "forwards": vo.forwards,
        "wall_time_s": round(elapsed, 3),
        "throughput_fps": round(fps, 2),
    }

    # --- optional base_link trajectory (REP-103 friendly) --------------------
    extras: dict[str, np.ndarray] = {}
    base_tum_path: Path | None = None
    if args.t_base_cam:
        T_base_cam = load_t_base_cam(args.calib)
        if T_base_cam is None:
            print("[warn] --t-base-cam requested but camera.T_base_cam is missing from the calib file")
        else:
            # T_world_base = T_world_cam @ inv(T_base_cam)
            base_poses = np.einsum(
                "nij,jk->nik", poses.astype(np.float64), np.linalg.inv(T_base_cam)
            ).astype(np.float32)
            extras["pose_base2world_metric"] = base_poses
            base_tum_path = Path(args.out_dir) / "trajectory_base.tum"
            base_tum_path.parent.mkdir(parents=True, exist_ok=True)
            base_tum_path.write_text(to_tum(base_poses, timestamps), encoding="utf-8")
            meta["base_frame"] = "base_link (T_base_cam applied)"
            p0 = base_poses[0, :3, 3]
            print(f"[base] base_link origin at frame 0: ({p0[0]:.3f}, {p0[1]:.3f}, {p0[2]:.3f}) m")

    if gt_poses is not None:
        rows = drift_table(poses, gt_poses)
        full = rows[-1]
        meta["se3_metric"] = full
        meta["drift_curve"] = rows
        print("\n=== Strict SE(3) metric (no scale alignment) ===")
        print(f"  ATE RMSE        : {full['ate_se3_m']:.4f} m")
        print(f"  path length     : pred {full['pred_length_m']:.3f} m / gt {full['gt_length_m']:.3f} m")
        print(f"  scale error     : {full['scale_error_pct']:.2f} %")
        print(f"  RPE trans / rot : {full['rpe_trans_m']:.4f} m / {full['rpe_rot_deg']:.3f} deg")
        print("\n=== Drift curve (ATE at trajectory fraction) ===")
        for row in rows:
            print(
                f"  {int(row['fraction'] * 100):3d}%  frames={row['frames']:4d}  "
                f"ATE={row['ate_se3_m']:.4f} m  scale={row['scale_error_pct']:.2f} %"
            )

        # Acceptance verdict (same thresholds as docs/09 §6). A FAIL here means
        # the checkpoint/data must be fixed; stitching cannot create motion that
        # the model never predicted.
        reasons: list[str] = []
        length_ratio = full["pred_length_m"] / max(full["gt_length_m"], 1e-9)
        if full["scale_error_pct"] > 5.0:
            reasons.append(f"scale_error {full['scale_error_pct']:.2f}% > 5%")
        if full["ate_se3_m"] > 0.05 * full["gt_length_m"]:
            reasons.append(
                f"ATE/GT {100.0 * full['ate_se3_m'] / max(full['gt_length_m'], 1e-9):.2f}% > 5%"
            )
        if full["rpe_rot_deg"] > 0.5:
            reasons.append(f"rpe_rot {full['rpe_rot_deg']:.2f} deg > 0.5")
        verdict = "PASS" if not reasons else "FAIL"
        meta["verdict"] = {
            "status": verdict,
            "reasons": reasons,
            "length_ratio": round(length_ratio, 4),
            "thresholds": {
                "scale_error_pct": 5.0,
                "ate_over_gt_pct": 5.0,
                "rpe_rot_deg": 0.5,
            },
        }
        print(f"\n[verdict] {verdict}  (pred/gt length = {length_ratio:.2f})")
        for reason in reasons:
            print(f"  - {reason}")
        if length_ratio < 0.5:
            print(
                "[hint] 预测轨迹明显短于 GT：优先查 ckpt 步数（2000 步冒烟权重不能验收）、"
                "训练域/相机内参是否匹配；拼接补不出模型没预测出的运动。"
            )
        elif length_ratio > 2.0:
            print(
                "[hint] 预测轨迹明显长于 GT：多为米制尺度标定或抽帧帧率不一致。"
            )

    paths = save_trajectory(poses, args.out_dir, timestamps, meta=meta, extras=extras)
    if base_tum_path is not None:
        paths["base_tum"] = str(base_tum_path)
    print("\n[out] " + ", ".join(f"{k}={v}" for k, v in paths.items()))

    if args.plot:
        maybe_plot(poses, gt_poses, Path(args.out_dir) / args.plot_name)

    gt_len = float(np.linalg.norm(np.diff(gt_poses[:, :3, 3], axis=0), axis=-1).sum()) if gt_poses is not None else 0.0
    if gt_len > 0:
        print(f"[check] predicted {float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=-1).sum()):.3f} m vs GT {gt_len:.3f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
