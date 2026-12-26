"""Sequence dataset for GCT-Small-VO distillation training.

This module was missing from the initial repository drop while both
``scripts/train/train_distill.py`` and ``tests/test_core_contracts.py`` already import it.
It implements the remaining contract:

  * ``foldback_sample_indices``  - forward/backward foldback frame sampler (doc 03 §3.3-2)
  * ``FoldbackSequenceDataset``  - loads the ``.npz`` shards produced by
    ``scripts/dataset/extract_teacher_gt.py`` and turns them into 5-channel (RGB + RayMap)
    multi-resolution training clips
  * ``build_manifest``           - scans a directory of shards and writes
    ``train_manifest.json`` / ``val_manifest.json`` consumed by the trainer

Shard schema (doc 02 §4)::

    images           [S, H, W, 3]   uint8
    intrinsics       [S, 4]         float32  (fx, fy, cx, cy) in source pixels
    pose_c2w_metric  [S, 4, 4]      float32
    depth_metric     [S, H/4, W/4]  float16  (metric metres)
    depth_conf       [S, H/4, W/4]  float16
    teacher_special  [S, 6, 2048]   float16
    scale_valid      ()             bool
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, get_worker_info

from lingbot_mono_vo.geometry.ray_map import build_ray_map, resize_crop_with_intrinsics

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

PATCH_SIZE = 14


def foldback_sample_indices(
    total_frames: int,
    seq_len: int,
    strides: Sequence[int] = (1, 2, 3, 4),
    start: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sample ``seq_len`` frame indices with a bidirectional foldback walk.

    The walk starts at a random frame, advances with a random stride, and reverses
    direction (re-sampling the stride) whenever it would leave ``[0, total_frames)``.
    This removes the "always walking forward" motion prior bias (doc 03 §3.3-2).
    Sequences shorter than ``seq_len`` are traversed by bouncing, so the returned
    index array always has exactly ``seq_len`` entries.
    """
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    rng = rng or np.random.default_rng()
    strides = tuple(int(s) for s in strides) or (1,)
    if total_frames == 1:
        return np.zeros(seq_len, dtype=np.int64)

    idx = int(rng.integers(0, total_frames)) if start is None else int(start)
    idx = int(np.clip(idx, 0, total_frames - 1))
    direction = 1 if rng.random() < 0.5 else -1
    step = int(rng.choice(strides))

    out = np.empty(seq_len, dtype=np.int64)
    for t in range(seq_len):
        out[t] = idx
        nxt = idx + direction * step
        if nxt < 0 or nxt >= total_frames:
            direction = -direction
            step = int(rng.choice(strides))
            nxt = idx + direction * step
        idx = int(np.clip(nxt, 0, total_frames - 1))
    return out


class ShardStickyBatchSampler(Sampler[list[int]]):
    """Batch sampler that keeps each DataLoader worker on one shard for a while.

    A shard is a single compressed ``.npz`` (typically 0.4–0.8 GB compressed, ~1 GB
    decoded).  ``FoldbackSequenceDataset.__getitem__`` caches the decompressed shard,
    but a plain ``shuffle=True`` sampler picks a random shard for every sample, so
    every worker misses that 1-entry cache and spends seconds decompressing before
    the GPU can run (measured 4.5 s for a 447 MB shard on CPU).

    PyTorch's multiprocessing DataLoader dispatches batches round-robin to workers
    (batch ``i`` -> worker ``i % num_workers``).  We build one shard stream per worker
    lane and interleave the lanes so every worker stays on its current shard for
    ``samples_per_shard`` samples before moving on.  This mirrors shard-sequential
    streaming pipelines (WebDataset / MosaicML Streaming / NeMo) while keeping the
    existing map-style dataset and manifest unchanged.
    """

    def __init__(
        self,
        num_shards: int,
        batch_size: int,
        *,
        num_workers: int = 0,
        samples_per_shard: int = 128,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        if int(num_shards) <= 0:
            raise ValueError(f"num_shards must be positive, got {num_shards}")
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.num_shards = int(num_shards)
        self.batch_size = int(batch_size)
        self.num_workers = max(1, int(num_workers))
        self.batches_per_shard = max(1, int(samples_per_shard) // self.batch_size)
        self.samples_per_shard = self.batches_per_shard * self.batch_size
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def _num_lanes(self) -> int:
        return min(self.num_workers, self.num_shards) if self.num_shards else 1

    def __len__(self) -> int:
        lanes = self._num_lanes()
        shards_per_lane = (self.num_shards + lanes - 1) // lanes
        return lanes * shards_per_lane * self.batches_per_shard

    def __iter__(self) -> Iterator[list[int]]:
        epoch = self._epoch
        self._epoch += 1
        rng = np.random.default_rng([self.seed, epoch])
        order = rng.permutation(self.num_shards).tolist() if self.shuffle else list(range(self.num_shards))
        lanes = self._num_lanes()
        lane_shards = [order[i::lanes] for i in range(lanes)]
        # Pad shorter lanes with random extra visits so every lane has identical
        # length: that keeps DataLoader's cyclic worker assignment aligned with the
        # lane streams for the entire epoch (no worker-switch cache misses at the tail).
        max_shards = max(len(s) for s in lane_shards)
        for shard_list in lane_shards:
            while len(shard_list) < max_shards:
                shard_list.append(int(rng.integers(0, self.num_shards)))

        streams = []
        for shard_list in lane_shards:
            def _lane(shards: list[int] = shard_list) -> Iterator[list[int]]:
                for shard in shards:
                    for _ in range(self.batches_per_shard):
                        yield [shard] * self.batch_size
            streams.append(_lane())

        rounds = max_shards * self.batches_per_shard
        for _ in range(rounds):
            for stream in streams:
                yield next(stream)


def load_sequence(path: Union[str, Path]) -> Dict[str, Any]:
    """Load one ``.npz`` shard into plain numpy arrays (fully materialised)."""
    with np.load(str(path)) as data:
        return {k: np.array(data[k]) for k in data.files}


_SHARD_CACHE_MAX = max(0, int(os.environ.get("LINGBOT_SHARD_CACHE", "1")))
_SHARD_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def clear_shard_cache() -> None:
    """Release cached decompressed shards in the current process (e.g. after validation)."""
    _SHARD_CACHE.clear()


def _load_shard_cached(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a shard, keeping the most recently used one in memory.

    ``__getitem__`` used to decompress the whole shard on every sample; for
    long clips that dominates training time. ``ShardStickyBatchSampler`` keeps
    each DataLoader worker on one shard long enough that a 1-entry cache covers
    almost every sample. Set ``LINGBOT_SHARD_CACHE=0`` to disable.
    """
    key = str(path)
    cached = _SHARD_CACHE.get(key)
    if cached is not None:
        _SHARD_CACHE.move_to_end(key)
        return cached
    data = load_sequence(key)
    if _SHARD_CACHE_MAX > 0:
        _SHARD_CACHE[key] = data
        while len(_SHARD_CACHE) > _SHARD_CACHE_MAX:
            _SHARD_CACHE.popitem(last=False)
    return data


def _sequence_frame_count(path: Union[str, Path]) -> int:
    """Cheaply read ``S`` from a shard without decompressing the RGB payload."""
    with np.load(str(path)) as data:
        if "pose_c2w_metric" in data.files:
            return int(data["pose_c2w_metric"].shape[0])
        if "images" in data.files:
            return int(data["images"].shape[0])
    raise ValueError(f"{path} is not a valid LingBot-Mono-VO shard (missing pose/images).")


# A *training* shard must carry RGB + geometry. Trajectory-only files written by
# ``stitch_trajectories.py`` / ``run_odometry.py`` / the plotting helpers also store
# ``pose_c2w_metric``, so a bare ``**/*.npz`` scan used to put them into the manifest
# and the first DataLoader batch died with ``KeyError: 'images'``.
TRAINING_SHARD_KEYS = ("images", "intrinsics", "pose_c2w_metric", "depth_metric", "depth_conf")

# ``convert_tartan_gt.py --frames-per-shard`` writes ``<seq>_pN``; all parts of one
# sequence stay the *same* trajectory (same scene, adjacent time windows), so they
# must never be split across train/val. ``P####`` sequence ids are 4 digits, hence
# the 1–3 digit limit.
_SHARD_PART_RE = re.compile(r"_p\d{1,3}$")


def trajectory_group(path: Union[str, Path]) -> str:
    """Group key shared by every part of one trajectory (``foo_p3`` -> ``foo``)."""
    return _SHARD_PART_RE.sub("", Path(path).stem)


def missing_training_keys(path: Union[str, Path]) -> List[str]:
    """Return which training-schema keys ``path`` lacks (empty list = usable shard)."""
    try:
        with np.load(str(path)) as data:
            keys = set(data.files)
    except Exception as exc:  # noqa: BLE001 - truncated/corrupt npz: report, don't crash
        return [f"<unreadable: {exc}>"]
    return [key for key in TRAINING_SHARD_KEYS if key not in keys]


def build_manifest(
    npz_dir: Union[str, Path],
    out_dir: Union[str, Path, None] = None,
    val_ratio: float = 0.1,
    seed: int = 0,
    pattern: str = "**/*.npz",
) -> Dict[str, List[str]]:
    """Scan ``npz_dir`` for shards and write ``train_manifest.json`` / ``val_manifest.json``.

    ``out_dir`` defaults to ``npz_dir`` itself so that the manifests land next to the
    shards (which is where ``configs/train_distill.yaml`` looks for them).
    """
    root = Path(npz_dir)
    found = sorted(str(p.as_posix()) for p in root.glob(pattern))
    if not found:
        raise FileNotFoundError(f"No '.npz' shards found under {root} (pattern={pattern!r})")

    files: List[str] = []
    for path in found:
        missing = missing_training_keys(path)
        if missing:
            print(f"[skip] {path} 缺 {', '.join(missing)} -> 不是训练 shard（轨迹/教师拼接文件？）")
            continue
        files.append(path)
    if len(files) != len(found):
        print(
            f"[skip] 忽略 {len(found) - len(files)}/{len(found)} 个非训练 npz，"
            f"其余 {len(files)} 个参与 train/val 划分"
        )
    if not files:
        raise FileNotFoundError(
            f"{root} 下有 {len(found)} 个 .npz，但没有一个含训练字段 "
            f"({', '.join(TRAINING_SHARD_KEYS)})。\n"
            f"  常见原因：教师拼接轨迹（stitch_trajectories.py / plot_*.py 的输出）"
            f"和训练 shard 放进了同一目录。\n"
            f"  训练 shard 由 convert_tartan_gt.py / convert_v2_npz.py 生成，"
            f"换一个只放训练 shard 的目录再重建清单。"
        )

    rng = np.random.default_rng(seed)

    # One trajectory may be cut into ``_p1.._pN`` parts. Window sampling never
    # crosses a file boundary (``foldback_sample_indices`` runs on one shard), but
    # parts of the same clip share scene/motion, so putting them on both sides of
    # the split makes the val metric optimistic. Keep whole groups together.
    groups: Dict[str, List[str]] = {}
    for path in files:
        groups.setdefault(trajectory_group(path), []).append(path)

    # A base shard that sits next to its own parts would supervise the same frames
    # twice (happens when a manual convert did not retire the original file).
    mixed = [
        (name, members)
        for name, members in groups.items()
        if len(members) > 1 and any(Path(m).stem == name for m in members)
    ]
    if mixed:
        detail = "; ".join(
            ", ".join(Path(m).name for m in sorted(members)) for _, members in mixed[:3]
        )
        raise ValueError(
            "[error] 同一序列的原单文件与分片同时在目录里，这些帧会被重复监督：\n  "
            f"{detail}\n"
            "  处理：移走/删除原单文件（manage_shards 默认移到 data/processed_unsplit/），"
            "或删掉分片后重新转换，再重建清单。"
        )

    # With >= 2 shards always keep at least one for validation: `round(n * 0.1)` is 0
    # for n = 2..4 and used to produce an empty val manifest -> training crash.
    if len(files) > 1:
        n_val = max(1, int(round(len(files) * float(val_ratio))))
        n_val = min(n_val, len(files) - 1)
    else:
        n_val = 0

    val_paths: List[str] = []
    train_paths: List[str] = []
    if n_val and len(groups) >= 2:
        # Pick whole trajectories that best fit the requested val share.
        pool = [(len(parts), name) for name, parts in groups.items()]
        rng.shuffle(pool)  # only breaks ties between equally sized groups
        remaining = n_val
        chosen: List[str] = []
        while remaining > 0 and len(pool) > 1:  # always leave a train trajectory
            pool.sort(key=lambda item: abs(item[0] - remaining))
            size, name = pool.pop(0)
            chosen.append(name)
            remaining -= size
        for name, parts in groups.items():
            (val_paths if name in chosen else train_paths).extend(parts)
        val_paths.sort()
        train_paths.sort()
        if len(groups) != len(files):
            print(
                f"[manifest] val 按轨迹成组：{len(chosen)}/{len(groups)} 条轨迹 "
                f"({len(val_paths)}/{len(files)} 个 shard)；同一条轨迹的分片不会跨 train/val"
            )
    else:
        order = rng.permutation(len(files))
        val_paths = [files[i] for i in order[:n_val]]
        train_paths = [files[i] for i in order[n_val:]]
        if n_val and len(groups) < 2:
            print(
                "[warn] 只有 1 条轨迹（多个分片）：无法做轨迹级隔离，val 会包含同轨迹的"
                "其他时间窗，指标偏乐观；建议再加入至少 1 条别的序列"
            )

    payload = {
        "sequences": [
            {"path": p, "num_frames": _sequence_frame_count(p)} for p in files
        ],
        "train": train_paths,
        "val": val_paths,
    }

    target = Path(out_dir) if out_dir is not None else root
    target.mkdir(parents=True, exist_ok=True)
    (target / "train_manifest.json").write_text(
        json.dumps({"sequences": [p for p in train_paths]}, indent=2), encoding="utf-8"
    )
    (target / "val_manifest.json").write_text(
        json.dumps({"sequences": [p for p in val_paths]}, indent=2), encoding="utf-8"
    )
    (target / "manifest_index.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[manifest] {len(train_paths)} train / {len(val_paths)} val shards -> {target}"
    )
    if n_val == 0:
        print(
            "[warn] 只有 1 个 shard：val 集为空。训练时会用训练清单兼任验证（指标偏乐观）；"
            "建议至少收集 2 段数据后重建 manifest。"
        )
    return {"train": train_paths, "val": val_paths}


def read_manifest_paths(manifest_path: Union[str, Path]) -> List[str]:
    """Read a manifest and return its sequence paths (empty list if there are none)."""
    p = Path(manifest_path)
    if not p.is_file():
        # A very common mistake: build_manifest wrote the file somewhere else.
        found = sorted({str(hit) for pattern in ("**/*.json",) for hit in Path.cwd().glob(pattern) if hit.name == p.name})
        hint = ""
        if found:
            hint = "\n  Found elsewhere: " + ", ".join(found[:5]) + "\n  (manifests must sit next to the shards)"
        raise FileNotFoundError(
            f"Manifest not found: {p}.{hint}\n"
            f"  Fix: python scripts/dataset/build_manifest.py --npz-dir {p.parent} --out-dir {p.parent}"
        )
    # utf-8-sig: tolerate a BOM (Windows editors / PowerShell Set-Content add one).
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Manifest {p} is not valid JSON ({exc.msg} at line {exc.lineno}).\n"
            f"  Fix: re-generate it with python scripts/dataset/build_manifest.py --npz-dir {p.parent}"
        ) from exc
    if isinstance(raw, dict):
        raw = raw.get("sequences", raw.get("paths", []))
    paths: List[str] = []
    for item in raw:
        if isinstance(item, str):
            paths.append(item)
        elif isinstance(item, dict) and "path" in item:
            paths.append(str(item["path"]))

    # A manifest may store paths relative to another cwd or absolute paths from
    # another machine (e.g. migrating from a local server to Google Colab).
    # If the recorded path no longer exists but the shard sits next to the
    # manifest, transparently fall back to the sibling shard.
    manifest_dir = p.parent
    resolved: List[str] = []
    for item in paths:
        cand = Path(item)
        if cand.exists():
            resolved.append(item)
            continue
        sibling = manifest_dir / cand.name
        resolved.append(str(sibling) if sibling.exists() else item)
    return resolved


def _read_manifest_paths(manifest_path: Union[str, Path]) -> List[str]:
    """Backwards-compatible alias of :func:`read_manifest_paths`."""
    return read_manifest_paths(manifest_path)


def _resize_crop_depth(
    depth: np.ndarray,
    src_hw: Tuple[int, int],
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """Apply the exact same aspect-preserving resize+center crop to a 1/4-res depth map."""
    h_in, w_in = src_hw
    h_out, w_out = target_hw
    d_h, d_w = depth.shape[:2]
    ratio = d_w / float(w_in)

    scale = max(w_out / float(w_in), h_out / float(h_in))
    w_scaled = int(round(w_in * scale))
    h_scaled = int(round(h_in * scale))
    x0 = (w_scaled - w_out) // 2
    y0 = (h_scaled - h_out) // 2

    dw_scaled = max(1, int(round(w_scaled * ratio)))
    dh_scaled = max(1, int(round(h_scaled * ratio)))
    resized = cv2.resize(depth.astype(np.float32), (dw_scaled, dh_scaled), cv2.INTER_NEAREST)

    dx0 = int(round(x0 * ratio))
    dy0 = int(round(y0 * ratio))
    crop_w = max(1, int(round(w_out * ratio)))
    crop_h = max(1, int(round(h_out * ratio)))
    cropped = resized[dy0 : dy0 + crop_h, dx0 : dx0 + crop_w]

    final = cv2.resize(cropped, (max(1, w_out // 4), max(1, h_out // 4)), cv2.INTER_NEAREST)
    return final


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    total = k.sum()
    return k / total if total > 0 else k


def _rodrigues_np(omega_rad: np.ndarray) -> np.ndarray:
    """3-vector axis-angle (radians) -> 3x3 float64 rotation matrix."""
    omega = np.asarray(omega_rad, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    axis = omega / theta
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def warp_frame_pure_rotation_np(
    image: np.ndarray,
    depth: np.ndarray,
    conf: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    R_aug: np.ndarray,
    zoom: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    """Projectively exact pinhole homography warp for an in-place camera rotation ``R_aug``.

    Rotating camera ``k`` about its optical centre so ``R'_k = R_k @ R_aug`` (``t'_k = t_k``)
    maps destination ray ``p'_k`` to source ray ``p_k = R_aug @ p'_k``, inducing the depth-free
    homography ``u_src ~ K_src @ R_aug @ inv(K_dst) @ u_dst`` and exact Z-depth scaling
    ``Z'_dst = Z_src / (R_aug @ r'_dst)_z``.
    """
    h_in, w_in = image.shape[:2]
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    fx_d, fy_d = fx * float(zoom), fy * float(zoom)
    intr_dst = (fx_d, fy_d, cx, cy)

    R = np.asarray(R_aug, dtype=np.float64).reshape(3, 3)
    if np.allclose(R, np.eye(3), atol=1e-7) and abs(float(zoom) - 1.0) < 1e-6:
        return image, depth, conf, intr_dst

    K_src = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_dst_inv = np.array(
        [[1.0 / max(fx_d, 1e-4), 0.0, -cx / max(fx_d, 1e-4)],
         [0.0, 1.0 / max(fy_d, 1e-4), -cy / max(fy_d, 1e-4)],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_dst_to_src = K_src @ R @ K_dst_inv

    img_w = cv2.warpPerspective(
        image,
        H_dst_to_src,
        (w_in, h_in),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    dh, dw = depth.shape[:2]
    sx_d = dw / float(w_in)
    sy_d = dh / float(h_in)
    S_d = np.diag([sx_d, sy_d, 1.0])
    S_d_inv = np.diag([1.0 / max(sx_d, 1e-6), 1.0 / max(sy_d, 1e-6), 1.0])
    H_d = S_d @ H_dst_to_src @ S_d_inv

    depth_w = cv2.warpPerspective(
        depth.astype(np.float32),
        H_d,
        (dw, dh),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    conf_w = cv2.warpPerspective(
        conf.astype(np.float32),
        H_d,
        (dw, dh),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    # Exact projective Z-foreshortening: Z'_k = Z_k / (R_aug @ [rx', ry', 1]^T)_z
    u_d = (np.arange(dw, dtype=np.float32) / max(sx_d, 1e-6) - cx) / max(fx_d, 1e-4)
    v_d = (np.arange(dh, dtype=np.float32) / max(sy_d, 1e-6) - cy) / max(fy_d, 1e-4)
    qz = (
        float(R[2, 0]) * u_d[None, :]
        + float(R[2, 1]) * v_d[:, None]
        + float(R[2, 2])
    )
    valid_q = (qz > 0.25) & (depth_w > 1e-3)
    depth_out = np.where(valid_q, depth_w / np.maximum(qz, 0.25), 0.0).astype(np.float32)
    conf_out = np.where(valid_q, conf_w, 0.0).astype(np.float32)
    return img_w, depth_out, conf_out, intr_dst


def sample_virtual_rotation_trajectory(
    seq_len: int,
    rng: np.random.Generator,
    *,
    max_cum_yaw_deg: float = 20.0,
    max_step_yaw_deg: float = 9.0,
    max_gait_pitch_roll_deg: float = 2.5,
) -> np.ndarray:
    """Generate a smooth S-frame virtual rotation trajectory ``R_aug`` [S, 3, 3] with ``R_aug[0] = I``.

    Combines a smooth constant/accelerating yaw sweep (bounded inside ``[-max_cum_yaw_deg, +max_cum_yaw_deg]``
    so pixels stay inside the source camera frustum) with quadruped gait pitch/roll oscillations.
    """
    if seq_len <= 1:
        return np.eye(3, dtype=np.float64)[None]

    # Pick a target net yaw sweep across the clip or an oscillating turn-and-return maneuver
    mode = float(rng.random())
    t_norm = np.linspace(0.0, 1.0, seq_len, dtype=np.float64)
    max_net = min(float(max_cum_yaw_deg), float(max_step_yaw_deg) * max(1, seq_len - 1))
    if mode < 0.65:
        # Smooth S-curve or linear fast turn in one direction
        target_yaw = float(rng.uniform(-max_net, max_net))
        if abs(target_yaw) < 3.0:
            target_yaw = math.copysign(min(max_net, 8.0), target_yaw if target_yaw != 0 else 1.0)
        power = float(rng.uniform(0.8, 1.3))
        yaw_deg = target_yaw * (t_norm ** power)
    else:
        # Quadruped look-left-then-right / turn reversal (0 at t=0, peak at mid-clip)
        amp = float(rng.uniform(0.4 * max_cum_yaw_deg, max_cum_yaw_deg)) * (1.0 if rng.random() < 0.5 else -1.0)
        freq = float(rng.uniform(0.5, 1.2))
        yaw_deg = amp * np.sin(math.pi * freq * t_norm)

    # Enforce per-step yaw rate ceiling
    dyaw = np.clip(np.diff(yaw_deg), -max_step_yaw_deg, max_step_yaw_deg)
    yaw_deg = np.concatenate([[0.0], np.cumsum(dyaw)])
    yaw_deg = np.clip(yaw_deg, -max_cum_yaw_deg, max_cum_yaw_deg)

    # Quadruped trotting pitch/roll oscillation (~1.5-3 Hz at 10 FPS -> period 3-7 frames)
    gait_freq = float(rng.uniform(1.0, 2.5))
    pitch_amp = float(rng.uniform(0.0, max_gait_pitch_roll_deg))
    roll_amp = float(rng.uniform(0.0, max_gait_pitch_roll_deg))
    phase_p = float(rng.uniform(0.0, 2.0 * math.pi))
    phase_r = float(rng.uniform(0.0, 2.0 * math.pi))
    pitch_deg = pitch_amp * (np.sin(2.0 * math.pi * gait_freq * t_norm + phase_p) - math.sin(phase_p))
    roll_deg = roll_amp * (np.sin(2.0 * math.pi * gait_freq * t_norm + phase_r) - math.sin(phase_r))

    rots = np.empty((seq_len, 3, 3), dtype=np.float64)
    rots[0] = np.eye(3, dtype=np.float64)
    for k in range(1, seq_len):
        omega = np.radians([pitch_deg[k], yaw_deg[k], roll_deg[k]])
        rots[k] = _rodrigues_np(omega)
    return rots


def _shard_turn_start_probs(data: Dict[str, Any], window: int = 16) -> Optional[np.ndarray]:
    """Cached per-frame sampling probability emphasizing high-angular-velocity segments."""
    cache_key = f"_turn_probs_w{int(window)}"
    cached = data.get(cache_key)
    if isinstance(cached, np.ndarray):
        return cached
    poses = data.get("pose_c2w_metric")
    if poses is None or len(poses) < 3:
        return None
    p64 = np.asarray(poses, dtype=np.float64)
    rel_R = np.einsum("nji,njk->nik", p64[:-1, :3, :3], p64[1:, :3, :3])
    tr = rel_R[:, 0, 0] + rel_R[:, 1, 1] + rel_R[:, 2, 2]
    drot = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
    # Smooth over a short horizon so start frames land right at/before sharp turns
    k = max(1, min(int(window), len(drot)))
    kernel = np.ones(k, dtype=np.float64) / float(k)
    smoothed = np.convolve(np.pad(drot, (0, k - 1), mode="edge"), kernel, mode="valid")[: len(drot)]
    weights = np.concatenate([smoothed, smoothed[-1:]])
    weights = np.power(np.maximum(weights, 0.25), 2.0)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return None
    probs = (weights / total).astype(np.float64)
    data[cache_key] = probs
    return probs


def _roll_inverse_grid(
    roll_deg: float,
    height: int,
    width: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Aspect-corrected inverse affine matrix for ``F.affine_grid`` (maps out -> in).

    ``F.affine_grid`` operates on normalized ``[-1, 1]`` axes independently; scaling the
    off-diagonal terms by ``H/W`` and ``W/H`` produces a true rigid pixel-space rotation
    even on non-square frames (e.g. 16:9).
    """
    rad = math.radians(roll_deg)
    c, s = math.cos(rad), math.sin(rad)
    hw = float(height) / max(float(width), 1.0)
    wh = float(width) / max(float(height), 1.0)
    return torch.tensor([[c, s * hw, 0.0], [-s * wh, c, 0.0]], dtype=dtype)


def rotate_clip_in_plane(
    x: torch.Tensor,
    roll_deg: float,
    *,
    mode: str = "bilinear",
    rotate_ray_vectors: bool = True,
) -> torch.Tensor:
    """Rigidly rotate a clip ``[S, C, H, W]`` by ``+roll_deg`` about the image centre.

    When ``C == 5`` (``[R, G, B, rx, ry]``) or ``C == 2`` (``[rx, ry]``) and
    ``rotate_ray_vectors`` is True, the ray vector channels are also rotated by
    ``R2(+roll_deg)`` to match ``rotate_poses_in_plane`` (``R' = R @ R_z(+roll)^T``).
    """
    _, C, H, W = x.shape
    theta = _roll_inverse_grid(roll_deg, H, W, x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode=mode, padding_mode="border", align_corners=False)
    if rotate_ray_vectors and C in (2, 5):
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx = out[:, -2].clone()
        ry = out[:, -1].clone()
        out[:, -2] = c * rx - s * ry
        out[:, -1] = s * rx + c * ry
    return out


def rotate_poses_in_plane(poses: torch.Tensor, roll_deg: float) -> torch.Tensor:
    """Compose a camera roll onto C2W rotations: R' = R @ R_z(+roll).T.

    A pixel rotates as u' = c + R2(theta) (u - c); the camera-frame ray therefore
    transforms as r' = R2(theta) r, which requires R' = R @ R2(theta)^T so that
    R' r' = R r (the world ray) is unchanged.
    """
    rad = math.radians(roll_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = torch.tensor(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=poses.dtype, device=poses.device
    )
    out = poses.clone()
    out[..., :3, :3] = poses[..., :3, :3] @ rot.transpose(-1, -2)
    return out


def reanchor_poses_to_first(poses: torch.Tensor) -> torch.Tensor:
    """Re-anchor a clip's C2W poses into its frame-0 camera coordinate frame.

    Computes ``T'_i = inv(T_0) @ T_i`` so frame 0 is always the identity pose
    (origin ``(0, 0, 0)``, rotation ``I``) while preserving exact relative metric
    translations (metres) and rotations for all subsequent frames.
    """
    if poses.shape[0] == 0:
        return poses
    T0_inv = torch.linalg.inv(poses[0].double()).to(poses.dtype)
    out = T0_inv.unsqueeze(0) @ poses
    out[0] = torch.eye(4, dtype=poses.dtype, device=poses.device)
    return out


class FoldbackSequenceDataset(Dataset):
    """Loads ``.npz`` teacher shards into multi-resolution (RGB + RayMap) clips."""

    def __init__(
        self,
        manifest_path: Union[str, Path],
        seq_len: int = 16,
        target_hw: Tuple[int, int] = (196, 336),
        strides: Sequence[int] = (1, 2, 3, 4),
        is_train: bool = True,
        augment_cfg: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        reanchor_to_first: bool = True,
        deterministic_eval: bool = True,
    ) -> None:
        self.paths = _read_manifest_paths(manifest_path)
        if not self.paths:
            raise ValueError(
                f"Manifest {manifest_path} contains no sequence paths.\n"
                f"  如果只有 1 个 shard，val_manifest 会是空的（这是正常的）。\n"
                f"  处理：再采一段数据后重跑 build_manifest，或让 train_distill 自动回退到训练清单。"
            )
        self.seq_len = int(seq_len)
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))
        self.strides = tuple(int(s) for s in strides)
        self.is_train = bool(is_train)
        self.reanchor_to_first = bool(reanchor_to_first)
        self.deterministic_eval = bool(deterministic_eval)
        self._seed = 0 if seed is None else int(seed)
        self.rng = np.random.default_rng(seed)
        self._worker_seed: Optional[int] = None
        self._worker_rng: Optional[np.random.Generator] = None
        self.aug = {
            "co_jitter_prob": 0.3,
            "color_jitter_prob": 0.9,
            "motion_blur_prob": 0.25,
            "motion_blur_kernel_range": (5, 11),
            "inplane_roll_deg": 5.0,
            "pure_rot_prob": 0.0,
            "virtual_rot_aug_prob": 0.0,
            "hard_turn_prob": 0.0,
            "max_cum_yaw_deg": 20.0,
            "max_step_yaw_deg": 9.0,
            "max_gait_pitch_roll_deg": 2.5,
            "pure_rot_zoom_range": (1.12, 1.28),
            **(augment_cfg or {}),
        }
        self._check_target_hw()

    # ------------------------------------------------------------------ helpers
    def _check_target_hw(self) -> None:
        h, w = self.target_hw
        if h % PATCH_SIZE or w % PATCH_SIZE:
            raise ValueError(f"target_hw {self.target_hw} must be divisible by {PATCH_SIZE}")
        if h % 4 or w % 4:
            raise ValueError(f"target_hw {self.target_hw} must be divisible by 4")

    def set_curriculum(self, seq_len: int, target_hw: Tuple[int, int]) -> None:
        """Progressive curriculum hook used by ``scripts/train/train_distill.py``."""
        self.seq_len = int(seq_len)
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))
        self._check_target_hw()

    def __len__(self) -> int:
        return len(self.paths)

    def _get_rng(self) -> np.random.Generator:
        """Per-worker RNG seeded by DataLoader (parent RNG is shared across forks)."""
        info = get_worker_info()
        if info is None:
            return self.rng
        seed = int(info.seed) % (2**63)
        if self._worker_seed != seed or self._worker_rng is None:
            self._worker_seed = seed
            self._worker_rng = np.random.default_rng(seed)
        return self._worker_rng

    # ------------------------------------------------------------------ augment
    def _photometric(self, img: np.ndarray, gain: float, bias: float) -> np.ndarray:
        out = img.astype(np.float32) * gain + bias
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    # ------------------------------------------------------------------ loading
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        data = _load_shard_cached(self.paths[index])
        if "images" not in data:
            raise ValueError(
                f"{self.paths[index]} 不是训练 shard（缺 images / depth / intrinsics）。\n"
                f"  这是轨迹文件（stitch_trajectories.py / plot_*.py 的输出），不能训练。\n"
                f"  处理：python scripts/dataset/build_manifest.py --npz-dir data/processed"
                f"（会自动跳过这类文件）"
            )
        images = data["images"]
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
        poses = np.asarray(data["pose_c2w_metric"], dtype=np.float32)
        # Keep depth/conf/teacher as stored (float16) and cast only the sampled frames
        # below: casting the whole shard copied ~120–180 MB per __getitem__ call.
        depth = data["depth_metric"]
        conf = data["depth_conf"]
        # teacher_special may be absent when shards were converted from a LingBot-Map 2.0
        # run (which does not expose the 2048-d aggregator tokens). The token-distillation
        # term is then skipped automatically by CompositeVOLoss.
        teacher = data.get("teacher_special")
        scale_valid = bool(np.asarray(data.get("scale_valid", True)).reshape(-1)[0])

        total = int(images.shape[0])
        R_augs: Optional[np.ndarray] = None
        rot_zoom = 1.0
        clip_poses: Optional[np.ndarray] = None

        if not self.is_train and self.deterministic_eval:
            # Deterministic fixed-stride clip per validation shard so val_loss is
            # low-variance and strictly comparable across checkpoints.
            eval_rng = np.random.default_rng((self._seed + 10007 * int(index)) % (2**63))
            start = max(0, (total - self.seq_len) // 2)
            idxs = foldback_sample_indices(
                total, self.seq_len, strides=(1,), start=start, rng=eval_rng
            )
            rng = eval_rng
        else:
            rng = self._get_rng()
            pure_p = float(self.aug.get("pure_rot_prob", 0.0)) if self.is_train else 0.0
            virt_p = float(self.aug.get("virtual_rot_aug_prob", 0.0)) if self.is_train else 0.0
            hard_p = float(self.aug.get("hard_turn_prob", 0.0)) if self.is_train else 0.0

            if pure_p > 0.0 and rng.random() < pure_p:
                # 100% projectively exact pure in-place quadruped spin from a single real frame
                fi0 = int(rng.integers(0, total))
                idxs = np.full(self.seq_len, fi0, dtype=np.int64)
                R_augs = sample_virtual_rotation_trajectory(
                    self.seq_len,
                    rng,
                    max_cum_yaw_deg=float(self.aug["max_cum_yaw_deg"]),
                    max_step_yaw_deg=float(self.aug["max_step_yaw_deg"]),
                    max_gait_pitch_roll_deg=float(self.aug["max_gait_pitch_roll_deg"]),
                )
                z_lo, z_hi = self.aug.get("pure_rot_zoom_range", (1.12, 1.28))
                rot_zoom = float(rng.uniform(float(z_lo), float(z_hi)))
                clip_poses = np.tile(np.eye(4, dtype=np.float32), (self.seq_len, 1, 1))
                clip_poses[:, :3, :3] = R_augs.astype(np.float32)
            else:
                start_idx: Optional[int] = None
                if hard_p > 0.0 and rng.random() < hard_p:
                    probs = _shard_turn_start_probs(data, window=self.seq_len)
                    if probs is not None and len(probs) == total:
                        start_idx = int(rng.choice(total, p=probs))
                idxs = foldback_sample_indices(
                    total, self.seq_len, self.strides, start=start_idx, rng=rng
                )
                if virt_p > 0.0 and rng.random() < virt_p:
                    R_augs = sample_virtual_rotation_trajectory(
                        self.seq_len,
                        rng,
                        max_cum_yaw_deg=0.75 * float(self.aug["max_cum_yaw_deg"]),
                        max_step_yaw_deg=0.80 * float(self.aug["max_step_yaw_deg"]),
                        max_gait_pitch_roll_deg=float(self.aug["max_gait_pitch_roll_deg"]),
                    )
                    rot_zoom = float(rng.uniform(1.08, 1.20))
                    cp64 = poses[idxs].astype(np.float64).copy()
                    cp64[:, :3, :3] = np.einsum("nij,njk->nik", cp64[:, :3, :3], R_augs)
                    clip_poses = cp64.astype(np.float32)

        if clip_poses is None:
            clip_poses = poses[idxs]

        h_out, w_out = self.target_hw
        src_hw = (int(images.shape[1]), int(images.shape[2]))

        # --- photometric parameters (co-jitter 30% / per-frame 90%) ---
        if self.is_train:
            if rng.random() < self.aug["co_jitter_prob"]:
                gains = np.full(len(idxs), rng.uniform(0.85, 1.15), dtype=np.float32)
                biases = np.full(len(idxs), rng.uniform(-12.0, 12.0), dtype=np.float32)
            else:
                gains = rng.uniform(0.85, 1.15, size=len(idxs)).astype(np.float32)
                biases = rng.uniform(-12.0, 12.0, size=len(idxs)).astype(np.float32)
            roll_deg = (
                float(rng.uniform(-self.aug["inplane_roll_deg"], self.aug["inplane_roll_deg"]))
                if rng.random() < 0.25
                else 0.0
            )
            lo, hi = self.aug["motion_blur_kernel_range"]
            blur_kernel = (
                _motion_blur_kernel(int(rng.integers(lo, hi + 1) | 1), float(rng.uniform(0, 180)))
                if rng.random() < self.aug["motion_blur_prob"]
                else None
            )
            blur_frame = int(rng.integers(0, len(idxs))) if blur_kernel is not None else -1
        else:
            gains = np.ones(len(idxs), dtype=np.float32)
            biases = np.zeros(len(idxs), dtype=np.float32)
            roll_deg = 0.0
            blur_kernel = None
            blur_frame = -1

        rgb_out = np.empty((len(idxs), h_out, w_out, 3), dtype=np.float32)
        intr_out = np.empty((len(idxs), 4), dtype=np.float32)
        depth_out = np.empty((len(idxs), h_out // 4, w_out // 4), dtype=np.float32)
        conf_out = np.empty((len(idxs), h_out // 4, w_out // 4), dtype=np.float32)

        for k, fi in enumerate(idxs):
            img = images[fi]
            if self.is_train and rng.random() < self.aug["color_jitter_prob"]:
                img = self._photometric(img, float(gains[k]), float(biases[k]))
            if k == blur_frame and blur_kernel is not None:
                img = cv2.filter2D(img, -1, blur_kernel)

            if R_augs is not None:
                img, d_k, c_k, intr_k = warp_frame_pure_rotation_np(
                    img,
                    depth[fi],
                    conf[fi],
                    tuple(intrinsics[fi]),
                    R_augs[k],
                    zoom=rot_zoom,
                )
            else:
                d_k = depth[fi]
                c_k = conf[fi]
                intr_k = tuple(intrinsics[fi])

            cropped, new_intr = resize_crop_with_intrinsics(img, intr_k, (h_out, w_out))
            rgb_out[k] = cropped.astype(np.float32) / 255.0
            intr_out[k] = np.asarray(new_intr, dtype=np.float32)

            depth_out[k] = _resize_crop_depth(d_k, src_hw, (h_out, w_out))
            conf_out[k] = _resize_crop_depth(c_k, src_hw, (h_out, w_out))

        rgb_t = torch.from_numpy(rgb_out).permute(0, 3, 1, 2).contiguous()  # [S,3,H,W]
        rgb_t = (rgb_t - torch.from_numpy(IMAGENET_MEAN)) / torch.from_numpy(IMAGENET_STD)
        intr_t = torch.from_numpy(intr_out)
        ray = build_ray_map(h_out, w_out, intr_t, dtype=torch.float32)  # [S,2,H,W]
        images_5ch = torch.cat([rgb_t, ray], dim=1)
        pose_t = torch.from_numpy(np.asarray(clip_poses, dtype=np.float32))

        depth_t = torch.from_numpy(depth_out)
        conf_t = torch.from_numpy(conf_out)

        # doc 03 §3.3-4 requires image, ray map, depth/conf AND GT extrinsic to roll together.
        if roll_deg != 0.0:
            images_5ch = rotate_clip_in_plane(images_5ch, roll_deg)
            depth_t = rotate_clip_in_plane(depth_t.unsqueeze(1), roll_deg, mode="nearest", rotate_ray_vectors=False).squeeze(1)
            conf_t = rotate_clip_in_plane(conf_t.unsqueeze(1), roll_deg, mode="nearest", rotate_ray_vectors=False).squeeze(1)
            pose_t = rotate_poses_in_plane(pose_t, roll_deg)

        # Anchor every clip to its own frame-0 camera frame (origin = 0, rotation = I)
        # so the network learns generalizable relative metric motion rather than
        # memorizing unobservable absolute world map coordinates.
        if self.reanchor_to_first:
            pose_t = reanchor_poses_to_first(pose_t)

        return {
            "images_5ch": images_5ch,
            "pose_c2w_metric": pose_t,
            "depth_metric": depth_t,
            "depth_conf": conf_t,
            **(
                {"teacher_special": torch.from_numpy(np.asarray(teacher[idxs], dtype=np.float32))}
                if teacher is not None
                else {}
            ),
            "scale_valid": torch.tensor(scale_valid),
        }
