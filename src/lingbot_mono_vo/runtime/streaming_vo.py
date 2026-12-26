"""Causal streaming visual odometry on top of the trained GCT-Small-VO network.

Why this module exists
----------------------
The network consumes a *clip* ``[1, S, 5, H, W]`` and emits one 9-D pose per frame
**inside that clip's own coordinate frame**. A real odometer needs something else:

* one pose per frame,
* expressed in a **single continuous world frame** (no per-clip reset),
* computed **causally** (frame *t* may only use frames ``<= t``),
* with bounded memory and latency.

This module bridges the two with an **end-anchored sliding window**::

    frame t arrives
      -> window = [max(0, t-W+1) .. t]
      -> forward  -> local poses T_local[0..k]  (frame s = window start is the origin)
      -> T_world[i] = T_world[s] @ inv(T_local[0]) @ T_local[i-s]

``T_world[s]`` was already emitted when frame ``s`` arrived, so each new pose is
*composed onto* the existing trajectory instead of restarting at the origin. That
is exactly what turns "per-clip pose snapshots" into odometry.

``inv(T_local[0])`` removes whatever arbitrary offset the network learned (the
teacher's world origin), so only relative geometry is used.

Causality notes
---------------
* ``stride=1`` (default): every frame triggers one window that ends at that frame.
  The result for frame *t* is then **independent of future frames** (truncation
  invariant) — this is the strict odometry contract, and it is unit tested.
* ``stride > 1``: amortises compute by emitting ``stride`` frames per forward,
  using a window that still ends at the newest frame. It never looks into the
  future, but the pose of a frame can depend on where the block boundary fell.
  Use it only when throughput matters more than bit-exact reproducibility.

Two engines
-----------
* ``mode="window"`` (default, legacy): re-run the sliding clip above. Simple,
  but costs ``window`` backbone + attention passes per new pose.
* ``mode="incremental"``: cache the cross-frame K/V of earlier frames and run the
  network **once per frame** (``models/incremental.py``). Numerically equivalent to
  a full-clip forward (asserted in ``tests/test_incremental.py``) while being an
  order of magnitude cheaper. Use ``--mode incremental`` in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..geometry.ray_map import build_ray_map, resize_crop_with_intrinsics
from ..geometry.rotation6d import se3_from_t_rot6d
from ..models.incremental import PendingStepKV, commit_step_kv, new_stream_state, stream_step

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


@dataclass
class StreamingConfig:
    """Runtime knobs for :class:`StreamingVO`."""

    window: int = 32
    """Frames per forward in ``mode='window'``. Must stay <= the longest trained ``seq_len``."""

    stride: int = 1
    """Frames emitted per forward (``mode='window'`` only). 1 = strict per-frame causality."""

    hw: Tuple[int, int] = (252, 448)
    """Preprocessing canvas; must be divisible by 14 (patch) and 4 (depth head)."""

    run_depth: bool = False
    """Also decode metric depth for the newest frame (costs a little VRAM/time)."""

    use_bf16: bool = True
    """Autocast to bf16 on CUDA (matches training)."""

    mode: str = "window"
    """``'window'`` = re-run a sliding clip (exact, ~window x compute).

    ``'incremental'`` = KV-cached single-frame steps (same numbers, ~1x compute).
    Incremental needs the model to expose ``cfg`` + ``camera_head`` (GCTSmallVO does).
    """

    max_segment_frames: int = 0
    """Incremental mode only: re-anchor before 3D RoPE runs out (0 = derive from model)."""

    keyframe_gating: bool = False
    """Incremental mode only: freeze KV cache when stationary (translation & rotation below threshold)."""

    keyframe_trans_thresh_m: float = 0.08
    """Minimum translation (metres) from the last committed keyframe to commit a new keyframe."""

    keyframe_rot_thresh_deg: float = 4.0
    """Minimum rotation (degrees) from the last committed keyframe to commit a new keyframe."""

    max_non_keyframe_gap: int = 0
    """Force keyframe commit after N skipped frames (0 = pure motion gating / infinite stationary freeze)."""

    scale_factor: float = 1.0
    """Optional fixed per-camera metric calibration multiplier s_cal applied to translations."""

    def validate(self) -> None:
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")
        if not (1 <= self.stride <= self.window):
            raise ValueError(
                f"stride must be in [1, window] so one window can cover the pending frames; "
                f"got stride={self.stride}, window={self.window}"
            )
        h, w = self.hw
        if h % 14 or w % 14:
            raise ValueError(f"hw must be divisible by 14 (patch size), got {self.hw}")
        if h % 4 or w % 4:
            raise ValueError(f"hw must be divisible by 4 (depth head stride), got {self.hw}")
        if self.mode not in ("window", "incremental"):
            raise ValueError(f"mode must be 'window' or 'incremental', got {self.mode!r}")


class StreamingVO:
    """Frame-in / pose-out metric odometer.

    Example::

        vo = StreamingVO(model, StreamingConfig(window=32, hw=(252, 448)))
        for t, (rgb, intr) in enumerate(zip(frames, intrinsics)):
            vo.push(rgb, intr)              # emits the pose for frame t
        vo.flush()                          # emits anything still pending
        trajectory = vo.poses               # [N, 4, 4] continuous C2W, metres
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: Optional[StreamingConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.cfg = cfg or StreamingConfig()
        self.cfg.validate()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = (
            torch.bfloat16 if (self.cfg.use_bf16 and self.device.type == "cuda") else torch.float32
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Forget everything (start a new sequence)."""
        self._frames: Dict[int, torch.Tensor] = {}   # global frame id -> [5,H,W]
        self._poses: List[np.ndarray] = []           # emitted world poses, index == frame id
        self._n: int = 0                             # frames pushed so far
        self._last_depth: Optional[np.ndarray] = None
        self._last_intr: Optional[np.ndarray] = None
        self.forwards: int = 0                       # window forwards (perf counter)
        self.segments: int = 1
        self._state = None                           # incremental mode only (GCTSmallVO)
        self._rel_state = None                       # O(1) frame-to-frame state (RelVOE2E)
        self._seg_first: Optional[np.ndarray] = None
        self._seg_origin: Optional[np.ndarray] = None
        self._pending: List[int] = []                # incremental: global ids awaiting processing
        self._last_kf_pose: Optional[np.ndarray] = None
        self._non_kf_gap: int = 0
        self.keyframes_committed: int = 0
        self._last_raw_world: Optional[np.ndarray] = None

    @property
    def effective_scale(self) -> float:
        """Current translation scale multiplier (fixed per-camera calibration ``scale_factor``)."""
        return float(self.cfg.scale_factor)

    @property
    def num_frames(self) -> int:
        return self._n

    @property
    def num_emitted(self) -> int:
        return len(self._poses)

    @property
    def poses(self) -> np.ndarray:
        """Emitted odometry poses ``[E, 4, 4]`` (C2W, metres), frame 0 at identity."""
        if not self._poses:
            return np.zeros((0, 4, 4), dtype=np.float32)
        return np.stack(self._poses).astype(np.float32)

    @property
    def last_depth(self) -> Optional[np.ndarray]:
        """Metric depth ``[h, w]`` of the newest emitted frame, if ``run_depth``."""
        return self._last_depth

    @property
    def last_intrinsics(self) -> Optional[np.ndarray]:
        return self._last_intr

    def pending(self) -> int:
        return self._n - len(self._poses)

    # ------------------------------------------------------------ preprocessing
    def encode_frame(
        self,
        image_rgb: np.ndarray,
        intrinsics: Sequence[float],
    ) -> torch.Tensor:
        """RGB (uint8/float ``[H,W,3]``) + ``(fx,fy,cx,cy)`` -> ``[5,h,w]`` tensor."""
        h, w = self.cfg.hw
        cropped, intr = resize_crop_with_intrinsics(
            np.asarray(image_rgb), tuple(float(v) for v in intrinsics), (h, w)
        )
        arr = cropped.astype(np.float32)
        if cropped.dtype == np.uint8 or float(arr.max(initial=0.0)) > 1.5:
            arr = arr / 255.0
        rgb = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        rgb = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        ray = build_ray_map(h, w, torch.tensor(intr, dtype=torch.float32)[None])[0]
        self._last_intr = np.asarray(intr, dtype=np.float32)
        return torch.cat([rgb, ray], dim=0).contiguous()

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def _run_window(self, start: int, end: int) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        clip = torch.stack([self._frames[i] for i in range(start, end + 1)], dim=0).unsqueeze(0)
        clip = clip.to(self.device, dtype=self.dtype)
        with torch.autocast(
            device_type=self.device.type, enabled=(self.device.type == "cuda"), dtype=self.dtype
        ):
            out = self.model(clip, run_depth=self.cfg.run_depth)
        pose9d = out["pose9d"]
        if not isinstance(pose9d, torch.Tensor):
            raise TypeError("model output 'pose9d' must be a tensor")
        T_local = se3_from_t_rot6d(pose9d[0].float()).cpu().numpy().astype(np.float64)
        depth = out.get("depth")
        conf = out.get("depth_conf")
        depth_np = depth[0, -1].float().cpu().numpy() if isinstance(depth, torch.Tensor) else None
        conf_np = conf[0, -1].float().cpu().numpy() if isinstance(conf, torch.Tensor) else None
        self.forwards += 1
        return T_local, depth_np, conf_np

    def _emit_until(self, end: int) -> int:
        """Run one window ending at ``end`` and append every still-missing pose."""
        start = max(0, end - self.cfg.window + 1)
        if start > len(self._poses):
            raise RuntimeError(
                f"window start {start} is ahead of emitted poses ({len(self._poses)}); "
                f"reduce stride (<= window)"
            )
        T_local, depth, conf = self._run_window(start, end)

        ref = (
            np.asarray(self._poses[start], dtype=np.float64)
            if start < len(self._poses)
            else np.eye(4, dtype=np.float64)
        )
        base_inv = np.linalg.inv(T_local[0])
        emitted = 0
        for i in range(len(self._poses), end + 1):
            T_raw = ref @ base_inv @ T_local[i - start]
            self._append_scaled_world_pose(T_raw)
            emitted += 1

        if depth is not None:
            self._last_depth = depth * self.effective_scale

        # Keep only the frames the next window can still reference.
        keep_from = max(0, end - self.cfg.window + 2)
        for key in [k for k in self._frames if k < keep_from]:
            del self._frames[key]
        return emitted

    # --------------------------------------------------------------------- API
    def push_encoded(self, frame_5ch: torch.Tensor) -> int:
        """Append an already preprocessed ``[5,H,W]`` frame; returns poses emitted."""
        if getattr(self.model, "is_relative_vo", False):
            return self._push_relative_vo(frame_5ch)
        if self.cfg.mode == "incremental":
            return self._push_incremental(frame_5ch)
        t = self._n
        self._frames[t] = frame_5ch.detach().to("cpu", torch.float32).clone()
        self._n += 1
        if (t - len(self._poses) + 1) >= self.cfg.stride:
            return self._emit_until(t)
        return 0

    def push(self, image_rgb: np.ndarray, intrinsics: Sequence[float]) -> int:
        """Append one RGB frame and (maybe) emit new poses; returns how many."""
        return self.push_encoded(self.encode_frame(image_rgb, intrinsics))

    def flush(self) -> int:
        """Emit the frames still pending at the end of a stream."""
        if getattr(self.model, "is_relative_vo", False):
            return 0
        if self.cfg.mode == "incremental":
            if not self._pending:
                return 0
            return self._emit_ids(list(self._pending))
        end = self._n - 1
        if end < len(self._poses):
            return 0
        return self._emit_until(end)

    @torch.no_grad()
    def _push_relative_vo(self, frame_5ch: torch.Tensor) -> int:
        """O(1) anchor-free relative VO streaming step for :class:`RelVOE2E`."""
        if self._rel_state is None:
            self._rel_state = self.model.new_stream_state()  # type: ignore[operator]
        self._n += 1
        is_first = self._rel_state.frames_seen == 0
        defer_commit = bool(self.cfg.keyframe_gating and not is_first)

        x = frame_5ch.unsqueeze(0).to(self.device, dtype=self.dtype)
        with torch.autocast(
            device_type=self.device.type, enabled=(self.device.type == "cuda"), dtype=self.dtype
        ):
            out = self.model.step_stream(  # type: ignore[operator]
                self._rel_state,
                x,
                run_depth=bool(self.cfg.run_depth),
                commit_state=not defer_commit,
            )

        delta_T_t = out["delta_T"]
        assert isinstance(delta_T_t, torch.Tensor)
        delta_T = delta_T_t.float().cpu().numpy().astype(np.float64)

        if self._last_raw_world is None or not self._poses:
            T_raw = np.eye(4, dtype=np.float64)
        else:
            T_raw = self._last_raw_world @ delta_T

        if defer_commit:
            # Preview motion relative to last committed keyframe before advancing state
            s = self.effective_scale
            delta_scaled = delta_T.copy()
            delta_scaled[:3, 3] *= s
            T_candidate = np.asarray(self._poses[-1], dtype=np.float64) @ delta_scaled
            if self._is_keyframe_motion(T_candidate):
                with torch.autocast(
                    device_type=self.device.type,
                    enabled=(self.device.type == "cuda"),
                    dtype=self.dtype,
                ):
                    self.model.step_stream(  # type: ignore[operator]
                        self._rel_state,
                        x,
                        run_depth=False,
                        commit_state=True,
                    )
                T_world = self._append_scaled_world_pose(T_raw)
                self._last_kf_pose = T_world.copy()
                self._non_kf_gap = 0
                self.keyframes_committed += 1
            else:
                # Stationary freeze: hold pose relative to frozen keyframe without drifting state
                T_world = self._append_scaled_world_pose(T_raw)
                self._non_kf_gap += 1
        else:
            T_world = self._append_scaled_world_pose(T_raw)
            self._last_kf_pose = T_world.copy()
            self._non_kf_gap = 0
            self.keyframes_committed += 1

        depth_t = out.get("depth")
        if isinstance(depth_t, torch.Tensor):
            self._last_depth = depth_t.float().cpu().numpy() * self.effective_scale

        self.forwards += 1
        return 1

    def run_frames(
        self,
        frames: Iterable[np.ndarray],
        intrinsics: Union[np.ndarray, Sequence[float]],
        flush: bool = True,
    ) -> np.ndarray:
        """Convenience driver over a whole sequence; returns ``[N,4,4]`` poses."""
        intr_array = np.asarray(intrinsics, dtype=np.float32)
        per_frame = intr_array.ndim == 2
        for index, frame in enumerate(frames):
            self.push(frame, intr_array[index] if per_frame else intr_array)
        if flush:
            self.flush()
        return self.poses

    def relative_motion(self) -> np.ndarray:
        """Frame-to-frame SE(3) increments ``[E-1, 4, 4]`` (useful for drift checks)."""
        poses = self.poses
        if len(poses) < 2:
            return np.zeros((0, 4, 4), dtype=np.float32)
        inv = np.linalg.inv(poses[:-1])
        return np.einsum("nij,njk->nik", inv, poses[1:]).astype(np.float32)

    # ------------------------------------------------- incremental (KV cache)
    def _segment_limit(self) -> int:
        if self.cfg.max_segment_frames > 0:
            return int(self.cfg.max_segment_frames)
        rope_frames = int(getattr(getattr(self.model, "cfg", None), "rope_max_frames", 1024))
        return max(8, rope_frames - 8)

    def _push_incremental(self, frame_5ch: torch.Tensor) -> int:
        if getattr(self.model, "cfg", None) is None:
            raise RuntimeError("mode='incremental' requires a model exposing `.cfg` (GCTSmallVO)")
        t = self._n
        self._frames[t] = frame_5ch.detach().to("cpu", torch.float32).clone()
        self._n += 1
        self._pending.append(t)
        if self._state is None:
            self._state = new_stream_state(self.model)
            self._seg_first = None
            self._seg_origin = None

        anchor = int(self.model.cfg.anchor_frames)
        # Rotate segment cleanly *before* buffering the new anchor batch so
        # frames 0..anchor-1 of the new segment are processed bidirectionally together.
        if self._state.next_frame >= self._segment_limit() and self._state.next_frame >= anchor:
            self._state = new_stream_state(self.model)
            self._seg_first = None
            self._seg_origin = np.asarray(self._poses[-1], dtype=np.float64) if self._poses else None
            self._last_raw_world = self._seg_origin.copy() if self._seg_origin is not None else None
            self.segments += 1
        remaining_anchor = anchor - self._state.next_frame
        if anchor > 1 and remaining_anchor > 0:
            if len(self._pending) < remaining_anchor:
                return 0
            ids = list(self._pending[:remaining_anchor])
        else:
            ids = [self._pending[0]]
        return self._emit_ids(ids)

    def _is_keyframe_motion(self, T_world: np.ndarray) -> bool:
        """Return True if frame moved enough relative to last committed keyframe."""
        if self._last_kf_pose is None:
            return True
        if self.cfg.max_non_keyframe_gap > 0 and self._non_kf_gap >= self.cfg.max_non_keyframe_gap:
            return True
        T_rel = np.linalg.inv(self._last_kf_pose) @ T_world
        trans_m = float(np.linalg.norm(T_rel[:3, 3]))
        trace = float(np.trace(T_rel[:3, :3]))
        rot_deg = float(np.rad2deg(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))))
        return (trans_m >= self.cfg.keyframe_trans_thresh_m) or (
            rot_deg >= self.cfg.keyframe_rot_thresh_deg
        )

    def _append_scaled_world_pose(self, T_raw_world: np.ndarray) -> np.ndarray:
        """Compose translation increment scaled by effective_scale onto emitted trajectory."""
        s = self.effective_scale
        if self._last_raw_world is None or not self._poses:
            T_out = T_raw_world.copy()
            T_out[:3, 3] *= s
        else:
            delta_raw = np.linalg.inv(self._last_raw_world) @ T_raw_world
            delta_scaled = delta_raw.copy()
            delta_scaled[:3, 3] *= s
            T_out = np.asarray(self._poses[-1], dtype=np.float64) @ delta_scaled
        self._last_raw_world = T_raw_world.copy()
        self._poses.append(T_out.astype(np.float32))
        return T_out

    @torch.no_grad()
    def _emit_ids(self, ids: List[int]) -> int:
        anchor = int(self.model.cfg.anchor_frames)
        remaining_anchor = anchor - self._state.next_frame
        if 0 < remaining_anchor < len(ids):
            # A batch must never straddle the anchor boundary: the anchor prefix is
            # bidirectional, everything after it is causal.
            head = self._emit_ids(ids[:remaining_anchor])
            return head + self._emit_ids(ids[remaining_anchor:])
        frames = [self._frames[i] for i in ids]
        limit = self._segment_limit()
        if self._state.next_frame + len(frames) > limit:
            # 3D RoPE / head history ceiling: re-anchor here and keep the trajectory
            # continuous by composing with the last emitted world pose.
            self._state = new_stream_state(self.model)
            self._seg_first = None
            self._seg_origin = np.asarray(self._poses[-1], dtype=np.float64) if self._poses else None
            self._last_raw_world = self._seg_origin.copy() if self._seg_origin is not None else None
            self.segments += 1

        in_anchor_phase = self._state.next_frame < anchor
        defer_commit = bool(self.cfg.keyframe_gating and not in_anchor_phase and len(frames) == 1)
        need_depth = bool(self.cfg.run_depth)

        clip = torch.stack(frames, dim=0).unsqueeze(0).to(self.device, dtype=self.dtype)
        with torch.autocast(
            device_type=self.device.type, enabled=(self.device.type == "cuda"), dtype=self.dtype
        ):
            out = stream_step(
                self.model,
                self._state,
                clip,
                run_depth=need_depth,
                commit_kv=not defer_commit,
            )
        pose9d = out["pose9d"]
        if not isinstance(pose9d, torch.Tensor):
            raise TypeError("model output 'pose9d' must be a tensor")
        local = se3_from_t_rot6d(pose9d[0].float()).cpu().numpy().astype(np.float64)
        if self._seg_first is None:
            self._seg_first = local[0]
        base_inv = np.linalg.inv(self._seg_first)
        origin = self._seg_origin if self._seg_origin is not None else np.eye(4, dtype=np.float64)

        depth = out.get("depth")
        depth_conf = out.get("depth_conf")
        depth_np = depth[0, -1].float().cpu().numpy() if isinstance(depth, torch.Tensor) else None
        conf_np = depth_conf[0, -1].float().cpu().numpy() if isinstance(depth_conf, torch.Tensor) else None

        emitted_worlds: List[np.ndarray] = []
        for T in local:
            T_raw = origin @ base_inv @ T
            emitted_worlds.append(self._append_scaled_world_pose(T_raw))
        self.forwards += 1

        if defer_commit:
            pending_kv = out.get("pending_kv")
            if isinstance(pending_kv, PendingStepKV) and self._is_keyframe_motion(emitted_worlds[-1]):
                commit_step_kv(self.model, self._state, pending_kv)
                self._last_kf_pose = emitted_worlds[-1].copy()
                self._non_kf_gap = 0
                self.keyframes_committed += 1
            else:
                self._non_kf_gap += 1
        else:
            self._last_kf_pose = emitted_worlds[-1].copy()
            self._non_kf_gap = 0
            self.keyframes_committed += len(emitted_worlds)

        if depth_np is not None:
            self._last_depth = depth_np * self.effective_scale

        for i in ids:
            self._pending.remove(i)
        keep_from = min(ids) - 1
        for key in [k for k in self._frames if k < keep_from]:
            del self._frames[key]
        return len(local)
