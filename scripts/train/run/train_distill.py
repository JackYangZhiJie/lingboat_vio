#!/usr/bin/env python3
"""Two-stage progressive knowledge distillation trainer for GCT-Small-VO (RTX 5070 Ti 16GB ready).

Supports:
  - Multi-scale random resolution sampling (336x196 / 448x252 / 504x280)
  - Progressive sequence length curriculum (Stage 1: 16->32, Stage 2: 32->128)
  - BF16 mixed precision + Frame-Chunked Gradient Checkpointing + FlexAttention
  - Automatic checkpoint saving and resume
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# The multi-resolution curriculum used to reserve 15.7 GB at 280x504 while only
# ~13 GB was live (allocator fragmentation). Expandable segments keep reserved
# close to allocated so the 14 GiB process cap below is not hit by padding.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from lingbot_mono_vo.data.dataset import (
    FoldbackSequenceDataset,
    ShardStickyBatchSampler,
    clear_shard_cache,
    missing_training_keys,
    read_manifest_paths,
)
from lingbot_mono_vo.losses.relvo_loss import RelVOCompositeLoss, RelVOLossConfig
from lingbot_mono_vo.losses.vo_loss import CompositeVOLoss, VOLossConfig
from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig
from lingbot_mono_vo.models.relvo_e2e import RelVOConfig, RelVOE2E

REPO_ROOT = Path(__file__).resolve().parents[3]
_STATE_PATH: Optional[Path] = None
_LOG_PATH: Optional[Path] = None


class _Tee:
    """Duplicate writes to the original stream and our own log file.

    If the controlling terminal/pty disappears (SSH disconnect or a closed tmux
    session), writing to ``sys.__stdout__`` on Linux raises ``OSError(Errno 5,
    Input/output error)`` rather than ``ValueError``. That used to kill the trainer
    silently even though SIGHUP is ignored. Drop only the dead stream and keep
    writing the log file so training survives terminal/session loss.
    """

    def __init__(self, *streams) -> None:
        self._streams = list(streams)

    def write(self, data: str) -> int:
        for i, s in enumerate(self._streams):
            if s is None:
                continue
            try:
                s.write(data)
                s.flush()
            except (ValueError, OSError):  # stream closed / pty gone / disk error
                self._streams[i] = None
        return len(data)

    def flush(self) -> None:
        for i, s in enumerate(self._streams):
            if s is None:
                continue
            try:
                s.flush()
            except (ValueError, OSError):
                self._streams[i] = None

    def isatty(self) -> bool:
        return False


def _stdout_target() -> Optional[Path]:
    """Where fd 1 currently points (Linux). None when unknown (e.g. Windows)."""
    try:
        return Path(os.readlink("/proc/self/fd/1")).resolve()
    except OSError:
        return None


def _setup_logging(stage: str, log_file: Optional[Path]) -> Path:
    global _LOG_PATH
    path = log_file if log_file is not None else REPO_ROOT / "logs" / f"{stage}.log"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Shell redirection / `nohup ... > logs/stage1.log` already writes this exact file;
    # adding a tee to the same path would duplicate every line.
    if _stdout_target() == path.resolve():
        _LOG_PATH = path
        print(f"[log ] {path} (shell redirection, no duplicate tee)")
        return path
    handle = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, handle)  # type: ignore[arg-type]
    sys.stderr = _Tee(sys.__stderr__, handle)  # type: ignore[arg-type]
    _LOG_PATH = path
    print(f"[log ] {path} (append)")
    return path


def _check_manifest(manifest: Path, label: str) -> List[str]:
    problems: List[str] = []
    if not manifest.is_file():
        problems.append(f"{label} 清单不存在: {manifest}  -> 先跑 scripts/dataset/convert/build_manifest.py")
        return problems
    try:
        paths = read_manifest_paths(manifest)
    except Exception as exc:  # noqa: BLE001 - surface the manifest error verbatim
        problems.append(f"{label} 清单读取失败: {exc}")
        return problems
    if not paths:
        problems.append(f"{label} 清单为空: {manifest}")
        return problems
    for p in paths:
        pp = Path(p)
        if not pp.is_file():
            problems.append(f"{label} shard 不存在: {p}（路径相对项目根目录）")
        elif not zipfile.is_zipfile(pp):
            problems.append(f"{label} shard 不是完整 npz（转换被中断？）: {p} -> 重新跑转换命令")
        else:
            missing = missing_training_keys(pp)
            if missing:
                problems.append(
                    f"{label} 清单里混进了非训练 npz: {p}（缺 {', '.join(missing)}）"
                    f" -> 轨迹/教师拼接文件不能训练；"
                    f"重跑 python scripts/dataset/convert/build_manifest.py --npz-dir {pp.parent.as_posix()}"
                )
    return problems


def _preflight(train_cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    """Fail loudly before touching CUDA when the run cannot possibly work."""
    problems: List[str] = []
    warnings: List[str] = []
    problems += _check_manifest(Path(train_cfg["data"]["train_manifest"]), "train")
    val_manifest = Path(train_cfg["data"]["val_manifest"])
    if not val_manifest.is_file():
        warnings.append(f"val 清单不存在: {val_manifest} -> 验证会回退到训练清单")
    else:
        try:
            if not read_manifest_paths(val_manifest):
                warnings.append(f"val 清单为空: {val_manifest} -> 验证会回退到训练清单")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"val 清单读取失败: {exc}")

    out_dir = Path(train_cfg["experiment"]["output_dir"]) / args.stage
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        probe = out_dir / ".write_probe"
        probe.touch()
        probe.unlink()
    except OSError as exc:
        problems.append(f"输出目录不可写: {out_dir} ({exc})")

    free_gb = shutil.disk_usage(out_dir).free / 1e9
    if free_gb < 0.5:
        problems.append(f"磁盘剩余仅 {free_gb:.2f} GB（输出目录 {out_dir}）")
    elif free_gb < 2.0:
        warnings.append(f"磁盘剩余 {free_gb:.2f} GB，可能不够存 checkpoint")

    # DataLoader workers each keep one decompressed shard (hundreds of MB) plus
    # pinned batches; a host-RAM kill looks exactly like "训练自己消失了".
    workers = int(train_cfg["hardware"].get("num_workers", 0))
    mem_gb: Optional[float] = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                mem_gb = int(line.split()[1]) / 2**20
                break
    except (OSError, ValueError, IndexError):
        mem_gb = None
    if mem_gb is not None:
        print(
            f"[mem ] 主机可用内存 {mem_gb:.1f}GiB；DataLoader workers={workers}"
            "（每个 worker 缓存 1 个 shard + pinned batch）"
        )
        if mem_gb < 6.0 + 1.2 * workers:
            warnings.append(
                f"主机可用内存 {mem_gb:.1f}GiB 对 num_workers={workers} 偏紧："
                "会被内核 oom-kill（日志无 Traceback）。把 hardware.num_workers 调到 2–4"
            )

    if not torch.cuda.is_available():
        warnings.append("CUDA 不可用 -> 会用 CPU 训练（只能在冒烟配置下跑）")

    for w in warnings:
        print(f"[warn] {w}")
    if problems:
        print("\n=== 启动前检查失败 ===")
        for p in problems:
            print(f"  - {p}")
        print("\n修复后重跑；或先执行 python scripts/dataset/convert/build_manifest.py --npz-dir data/processed")
        raise SystemExit(2)
    print(f"[pre ] 检查通过（shards/manifest/输出目录/磁盘 {free_gb:.1f}GB）")


def _write_state(out_dir: Path, **fields: Any) -> None:
    """Merge ``fields`` into ``run_state.json`` (never wipe step/peak on crash)."""
    global _STATE_PATH
    _STATE_PATH = out_dir / "run_state.json"
    previous: Dict[str, Any] = {}
    try:
        if _STATE_PATH.is_file():
            loaded = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                previous = loaded
    except (OSError, ValueError):
        previous = {}
    payload = {
        **previous,
        "pid": os.getpid(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "stage": fields.pop("stage", previous.get("stage")),
        "log": str(_LOG_PATH) if _LOG_PATH else previous.get("log"),
        **fields,
    }
    try:
        _STATE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _pid_alive(pid: Any) -> bool:
    """True when a process with this pid currently exists (used to spot stale runs).

    On Windows ``os.kill(pid, 0)`` *terminates* the target, so use OpenProcess there.
    """
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return False
    return True


_STOP_REQUESTED = False
_STOP_CONFIRM_REQUESTED = False


def parse_stop_confirmation(text: str) -> Optional[bool]:
    """Parse the interactive Ctrl+C answer; None means unrecognised (ask again)."""
    ans = text.strip().lower()
    if ans in ("y", "yes", "是", "结束", "quit", "q"):
        return True
    if ans in ("", "n", "no", "否", "不", "继续", "continue", "c"):
        return False
    return None


def _confirm_stop_request() -> bool:
    """Handle a pending Ctrl+C confirmation in the main thread (not in a signal handler).

    Called only at safe step boundaries. Returns True when the user confirmed stopping
    (and sets ``_STOP_REQUESTED``). Non-interactive runs (background/nohup, stdin is
    not a tty) cannot answer, so an explicit SIGINT there stops gracefully instead of
    blocking forever.
    """
    global _STOP_CONFIRM_REQUESTED, _STOP_REQUESTED
    if _STOP_REQUESTED:
        _STOP_CONFIRM_REQUESTED = False
        return True
    if not _STOP_CONFIRM_REQUESTED:
        return False
    stdin = sys.stdin
    try:
        interactive = stdin is not None and bool(stdin.isatty())
    except (AttributeError, OSError, ValueError):
        interactive = False
    if interactive and hasattr(os, "tcgetpgrp"):
        try:
            # A background job (&) may still have a tty as stdin; reading it from a
            # non-foreground process group would trigger SIGTTIN. Only prompt when we
            # are the terminal's foreground process group.
            interactive = os.tcgetpgrp(stdin.fileno()) == os.getpgrp()
        except (AttributeError, OSError, ValueError):
            pass
    if not interactive:
        _STOP_CONFIRM_REQUESTED = False
        _STOP_REQUESTED = True
        print(
            "\n[stop] 当前不是交互终端（后台/重定向运行），无法确认；"
            "按收到 Ctrl+C 处理：当前 step 结束后保存 latest.pt 并退出",
            flush=True,
        )
        return True
    while True:
        try:
            answer = input("确认结束训练吗？[yes/y=结束, no/n=继续，默认 no]: ")
        except (EOFError, KeyboardInterrupt):
            _STOP_CONFIRM_REQUESTED = False
            print(
                "\n[stop] 没读到输入：默认继续训练（要结束请再按 Ctrl+C 并输入 y）",
                flush=True,
            )
            return False
        decision = parse_stop_confirmation(answer)
        if decision is None:
            print("请输入 yes/y 或 no/n（直接回车=no 继续）。", flush=True)
            continue
        _STOP_CONFIRM_REQUESTED = False
        if decision:
            _STOP_REQUESTED = True
            print("[stop] 已确认：当前 step 结束后保存 latest.pt 并退出。", flush=True)
        else:
            print("[stop] 已取消停止，继续训练。", flush=True)
        return decision


def _request_stop(signum: int, frame: Any) -> None:
    """Signal handler: Ctrl+C asks for confirmation; SIGTERM stops gracefully.

    Never raises KeyboardInterrupt (raising inside ``backward()`` used to bypass the
    save path). The actual prompt runs in the main training loop at a step boundary;
    hard kills are explicit: ``kill -9``.
    """
    global _STOP_REQUESTED, _STOP_CONFIRM_REQUESTED
    if _STOP_REQUESTED:
        print(
            "\n[stop] 已经在停止中：等当前 step 保存完 latest.pt 即可；"
            "确需立即强退用 kill -9 <pid>（不会保存）",
            flush=True,
        )
        return
    if signum == getattr(signal, "SIGINT", 2):
        if _STOP_CONFIRM_REQUESTED:
            # Repeated Ctrl+C while a confirmation is already pending: stay quiet.
            # The prompt is already on screen; printing again is just noise.
            return
        _STOP_CONFIRM_REQUESTED = True
        print(
            "\n[stop] 收到 Ctrl+C：当前 step 结束后确认（yes/y 结束，no/n 继续）",
            flush=True,
        )
        return
    # SIGTERM / other signals (e.g. `kill PID`, pkill): stop gracefully without prompt.
    _STOP_REQUESTED = True
    print(
        f"\n[stop] 收到信号 {signum}：当前 step 结束后保存 latest.pt 并退出"
        "（强退用 kill -9）",
        flush=True,
    )


def _install_signal_handlers() -> None:
    """SIGHUP -> ignore (survive SSH disconnect); SIGINT/SIGTERM -> graceful stop."""
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            print("[signal] 已忽略 SIGHUP：关闭终端/SSH 断线不会终止训练")
        except (OSError, ValueError, RuntimeError):
            pass
    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _request_stop)
        except (OSError, ValueError, RuntimeError):
            pass
    print(
        "[signal] Ctrl+C：当前 step 结束后询问是否结束（yes/y 结束，no/n 继续）；"
        "SIGTERM：直接保存退出；强退用 kill -9"
    )


def _worker_ignore_sigint(worker_id: int) -> None:
    """DataLoader workers inherit the parent's SIGINT handler.

    Ctrl+C is delivered to the whole process group, so otherwise every worker runs
    ``_request_stop`` too and prints its own "waiting for confirmation" message —
    the user sees one prompt per worker plus the main process. Workers do not need
    to react to Ctrl+C: the main process owns the interactive prompt and controls
    shutdown by tearing down the iterator.
    """
    sig = getattr(signal, "SIGINT", None)
    if sig is None:
        return
    try:
        signal.signal(sig, signal.SIG_IGN)
    except (OSError, ValueError, RuntimeError):
        pass


def _crash_report(exc: BaseException, log_path: Path) -> None:
    print("\n=== 训练异常退出 ===")
    print(f"{type(exc).__name__}: {exc}")
    print(f"[log ] {log_path}")
    if _STATE_PATH is not None and _STATE_PATH.is_file():
        try:
            print(f"[state] {_STATE_PATH.read_text(encoding='utf-8')}")
        except OSError:
            pass
    try:
        res = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=5)
        hits = [
            line
            for line in res.stdout.splitlines()
            if any(k in line for k in ("Xid", "Out of memory", "oom-kill", "Killed process"))
        ]
        if hits:
            print("[dmesg] 内核/GPU 告警（很可能是被杀或掉卡）:")
            for line in hits[-8:]:
                print("   ", line)
    except Exception:  # noqa: BLE001 - dmesg needs权限，拿不到就算了
        pass
    print(
        "常见原因：\n"
        "  1) 被系统/显存杀掉：dmesg 出现 Xid 79 或 oom-kill -> 见 datasets/train/README.md §5.5\n"
        "  2) 显存不足：降 hardware.backbone_frame_chunk_size / curriculum.stage1.seq_len_end\n"
        "  3) 登录会话退出被带走：用 tmux 或 setsid 启动（见 datasets/train/README.md §6）\n"
        "  4) 路径/清单问题：上面的 [pre ] 检查会先报出来"
    )



def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Per-stage hardware overrides: e.g. stage1 can disable gradient checkpointing
# (more VRAM, less recompute) without affecting the long-sequence stage2.
STAGE_HW_KEYS = (
    "use_flex_attention",
    "use_compiled_flex_attention",
    "use_gradient_checkpoint",
    "backbone_frame_chunk_size",
)


def apply_stage_overrides(train_cfg: Dict[str, Any], stage_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-copy ``train_cfg`` and merge the stage's optional hardware keys into it."""
    merged = copy.deepcopy(train_cfg)
    overrides = {k: stage_cfg[k] for k in STAGE_HW_KEYS if k in stage_cfg}
    if overrides:
        merged["hardware"].update(overrides)
        print(f"[override] stage hardware: {overrides}")
    return merged


def adaptive_chunk_for_resolution(
    base_chunk: int,
    reference_hw: tuple[int, int],
    target_hw: tuple[int, int],
    patch_size: int = 14,
) -> int:
    """Scale the checkpoint chunk so tokens-per-chunk stays ~constant across resolutions.

    With gradient checkpointing the peak is one recomputed chunk
    (``chunk_frames * tokens_per_frame``). The reference bucket uses ``base_chunk``;
    smaller buckets get a proportionally larger chunk, so the peak stays close to the
    same ~12 GB across the multi-scale curriculum instead of dropping to ~4 GB.
    """

    def tokens(hw: tuple[int, int]) -> int:
        return max(1, (hw[0] // patch_size) * (hw[1] // patch_size))

    scaled = base_chunk * tokens(reference_hw) / tokens(target_hw)
    return max(4, int(round(scaled)))


def vram_fraction(max_vram_gb: float, total_bytes: int) -> float:
    """Fraction of device memory to cap this process at (1.0 = no cap)."""
    if max_vram_gb <= 0 or total_bytes <= 0:
        return 1.0
    return min(1.0, max_vram_gb * (2**30) / total_bytes)


OOM_CHUNK_FLOOR = 4


def oom_chunk_backoff(chunk: int, floor: int = OOM_CHUNK_FLOOR, flat_frames: Optional[int] = None) -> int:
    """Chunk size after a CUDA OOM: ~30% smaller, never below ``floor``.

    Gradient checkpointing recomputes one chunk during backward, so shrinking
    the chunk lowers the peak almost linearly. When ``flat_frames`` is supplied
    and ``chunk >= flat_frames`` (checkpointing was inactive), back off from
    ``flat_frames`` so the very first retry immediately enables checkpointing.
    """
    base = min(chunk, flat_frames) if (flat_frames is not None and flat_frames > 0) else chunk
    if base <= floor:
        return floor
    backed = max(floor, int(base * 0.7))
    if flat_frames is not None and flat_frames > floor and backed >= flat_frames:
        backed = max(floor, flat_frames - 1)
    return backed


def resume_sampler_epoch(start_step: int, refresh_every: int) -> int:
    """Derive sampler epoch from ``start_step`` so resumed runs do not replay epoch 0."""
    return max(0, int(start_step)) // max(1, int(refresh_every))


def micro_group_choices(grad_accum: int) -> tuple[int, ...]:
    """Batch groupings that keep the effective batch exact (divisors of accum)."""
    if grad_accum <= 0:
        return (1,)
    limits = min(int(grad_accum), 16)
    groups = [g for g in range(1, limits + 1) if grad_accum % g == 0]
    return tuple(groups) or (1,)


def group_down(group: int, allowed: Sequence[int]) -> int:
    """Largest allowed grouping strictly smaller than ``group`` (OOM backoff)."""
    smaller = [g for g in allowed if g < group]
    return max(smaller) if smaller else 1


def group_up(group: int, allowed: Sequence[int], cap: int) -> int:
    """Smallest allowed grouping larger than ``group`` but not above ``cap``."""
    larger = [g for g in allowed if g > group and g <= cap]
    return min(larger) if larger else group


def is_cuda_oom(exc: BaseException) -> bool:
    """True for CUDA out-of-memory errors (including the process-cap message)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "gpu" in text)


def _pid_cmdline(pid: Any) -> str:
    """Command line of ``pid`` when /proc is available (Linux); '' otherwise."""
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, ValueError, TypeError):
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def safe_torch_save(payload: Any, path: Path) -> bool:
    """Atomic ``torch.save`` (write ``.tmp`` then ``os.replace``) that never crashes on disk error."""
    path = Path(path)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return True
    except (OSError, RuntimeError) as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"[warn] checkpoint 保存失败（磁盘满/权限？）: {path} ({exc})")
        return False


def resolve_amp_dtype_and_scaler(
    device: torch.device,
    precision: str = "bf16",
) -> tuple[torch.dtype, torch.amp.GradScaler]:
    """Select AMP dtype and GradScaler cleanly across BF16 (L4/A100/5070Ti) and FP16 (T4) GPUs."""
    prec = str(precision or "bf16").strip().lower()
    if device.type != "cuda":
        return torch.float16, torch.amp.GradScaler("cuda", enabled=False)
    if prec == "bf16":
        bf16_ok = False
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            bf16_ok = False
        if bf16_ok:
            return torch.bfloat16, torch.amp.GradScaler("cuda", enabled=False)
        print("[warn] 当前 GPU 不支持原生 BF16（如 T4 sm_75），自动回退为 FP16 + GradScaler")
        return torch.float16, torch.amp.GradScaler("cuda", enabled=True)
    return torch.float16, torch.amp.GradScaler("cuda", enabled=True)


def sync_file_atomic(src: Path, sync_dir: Optional[Path]) -> bool:
    """Atomically mirror ``src`` into ``sync_dir`` (e.g. Google Drive) via ``.tmp`` + ``os.replace``."""
    if sync_dir is None:
        return False
    src = Path(src)
    if not src.is_file():
        return False
    sync_dir = Path(sync_dir)
    try:
        sync_dir.mkdir(parents=True, exist_ok=True)
        dst = sync_dir / src.name
        if src.resolve() == dst.resolve():
            return True
        tmp_dst = sync_dir / f".{src.name}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
        return True
    except OSError as exc:
        try:
            (sync_dir / f".{src.name}.tmp.{os.getpid()}").unlink(missing_ok=True)
        except OSError:
            pass
        print(f"[warn] 断点同步失败（Drive FUSE 抖动/空间不足？）: {src.name} -> {sync_dir} ({exc})")
        return False


def sync_artifacts(
    out_dir: Path,
    sync_dir: Optional[Path],
    filenames: Sequence[str],
    log_path: Optional[Path] = None,
) -> int:
    """Mirror selected checkpoint/state files (and optional stage log) to ``sync_dir``."""
    if sync_dir is None:
        return 0
    synced = 0
    for name in filenames:
        if sync_file_atomic(out_dir / name, sync_dir):
            synced += 1
    if log_path is not None:
        if sync_file_atomic(log_path, sync_dir):
            synced += 1
    return synced


def should_drop_last(num_samples: int, batch_size: int) -> bool:
    """Drop an incomplete batch only when at least one full batch exists.

    ``drop_last=True`` with 1 shard and ``batch_size=2`` yields ZERO batches; the
    first ``next()`` then dies with StopIteration even though single-shard
    training is documented as supported.
    """
    return int(num_samples) >= max(1, int(batch_size))


def curriculum_seq_len(step: int, total_steps: int, seq_len_start: int, seq_len_end: int) -> int:
    """Sequence length for ``step`` (also used right after a resume at an arbitrary step)."""
    progress = step / max(1, total_steps)
    return int(round(seq_len_start + progress * (seq_len_end - seq_len_start)))


def cosine_warmup_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> float:
    """Linear warmup followed by cosine annealing decay to ``min_lr_ratio``."""
    s = max(1, int(step))
    if warmup_steps > 0 and s <= warmup_steps:
        return float(s) / float(warmup_steps)
    decay_steps = max(1, int(total_steps) - int(warmup_steps))
    progress = min(1.0, max(0.0, float(s - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    ratio = min(1.0, max(0.0, float(min_lr_ratio)))
    return ratio + (1.0 - ratio) * cosine


def build_model_from_yaml(
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    *,
    skip_pretrained_load: bool = False,
) -> torch.nn.Module:
    m = model_cfg["model"]
    arch = str(m.get("name", "gct_small_vo")).strip().lower()
    hw = train_cfg["hardware"]

    if arch == "relvo_e2e":
        bb = m.get("backbone", {}) or {}
        corr = m.get("correlation", {}) or {}
        temp = m.get("temporal", {}) or {}
        dep = m.get("depth_head", {}) or {}
        rel_cfg = RelVOConfig(
            in_chans=int(m.get("in_chans", 5)),
            patch_size=int(bb.get("patch_size", 14)),
            stem_channels=tuple(int(c) for c in corr.get("stem_channels", [48, 96, 128])),  # type: ignore[arg-type]
            corr_dim=int(corr.get("corr_dim", 128)),
            ctx_dim=int(corr.get("ctx_dim", 64)),
            corr_radius_coarse=int(corr.get("radius_coarse", 4)),
            corr_radius_fine=int(corr.get("radius_fine", 2)),
            enable_derotation_refiner=bool(corr.get("enable_derotation_refiner", True)),
            scale_backbone=str(bb.get("scale_backbone", "dinov2")),
            embed_dim=int(bb.get("embed_dim", 384)),
            scale_grid_hw=tuple(int(v) for v in bb.get("scale_grid_hw", [8, 12])),  # type: ignore[arg-type]
            freeze_dino_blocks=int(bb.get("freeze_dino_blocks", 0)),
            motion_dim=int(temp.get("motion_dim", 384)),
            temporal_depth=int(temp.get("depth", 4)),
            temporal_heads=int(temp.get("num_heads", 6)),
            temporal_window=int(temp.get("window", 8)),
            mlp_ratio=float(temp.get("mlp_ratio", 4.0)),
            enable_depth_head=bool(dep.get("enabled", True)),
            depth_features=int(dep.get("features", 64)),
            use_gradient_checkpoint=bool(hw.get("use_gradient_checkpoint", False)),
            backbone_frame_chunk_size=int(hw.get("backbone_frame_chunk_size", 64)),
        )
        return RelVOE2E(
            rel_cfg,
            pretrained_dino_path=bb.get("pretrained_path"),
            skip_pretrained_load=skip_pretrained_load,
        )

    bb = m["backbone"]
    agg = m["aggregator"]
    mem = m["memory"]
    cam = m["camera_head"]
    dep = m["depth_head"]
    dis = m["distill_projector"]
    rope_cfg = agg.get("rope", {}) or {}

    cfg = GCTSmallVOConfig(
        in_chans=m["in_chans"],
        patch_size=bb["patch_size"],
        embed_dim=bb["embed_dim"],
        num_heads=bb["num_heads"],
        depth=agg["depth"],
        mlp_ratio=agg["mlp_ratio"],
        num_special_tokens=agg["num_special_tokens"],
        gca_grid_hw=tuple(bb["gca_grid_hw"]),
        anchor_frames=mem["anchor_frames"],
        local_window=mem["local_window"],
        selected_idx=list(agg["selected_idx"]),
        camera_num_iterations=cam["num_iterations"],
        camera_trunk_depth=cam["trunk_depth"],
        enable_highfreq_bypass=bb["enable_highfreq_bypass"],
        highfreq_channels=bb["highfreq_channels"],
        enable_depth_head=dep["enabled"],
        depth_features=dep["features"],
        enable_distill_projector=dis["enabled"],
        teacher_dim=dis["teacher_dim"],
        use_flex_attention=hw["use_flex_attention"],
        use_gradient_checkpoint=hw["use_gradient_checkpoint"],
        use_compiled_flex_attention=bool(hw.get("use_compiled_flex_attention", False)),
        backbone_frame_chunk_size=hw["backbone_frame_chunk_size"],
        enable_frame_rope=bool(rope_cfg.get("frame_2d", True)),
        enable_video_rope=bool(rope_cfg.get("video_3d", True)),
        rope_fhw_dim=tuple(rope_cfg.get("fhw_dim", [20, 22, 22])),
        rope_max_frames=int(rope_cfg.get("max_frames", 1024)),
    )
    return GCTSmallVO(cfg, pretrained_dino_path=bb.get("pretrained_path"))


def build_loss_from_yaml(
    model_cfg: Dict[str, Any], train_cfg: Dict[str, Any]
) -> torch.nn.Module:
    arch = str(model_cfg["model"].get("name", "gct_small_vo")).strip().lower()
    lcfg = train_cfg["loss"]
    if arch == "relvo_e2e":
        rel_loss_cfg = RelVOLossConfig(
            w_rot=float(lcfg.get("w_rot", 15.0)),
            w_so3_vec=float(lcfg.get("w_so3_vec", 5.0)),
            w_coarse_rot=float(lcfg.get("w_coarse_rot", 5.0)),
            w_trans=float(lcfg.get("w_trans", 1.0)),
            w_trans_dir=float(lcfg.get("w_trans_dir", 0.25)),
            horizons=[int(h) for h in lcfg.get("horizons", [1, 2, 4, 8])],
            horizon_weights=[float(w) for w in lcfg.get("horizon_weights", [1.0, 0.7, 0.5, 0.35])],
            pure_rot_trans_weight=float(lcfg.get("pure_rot_trans_weight", 5.0)),
            pure_rot_thresh_m=float(lcfg.get("pure_rot_thresh_m", 0.015)),
            trans_huber_delta=float(lcfg.get("trans_huber_delta", 0.05)),
            lambda_depth=float(lcfg.get("lambda_depth", 0.4)),
            max_depth_m=float(lcfg.get("max_depth_m", 50.0)),
            use_log_depth=bool(lcfg.get("use_log_depth", True)),
        )
        return RelVOCompositeLoss(rel_loss_cfg)

    loss_cfg = VOLossConfig(
        lambda_abs_pose=lcfg["lambda_abs_pose"],
        lambda_rel_pose=lcfg["lambda_rel_pose"],
        lambda_rel_trans=lcfg["lambda_rel_trans"],
        pure_rot_trans_weight=lcfg["pure_rot_trans_weight"],
        pure_rot_thresh_m=lcfg["pure_rot_thresh_m"],
        lambda_depth=lcfg["lambda_depth"],
        max_depth_m=float(lcfg.get("max_depth_m", 50.0)),
        use_log_depth=bool(lcfg.get("use_log_depth", True)),
        lambda_token_distill=lcfg["lambda_token_distill"],
        local_window=model_cfg["model"]["memory"]["local_window"],
        iter_weights=lcfg["iter_weights"],
    )
    return CompositeVOLoss(loss_cfg)


def resolve_best_val_metric(model_cfg: Dict[str, Any], train_cfg: Dict[str, Any]) -> str:
    """Return validation model-selection criterion ('pose' or 'total').

    Defaults to ``'pose'`` (``loss_abs_pose + loss_rel_pose``) for ``relvo_e2e`` so
    auxiliary training-only depth fluctuations never block ``best.pt`` updates, while
    preserving ``'total'`` for legacy ``gct_small_vo`` configs unless overridden.
    """
    explicit = train_cfg.get("checkpointing", {}).get("best_metric")
    if explicit:
        return str(explicit).strip().lower()
    m_name = str(model_cfg.get("model", {}).get("name", "gct_small_vo")).strip().lower()
    return "pose" if m_name == "relvo_e2e" else "total"


def compute_val_selection_score(metrics: Dict[str, float], best_metric: str) -> float:
    """Compute scalar validation score minimized by ``best.pt``."""
    if (
        best_metric == "pose"
        and "loss_abs_pose" in metrics
        and "loss_rel_pose" in metrics
    ):
        return float(metrics["loss_abs_pose"]) + float(metrics["loss_rel_pose"])
    return float(metrics.get("loss_total", float("inf")))


def resolve_val_hw(
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    res_buckets: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    """Choose deterministic validation resolution matching inference profile."""
    explicit = train_cfg.get("checkpointing", {}).get("val_hw")
    if explicit and len(explicit) == 2:
        return (int(explicit[0]), int(explicit[1]))
    m = model_cfg.get("model", {})
    if str(m.get("name", "gct_small_vo")).strip().lower() == "relvo_e2e":
        profiles = m.get("resolution_profiles") or {}
        def_prof = m.get("default_profile", "balanced")
        if def_prof in profiles and len(profiles[def_prof]) == 2:
            hw = (int(profiles[def_prof][0]), int(profiles[def_prof][1]))
            return hw
        if (252, 448) in res_buckets:
            return (252, 448)
    return tuple(res_buckets[0])


def evaluate(
    model: GCTSmallVO,
    criterion: CompositeVOLoss,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    max_batches: int = 4,
) -> Dict[str, float]:
    """Average the loss terms over a bounded number of validation batches."""
    was_training = model.training
    model.eval()
    totals: Dict[str, float] = {}
    n = 0
    try:
        with torch.no_grad(), torch.amp.autocast(
            "cuda", enabled=(device.type == "cuda"), dtype=dtype
        ):
            for i, batch in enumerate(loader):
                if i >= max_batches:
                    break
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                outputs = model(batch["images_5ch"], run_depth=True, run_distill=False)
                losses = criterion(outputs, batch)
                for k, v in losses.items():
                    totals[k] = totals.get(k, 0.0) + float(v)
                n += 1
    finally:
        # Release the ~1 GiB decompressed validation shard pinned in main-process RAM.
        clear_shard_cache()
        if was_training:
            model.train()
    return {k: v / max(n, 1) for k, v in totals.items()}


def prune_step_checkpoints(out_dir: Path, keep_last_k: int) -> List[Path]:
    """Delete old ``step_XXXXXXX.pt`` files, keeping the newest ``keep_last_k``.

    ``latest.pt`` and ``best.pt`` are never touched.
    """
    if keep_last_k <= 0:
        return []
    files = sorted(out_dir.glob("step_*.pt"), key=lambda p: p.name)
    removed: List[Path] = []
    for path in files[:-keep_last_k]:
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description="Train GCT-Small-VO via LingBot-Map distillation.")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Project root (default: the repo containing this script). All relative "
        "config/data/output paths are resolved from here, so the script can be launched "
        "from any directory.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Tee stdout/stderr into this file (default: <root>/logs/<stage>.log). "
        "Makes the trainer self-logging without shell redirection or nohup.",
    )
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_gct_small.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_distill.yaml"))
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume from.")
    parser.add_argument(
        "--sync-dir",
        type=Path,
        default=None,
        help="Optional persistent mirror directory (e.g. Google Drive) to atomically sync "
        "latest.pt, best.pt, run_state.json, and stage log after every save/stop.",
    )
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="允许同一 stage 已经有进程在跑时再启动一个（默认拒绝：双开会在 16GB 卡上互相 OOM）",
    )
    args = parser.parse_args()

    root = (args.root or REPO_ROOT).resolve()
    if not root.is_dir():
        raise SystemExit(f"[error] --root 不存在: {root}")
    # Config / manifest / output paths in the YAML are relative to the project root.
    # chdir makes the script work no matter where the shell was when it was launched
    # (a very common cause of "started, then died immediately" in background runs).
    if Path.cwd() != root:
        print(f"[cwd ] {Path.cwd()} -> {root}")
        os.chdir(root)

    # Backgrounded / redirected stdout is BLOCK-buffered, so the log appears frozen
    # for thousands of steps. Line-buffer it AND keep our own
    # copy so the run is diagnosable even if the shell redirection was wrong.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    log_path = _setup_logging(args.stage, args.log_file)
    print(f"[run ] pid={os.getpid()} cwd={Path.cwd()} stage={args.stage}")
    _install_signal_handlers()

    try:
        return _train(args)
    except Exception as exc:  # noqa: BLE001 - report, then re-raise
        _crash_report(exc, log_path)
        tb = traceback.format_exc()
        print("[trace] 完整调用栈:\n" + tb)
        if _STATE_PATH is not None:
            try:
                _write_state(
                    _STATE_PATH.parent,
                    stage=args.stage,
                    status="crashed",
                    error=f"{type(exc).__name__}: {exc}",
                    traceback_tail=tb[-4000:],
                )
            except OSError:
                pass
        raise


def _train(args: argparse.Namespace) -> int:
    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)
    stage_cfg = train_cfg["curriculum"][args.stage]
    train_cfg = apply_stage_overrides(train_cfg, stage_cfg)
    stage_cfg = train_cfg["curriculum"][args.stage]
    _preflight(train_cfg, args)

    # Un-compiled FlexAttention materialises the full LxL score matrix; warn before
    # a long-sequence stage silently blows up VRAM on 16 GB cards.
    hw_cfg = train_cfg["hardware"]
    _m = model_cfg["model"]
    if (
        str(_m.get("name", "gct_small_vo")).strip().lower() == "gct_small_vo"
        and hw_cfg.get("use_flex_attention")
        and not hw_cfg.get("use_compiled_flex_attention")
    ):
        tok_per_frame = int(_m["aggregator"]["num_special_tokens"]) + int(
            _m["backbone"]["gca_grid_hw"][0]
        ) * int(_m["backbone"]["gca_grid_hw"][1])
        L = int(stage_cfg["seq_len_end"]) * tok_per_frame
        if int(stage_cfg["seq_len_end"]) >= 64:
            gb = L * L * int(_m["aggregator"]["num_heads"]) * 4 / 1e9
            print(
                f"[warn] flex_attention is NOT torch.compile'd: the unfused path keeps an "
                f"LxL score matrix (L={L} -> ~{gb:.1f} GB per tensor at seq_len={stage_cfg['seq_len_end']}). "
                f"Enable hardware.use_compiled_flex_attention or lower curriculum.{args.stage}.seq_len_end."
            )

    out_dir = Path(train_cfg["experiment"]["output_dir"]) / args.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_state = out_dir / "run_state.json"
    if prev_state.is_file():
        try:
            st = json.loads(prev_state.read_text(encoding="utf-8"))
            prev_pid = st.get("pid")
            alive = _pid_alive(prev_pid)
            print(
                f"[prev] 上次运行记录: step={st.get('step')} status={st.get('status')} "
                f"pid={prev_pid} updated_at={st.get('updated_at')}"
            )
            if st.get("status") in ("running", "started") and not alive:
                print(
                    "[prev] 上次训练没有正常结束（进程已不存在）：看 logs 尾部找 Traceback，"
                    "再查 dmesg 的 Xid/OOM；本次将从 latest.pt 继续"
                )
            elif (
                st.get("status") in ("running", "started")
                and alive
                and not args.allow_concurrent
            ):
                cmdline = _pid_cmdline(prev_pid)
                # Only block when we positively identified another trainer. A
                # recycled pid / unreadable cmdline (Windows) must not lock the
                # user out of restarting after a crash.
                if "train_distill" in cmdline:
                    print(
                        "\n[error] 这个 stage 已经有训练在跑："
                        f"pid={prev_pid} step={st.get('step')} updated_at={st.get('updated_at')}\n"
                        f"        cmdline: {cmdline}\n"
                        "        两个进程抢同一张 16GB 卡会双双 OOM（这也是反复\"自己挂掉\"的常见原因）。\n"
                        "        先确认: pgrep -af train_distill.py\n"
                        "        确认不需要它: kill <pid>；确实要并发: 加 --allow-concurrent"
                    )
                    return 2
                print(
                    f"[warn] run_state 显示 pid={prev_pid} 还在，但无法确认它是训练进程"
                    f"（cmdline={cmdline or '<未知>'}）；继续启动。如确实在跑，另开一个会互相 OOM"
                )
        except (OSError, ValueError):
            pass

    # Write state as early as possible: a crash inside model construction (e.g.
    # the very first CUDA allocation) must still leave a crashed run_state.
    _write_state(
        out_dir,
        stage=args.stage,
        status="starting",
        step=None,
        error=None,
        traceback_tail=None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, scaler = resolve_amp_dtype_and_scaler(device, train_cfg["hardware"].get("precision", "bf16"))
    sync_dir: Optional[Path] = args.sync_dir.expanduser().resolve() if args.sync_dir is not None else None
    if sync_dir is not None:
        try:
            sync_dir.mkdir(parents=True, exist_ok=True)
            print(f"[sync] 断点与日志将原子同步至 {sync_dir}")
        except OSError as exc:
            print(f"[warn] 同步目录不可创建 ({sync_dir}: {exc})，将仅保存至本地 {out_dir}")
            sync_dir = None
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        props = torch.cuda.get_device_properties(0)
        if int(props.major) >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:  # noqa: BLE001
                pass
        print(
            f"[amp ] gpu={props.name} (sm_{props.major}{props.minor}) "
            f"dtype={dtype} grad_scaler={'on' if scaler.is_enabled() else 'off'} "
            f"tf32={'on' if int(props.major) >= 8 else 'off'}"
        )

    vram_cap_bytes: Optional[int] = None
    if device.type == "cuda":
        max_vram_gb = float(hw_cfg.get("max_vram_gb") or 0)
        if max_vram_gb > 0:
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            frac = vram_fraction(max_vram_gb, total_bytes)
            torch.cuda.set_per_process_memory_fraction(frac, 0)
            vram_cap_bytes = int(frac * total_bytes)
            print(
                f"[vram] 进程硬上限 {frac * total_bytes / 2**30:.1f}GiB "
                f"(max_vram_gb={max_vram_gb:g}, fraction={frac:.3f})；超过会直接 OOM，不会继续涨"
            )
            free_bytes, total_now = torch.cuda.mem_get_info(0)
            used_other = total_now - free_bytes
            print(
                f"[vram] 启动时空闲 {free_bytes / 2**30:.1f}GiB / 总 "
                f"{total_now / 2**30:.1f}GiB（其他进程占用 {used_other / 2**30:.1f}GiB）"
            )
            if free_bytes < vram_cap_bytes * 0.98:
                print(
                    "[warn] 启动时空闲显存 < 设定上限：很可能上一个训练/教师进程还没退"
                    "（两个进程抢卡会互相 OOM）。先 `nvidia-smi` / `pgrep -af train_distill.py` 确认；"
                    "本进程仍会自动降档重试，但速度会明显变慢"
                )

    model = build_model_from_yaml(model_cfg, train_cfg).to(device)
    if "freeze_dino_blocks" in stage_cfg and hasattr(model.backbone, "set_frozen_dino_blocks"):
        n_freeze = int(stage_cfg["freeze_dino_blocks"])
        model.backbone.set_frozen_dino_blocks(n_freeze)  # type: ignore[operator]
        print(f"[backbone] Stage {args.stage}: frozen first {n_freeze} DINOv2 blocks")
    criterion = build_loss_from_yaml(model_cfg, train_cfg)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    param_groups = [
        {"params": backbone_params, "lr": stage_cfg["lr_backbone"]},
        {"params": other_params, "lr": stage_cfg["lr_other"]},
    ]
    # Fused AdamW does the whole update in one CUDA kernel (single-GPU equivalent of
    # the fused optimizers used by NeMo/Megatron). Fall back for CPU / unsupported builds.
    try:
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=stage_cfg["weight_decay"],
            fused=(device.type == "cuda"),
        )
    except (TypeError, ValueError, RuntimeError):
        optimizer = torch.optim.AdamW(param_groups, weight_decay=stage_cfg["weight_decay"])

    best_metric = resolve_best_val_metric(model_cfg, train_cfg)
    start_step = 0
    best_val = float("inf")
    latest_ckpt = out_dir / "latest.pt"
    resume_path = args.resume or (latest_ckpt if (train_cfg["checkpointing"]["auto_resume"] and latest_ckpt.exists()) else None)
    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        if "optimizer" in ckpt and args.resume is None:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0))
            saved_metric = str(ckpt.get("best_val_metric") or "total").strip().lower()
            old_best = float(ckpt.get("best_val", float("inf")))
            if saved_metric != best_metric:
                print(
                    f"[resume] best.pt 选模指标由 {saved_metric!r} 升级为 {best_metric!r}："
                    f"重置旧 best_val={old_best:.4f} -> inf（下次验证立即刷新 best.pt）"
                )
                best_val = float("inf")
            else:
                best_val = old_best
            if "scaler" in ckpt and scaler.is_enabled():
                try:
                    scaler.load_state_dict(ckpt["scaler"])
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] 忽略不兼容的 GradScaler 状态: {exc}")
        else:
            # Cross-stage / explicit --resume warm start: never inherit old stage's best_val
            best_val = float("inf")
        print(f"[resume] Loaded {resume_path} (step={start_step}, best_val={best_val:.4f}, metric={best_metric})")

    total_steps = int(stage_cfg["steps"])
    grad_accum = int(stage_cfg["grad_accum_steps"])

    warmup_ratio = float(stage_cfg.get("warmup_ratio", 0.0) or 0.0)
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0
    min_lr_ratio = float(stage_cfg.get("min_lr_ratio", 0.01))
    # Derive base_lrs from stage_cfg (not resumed optimizer state) so cosine decay
    # resumes smoothly at the exact target LR for `start_step`.
    base_lrs = [float(stage_cfg["lr_backbone"]), float(stage_cfg["lr_other"])]

    res_buckets = [tuple(hw) for hw in train_cfg["data"]["train_resolutions"]]
    # 按分辨率桶平衡显存（显存主旋钮是 chunk，不是 batch）。
    adaptive_chunk = bool(train_cfg["data"].get("adaptive_chunk_by_resolution", False))
    adaptive_micro_batch = bool(train_cfg["data"].get("adaptive_micro_batch", True))
    memory_target_ratio = min(
        0.95, max(0.5, float(train_cfg["data"].get("memory_target_ratio", 0.85)))
    )
    base_chunk = int(hw_cfg["backbone_frame_chunk_size"])
    ref_hw = tuple(
        train_cfg["data"].get("chunk_reference_hw")
        or max(res_buckets, key=lambda hw: hw[0] * hw[1])
    )
    patch_size = int(model_cfg["model"].get("backbone", {}).get("patch_size", 14))

    def target_chunk_for(hw: tuple[int, int]) -> int:
        return (
            adaptive_chunk_for_resolution(base_chunk, ref_hw, hw, patch_size)
            if adaptive_chunk
            else base_chunk
        )

    # Per-(resolution, seq_len) memory state. The chunk and the micro-batch
    # grouping are both *learned at runtime*: an OOM shrinks them and records the
    # failed value as a ceiling, so the same mistake is never retried; idle VRAM
    # grows them back (bounded by the configured targets), which is what keeps a
    # 16 GB card from sitting at 6–8 GB on short-sequence / small-resolution buckets.
    chunk_cur: Dict[tuple[tuple[int, int], int], int] = {}
    chunk_ceiling: Dict[tuple[tuple[int, int], int], int] = {}
    group_cur: Dict[tuple[tuple[int, int], int], int] = {}
    group_ceiling: Dict[tuple[tuple[int, int], int], int] = {}
    oom_events = 0

    def set_cur_chunk(hw: tuple[int, int], seq_len: int) -> int:
        target = target_chunk_for(hw)
        key = (hw, int(seq_len))
        ceiling = chunk_ceiling.get(key, target)
        chunk = max(OOM_CHUNK_FLOOR, min(chunk_cur.get(key, target), target, ceiling))
        chunk_cur[key] = chunk
        model.cfg.backbone_frame_chunk_size = chunk  # backbone shares this config object
        return chunk

    if device.type == "cuda":
        groups = micro_group_choices(int(stage_cfg["grad_accum_steps"]))
        print(
            "[vram] 自适应管理：chunk 目标 "
            f"{ {tuple(hw): target_chunk_for(tuple(hw)) for hw in res_buckets} }，"
            f"micro-batch 分组可调 {groups}（有效 batch 不变），"
            f"仅在 step_peak < {memory_target_ratio:.0%}×cap 时增长；OOM 自动回退重试"
        )

    seed = int(train_cfg.get("experiment", {}).get("seed", 42))
    random.seed(seed + start_step)
    torch.manual_seed(seed + start_step)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + start_step)

    refresh_every = int(train_cfg["data"].get("curriculum_refresh_steps", 200))
    run_distill = float(train_cfg["loss"].get("lambda_token_distill", 0.0)) > 0.0

    dataset = FoldbackSequenceDataset(
        manifest_path=train_cfg["data"]["train_manifest"],
        seq_len=stage_cfg["seq_len_start"],
        target_hw=res_buckets[0],
        strides=train_cfg["data"]["foldback_strides"],
        is_train=True,
        augment_cfg=train_cfg["data"].get("augmentation"),
        seed=seed,
    )
    train_batch_size = int(stage_cfg["batch_size"])
    num_workers = int(train_cfg["hardware"]["num_workers"])
    samples_per_shard = int(train_cfg["data"].get("samples_per_shard", 128))
    # Random-shuffle over a compressed shard manifest decompresses a new ~0.5–0.8 GB
    # npz for almost every sample (~seconds each) and leaves the GPU idle. Keep each
    # DataLoader worker on one shard for `samples_per_shard` samples instead; the
    # 1-entry shard cache then hits for ~all samples. Effective batch is unchanged.
    train_sampler = ShardStickyBatchSampler(
        len(dataset),
        train_batch_size,
        num_workers=num_workers,
        samples_per_shard=samples_per_shard,
        shuffle=True,
        seed=seed,
    )
    # Advance sampler epoch on resume so Colab reconnects do not replay epoch 0's shards.
    train_sampler._epoch = resume_sampler_epoch(start_step, refresh_every)
    loader_kwargs: dict[str, Any] = {
        "batch_sampler": train_sampler,
        "num_workers": num_workers,
        "pin_memory": bool(train_cfg["hardware"]["pin_memory"]),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(2, int(train_cfg["data"].get("prefetch_factor", 2)))
        # Ctrl+C goes to the whole process group: keep workers quiet so only the main
        # process shows the single yes/no confirmation prompt.
        loader_kwargs["worker_init_fn"] = _worker_ignore_sigint
    loader = DataLoader(dataset, **loader_kwargs)
    print(
        f"[data] {len(dataset)} train shard(s), batch={train_batch_size}, "
        f"sticky={train_sampler.samples_per_shard} samples/shard, "
        f"workers={num_workers}"
    )

    # --- optional validation loader (fixed shape for comparability) -----------
    # An empty val manifest (only 1 shard collected) must NOT crash training: fall
    # back to the train manifest and say so, because the metrics become optimistic.
    val_every = int(train_cfg["checkpointing"].get("val_every_steps", 0))
    train_manifest = Path(train_cfg["data"]["train_manifest"])
    val_manifest = Path(train_cfg["data"]["val_manifest"])
    val_loader: Optional[DataLoader] = None
    if val_every > 0:
        val_source: Optional[Path] = None
        if val_manifest.is_file():
            try:
                if read_manifest_paths(val_manifest):
                    val_source = val_manifest
            except Exception as exc:  # noqa: BLE001 - report and fall back instead of crashing
                print(f"[warn] 无法读取 {val_manifest}: {exc}")
        if val_source is None:
            fallback = read_manifest_paths(train_manifest) if train_manifest.is_file() else []
            if fallback:
                print(
                    f"[warn] val 集为空（{val_manifest.name} 里没有序列）-> 使用训练清单兼任验证；"
                    f"指标偏乐观，建议至少 2 段数据后重建 manifest"
                )
                val_source = train_manifest
            else:
                val_source = None

        if val_source is not None:
            val_hw = resolve_val_hw(model_cfg, train_cfg, res_buckets)
            val_dataset = FoldbackSequenceDataset(
                manifest_path=val_source,
                seq_len=stage_cfg["seq_len_start"],
                target_hw=val_hw,
                strides=train_cfg["data"]["foldback_strides"],
                is_train=False,
                seed=int(train_cfg.get("experiment", {}).get("seed", 42)),
                deterministic_eval=True,
            )
            val_batches_cfg = max(1, int(train_cfg["checkpointing"].get("val_batches", 16)))
            if len(val_dataset) > val_batches_cfg:
                # Evenly cover all scenes in val_manifest instead of only the first K shards.
                val_indices = sorted(
                    {
                        int(round(i * (len(val_dataset) - 1) / max(1, val_batches_cfg - 1)))
                        for i in range(val_batches_cfg)
                    }
                )
                val_view: Any = Subset(val_dataset, val_indices)
            else:
                val_view = val_dataset
            val_loader = DataLoader(val_view, batch_size=1, shuffle=False, num_workers=0)
            print(
                f"[val] {len(val_view)}/{len(val_dataset)} deterministic sequence(s) "
                f"from {val_source} @ hw={val_hw} metric={best_metric} (every {val_every} steps)"
            )
        else:
            print(f"[val] disabled: 训练/验证清单都没有序列（检查 {train_manifest}）")

    # `auto_resume` + a checkpoint from an old config with fewer steps used to look
    # like "started and exited immediately". Say it loudly instead of exiting silently.
    if start_step >= total_steps:
        print(f"[done] 已训练到 step={start_step} >= 配置 steps={total_steps}，本次没有可训练步。")
        print("       继续训练: 把 configs/train_distill.yaml 的 curriculum.stage1.steps 调大；")
        print("       重新训练: 删除 outputs/.../latest.pt（或改 --train-config / --resume）。")
        _write_state(
            out_dir,
            stage=args.stage,
            step=start_step,
            total_steps=total_steps,
            status="already_done",
        )
        return 0

    _write_state(
        out_dir,
        stage=args.stage,
        step=start_step,
        total_steps=total_steps,
        status="started",
        error=None,
        traceback_tail=None,
    )
    win_lo, win_hi = stage_cfg.get("local_window_range", [8, 8])
    model.train()

    step = start_step
    optimizer.zero_grad(set_to_none=True)

    # NOTE: DataLoader workers hold their own copy of the Dataset, so calling
    # `set_curriculum` on every micro-step has no effect once the workers are
    # spawned. Refresh the curriculum AND the iterator together at a coarse
    # interval so the progressive sequence-length schedule actually takes effect.
    log_every = max(1, int(train_cfg["checkpointing"].get("log_every_steps", 25)))
    # 恢复训练时从任意 step 开始，直接套用该 step 的 curriculum，而不是先跑
    # 最多 refresh_every-1 步的 seq_len_start（否则看起来像显存/吞吐异常）。
    cur_seq_len = curriculum_seq_len(
        start_step, total_steps, int(stage_cfg["seq_len_start"]), int(stage_cfg["seq_len_end"])
    )
    cur_hw = random.choice(res_buckets) if start_step > 0 else res_buckets[0]
    data_wait_seconds = 0.0
    cur_chunk = set_cur_chunk(cur_hw, cur_seq_len)
    group_allowed: tuple[int, ...] = (
        micro_group_choices(grad_accum)
        if (device.type == "cuda" and adaptive_micro_batch)
        else (1,)
    )
    saved_group = int(group_cur.get((cur_hw, cur_seq_len), 1))
    cur_group = max([g for g in group_allowed if g <= max(1, saved_group)], default=1)
    dataset.set_curriculum(cur_seq_len, cur_hw)
    data_iter = iter(loader)
    t_start = time.time()
    step_0 = start_step
    last_oom_step = -10**9
    last_grow_step = start_step
    global_peak_bytes = 0
    floor_oom_streak = 0
    skipped_steps = 0
    nonfinite_steps = 0
    worker_restarts = 0
    grow_every = max(10, int(train_cfg["data"].get("memory_grow_every_steps", 50)))

    def next_train_batch() -> Dict[str, Any]:
        nonlocal data_iter, data_wait_seconds
        t0 = time.perf_counter()
        try:
            try:
                return next(data_iter)
            except StopIteration:
                if len(loader) == 0:
                    raise RuntimeError(
                        "[data] DataLoader 一个 batch 都没有（训练清单为空？）"
                    ) from None
                data_iter = iter(loader)
                return next(data_iter)
        finally:
            data_wait_seconds += time.perf_counter() - t0

    def collate_groups(batches: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if len(batches) == 1:
            return batches[0]
        return {k: torch.cat([b[k] for b in batches], dim=0) for k in batches[0]}

    def build_ckpt_payload() -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_val": best_val,
            "best_val_metric": best_metric,
        }
        if scaler.is_enabled():
            payload["scaler"] = scaler.state_dict()
        return payload

    def save_emergency_ckpt(status: str, error: Optional[str] = None) -> None:
        safe_torch_save(build_ckpt_payload(), latest_ckpt)
        _write_state(
            out_dir,
            stage=args.stage,
            step=step,
            total_steps=total_steps,
            seq_len=cur_seq_len,
            hw=list(cur_hw),
            ckpt_chunk=cur_chunk,
            micro_group=cur_group,
            oom_events=oom_events,
            skipped_steps=skipped_steps,
            status=status,
            error=error,
        )
        sync_artifacts(out_dir, sync_dir, ("latest.pt", "run_state.json"), log_path=_LOG_PATH)

    while step < total_steps:
        if _STOP_REQUESTED:
            break
        if _confirm_stop_request():
            break
        if step % refresh_every == 0 and step != start_step:
            cur_seq_len = curriculum_seq_len(
                step, total_steps, int(stage_cfg["seq_len_start"]), int(stage_cfg["seq_len_end"])
            )
            cur_hw = random.choice(res_buckets)
            cur_chunk = set_cur_chunk(cur_hw, cur_seq_len)
            saved_group = int(group_cur.get((cur_hw, cur_seq_len), 1))
            cur_group = max([g for g in group_allowed if g <= max(1, saved_group)], default=1)
            dataset.set_curriculum(cur_seq_len, cur_hw)
            data_iter = iter(loader)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        accum_loss = 0.0
        losses: Dict[str, Any] = {}
        step_completed = False
        while not step_completed:
            if _STOP_REQUESTED:
                break
            if _confirm_stop_request():
                break
            fwd_calls = max(1, grad_accum // cur_group)
            accum_loss = 0.0
            # Explicit None bounds: on OOM these locals still reference the failed
            # graph, and keeping them alive would make the retry OOM immediately
            # (empty_cache cannot free tensors that are still referenced).
            batch = None
            outputs = None
            loss = None
            try:
                nonfinite_micro = False
                for _ in range(fwd_calls):
                    batch = collate_groups([next_train_batch() for _ in range(cur_group)])
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    local_win = random.randint(win_lo, win_hi)

                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=dtype):
                        outputs = model(
                            batch["images_5ch"],
                            local_window=local_win,
                            run_depth=True,
                            run_distill=run_distill,
                        )
                        losses = criterion(outputs, batch)
                        loss = losses["loss_total"] / fwd_calls

                    if not torch.isfinite(loss):
                        nonfinite_micro = True
                        break

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    accum_loss += float(loss.item())

                if nonfinite_micro:
                    optimizer.zero_grad(set_to_none=True)
                    nonfinite_steps += 1
                    skipped_steps += 1
                    step_completed = True
                    print(
                        f"[warn] step={step} 检测到非有限 loss ({loss})：已跳过本 step（不更新参数，"
                        f"累计 nonfinite={nonfinite_steps}），防止权重被污染为 NaN"
                    )
                    continue

                scale_lr = cosine_warmup_lr_scale(
                    step + 1, total_steps, warmup_steps, min_lr_ratio=min_lr_ratio
                )
                for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = base_lr * scale_lr
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not scaler.is_enabled() and not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    nonfinite_steps += 1
                    skipped_steps += 1
                    step_completed = True
                    print(
                        f"[warn] step={step} 检测到非有限梯度范数 (grad_norm={grad_norm})："
                        f"已跳过本 step（不更新参数，累计 nonfinite={nonfinite_steps}）"
                    )
                    continue
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_completed = True
                floor_oom_streak = 0
            except RuntimeError as exc:
                if not is_cuda_oom(exc):
                    message = str(exc)
                    if "DataLoader worker" in message and "killed" in message.lower():
                        # Host-RAM pressure kills a worker process; the parent sees
                        # a generic RuntimeError and used to die with it.
                        worker_restarts += 1
                        if worker_restarts <= 3:
                            batch = None
                            outputs = None
                            loss = None
                            losses = {}
                            optimizer.zero_grad(set_to_none=True)
                            print(
                                "[warn] DataLoader worker 被系统杀掉（主机内存不足？）→ "
                                f"重建 iterator 重试本 step（{worker_restarts}/3）；"
                                "若反复出现把 hardware.num_workers 降到 2"
                            )
                            data_iter = iter(loader)
                            continue
                    raise
                # Drop the failed graph before touching the allocator again.
                batch = None
                outputs = None
                loss = None
                losses = {}
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                oom_events += 1
                last_oom_step = step
                key = (cur_hw, cur_seq_len)
                target = target_chunk_for(cur_hw)
                chunk_used, group_used = cur_chunk, cur_group
                # Shrink the knob that was most recently grown first: the grouped
                # micro-batch is the risky experiment, so dropping it before the
                # chunk keeps throughput high when a big batch was the problem.
                if group_used > 1:
                    new_group = group_down(group_used, group_allowed)
                    group_ceiling[key] = min(group_ceiling.get(key, new_group), new_group)
                    cur_group = new_group
                    group_cur[key] = new_group
                    print(
                        f"[oom ] step={step} hw={cur_hw} seq={cur_seq_len} "
                        f"micro-group {group_used}->{new_group}，empty_cache 后重试本 step"
                    )
                    continue
                flat_frames = int(stage_cfg["batch_size"]) * group_used * cur_seq_len
                new_chunk = oom_chunk_backoff(chunk_used, flat_frames=flat_frames)
                if new_chunk < chunk_used:
                    chunk_ceiling[key] = min(
                        chunk_ceiling.get(key, chunk_used - 1),
                        min(chunk_used, flat_frames) - 1 if flat_frames > 1 else chunk_used - 1,
                    )
                    cur_chunk = new_chunk
                    chunk_cur[key] = new_chunk
                    model.cfg.backbone_frame_chunk_size = new_chunk
                    print(
                        f"[oom ] step={step} hw={cur_hw} seq={cur_seq_len} "
                        f"chunk {chunk_used}->{new_chunk}（目标 {target}），empty_cache 后重试本 step"
                    )
                    continue
                if floor_oom_streak < 2:
                    # A transient spike (another process, fragmentation) should not
                    # end a 40k-step run: skip this micro-step and keep going. Only
                    # three consecutive floor OOMs mean the config is genuinely
                    # too big for the card.
                    floor_oom_streak += 1
                    skipped_steps += 1
                    step_completed = True
                    print(
                        "[oom ] chunk 与 micro-group 都已到下限仍 OOM："
                        f"跳过本 step（{floor_oom_streak}/2，不更新参数）后继续"
                    )
                    continue
                print(
                    "[oom ] chunk 与 micro-group 都已到下限且连续 3 次 OOM："
                    "保存 latest.pt 后退出（status=oom）。\n"
                    "       处理：把 curriculum.<stage>.seq_len_end 调小，或从 train_resolutions 去掉最大桶；"
                    "重跑同一命令会自动续训。"
                )
                save_emergency_ckpt("oom", f"{type(exc).__name__}: {exc}")
                return 4

        if not step_completed:
            break  # stop requested during the OOM retry loop: save below, step not counted

        step += 1
        if _confirm_stop_request():
            break

        # --- grow back into idle VRAM (never above the hard cap) -----------------
        if device.type == "cuda":
            step_peak = torch.cuda.max_memory_allocated()
            global_peak_bytes = max(global_peak_bytes, step_peak)
            if (
                vram_cap_bytes is not None
                and step - last_oom_step >= grow_every
                and step - last_grow_step >= grow_every
                and step_peak < memory_target_ratio * vram_cap_bytes
            ):
                key = (cur_hw, cur_seq_len)
                target = target_chunk_for(cur_hw)
                flat_frames = int(stage_cfg["batch_size"]) * cur_group * cur_seq_len
                chunk_cap = min(
                    target,
                    chunk_ceiling.get(key, target),
                    max(OOM_CHUNK_FLOOR, flat_frames - 1),
                )
                prev_chunk, prev_group = cur_chunk, cur_group
                if cur_chunk < chunk_cap:
                    cur_chunk = min(chunk_cap, cur_chunk + 2)
                    chunk_cur[key] = cur_chunk
                    model.cfg.backbone_frame_chunk_size = cur_chunk
                elif adaptive_micro_batch:
                    new_group = group_up(
                        cur_group, group_allowed, group_ceiling.get(key, group_allowed[-1])
                    )
                    if new_group > cur_group:
                        cur_group = new_group
                        group_cur[key] = new_group
                if (prev_chunk, prev_group) != (cur_chunk, cur_group):
                    last_grow_step = step
                    print(
                        f"[vram] step={step} step_peak={step_peak / 2**30:.2f}GiB "
                        f"< {memory_target_ratio:.0%}×cap，"
                        f"chunk {prev_chunk}->{cur_chunk} micro-group {prev_group}->{cur_group}"
                        "（有效 batch 不变）"
                    )

        if step % log_every == 0 or step == 1 or step == total_steps:
            elapsed = max(time.time() - t_start, 1e-9)
            sec_per_step = elapsed / max(1, step - step_0)
            remain = max(0, total_steps - step) * sec_per_step
            wait_pct = 100.0 * data_wait_seconds / elapsed
            # gpu_peak = 本进程累计峰值；step_peak = 本 step 峰值（reset 每步）；
            # res = 当前 reserved（nvidia-smi 看到的就是它）。
            if device.type == "cuda":
                step_peak_gb = torch.cuda.max_memory_allocated() / 1e9
                reserved_gb = torch.cuda.memory_reserved() / 1e9
                cap_gb = vram_cap_bytes / 2**30 if vram_cap_bytes else None
                gpu_info = (
                    f" gpu_peak={global_peak_bytes / 1e9:.1f}G"
                    f" step_peak={step_peak_gb:.1f}G res={reserved_gb:.1f}G"
                    + (f" cap={cap_gb:.1f}G" if cap_gb is not None else "")
                )
            else:
                step_peak_gb = None
                gpu_info = ""
            oom_info = f" oom={oom_events}" if oom_events else ""
            skip_info = f" skip={skipped_steps}" if skipped_steps else ""
            nan_info = f" nan={nonfinite_steps}" if nonfinite_steps else ""
            abs_loss = losses.get("loss_abs_pose")
            rel_loss = losses.get("loss_rel_pose")
            rot_deg_val = losses.get("loss_rot_deg")
            rot_deg_str = f" rot={float(rot_deg_val):.2f}deg" if rot_deg_val is not None else ""
            print(
                f"[{args.stage}] step={step}/{total_steps} seq={cur_seq_len} hw={cur_hw} "
                f"ckpt_chunk={cur_chunk} group={cur_group} "
                f"loss={accum_loss:.4f} "
                f"abs={float(abs_loss) if abs_loss is not None else float('nan'):.4f} "
                f"rel={float(rel_loss) if rel_loss is not None else float('nan'):.4f}{rot_deg_str} "
                f"| {sec_per_step:.2f}s/step wait={wait_pct:.0f}% "
                f"eta={remain / 3600:.1f}h{gpu_info}{oom_info}{skip_info}{nan_info}"
            )
            _write_state(
                out_dir,
                stage=args.stage,
                step=step,
                total_steps=total_steps,
                data_wait_pct=round(wait_pct, 1),
                seq_len=cur_seq_len,
                hw=list(cur_hw),
                ckpt_chunk=cur_chunk,
                micro_group=cur_group,
                oom_events=oom_events,
                skipped_steps=skipped_steps,
                nonfinite_steps=nonfinite_steps,
                loss=round(accum_loss, 4),
                gpu_peak_gb=(round(global_peak_bytes / 1e9, 2) if device.type == "cuda" else None),
                gpu_step_peak_gb=(round(step_peak_gb, 2) if step_peak_gb is not None else None),
                gpu_reserved_gb=(
                    round(torch.cuda.memory_reserved() / 1e9, 2)
                    if device.type == "cuda"
                    else None
                ),
                status="running",
                error=None,
                traceback_tail=None,
            )

        # --- validation + best checkpoint --------------------------------
        # Always validate on the final step too: otherwise a stage whose `steps`
        # is not a multiple of `val_every_steps` finishes without ever writing
        # best.pt, and `run_odometry.py --ckpt .../best.pt` has nothing to load.
        is_last_step = step >= total_steps
        if val_loader is not None and (step % val_every == 0 or is_last_step):
            try:
                metrics = evaluate(
                    model,
                    criterion,
                    val_loader,
                    device,
                    dtype,
                    max_batches=int(train_cfg["checkpointing"].get("val_batches", 4)),
                )
            except RuntimeError as exc:
                if not is_cuda_oom(exc):
                    raise
                torch.cuda.empty_cache()
                print(
                    f"[val ] step={step} 验证阶段 OOM，已跳过本次验证（训练继续；"
                    "若反复出现把 checkpointing.val_batches 调小）"
                )
                metrics = None
            if metrics is not None:
                total_cur = metrics.get("loss_total", float("inf"))
                sel_cur = compute_val_selection_score(metrics, best_metric)
                tag = ""
                if sel_cur < best_val:
                    best_val = sel_cur
                    tag = " (new best)"
                    safe_torch_save(
                        {
                            "model": model.state_dict(),
                            "step": step,
                            "best_val": best_val,
                            "best_val_metric": best_metric,
                        },
                        out_dir / "best.pt",
                    )
                    sync_artifacts(out_dir, sync_dir, ("best.pt", "run_state.json"), log_path=_LOG_PATH)
                val_rot_str = (
                    f" rot={metrics['loss_rot_deg']:.2f}deg" if "loss_rot_deg" in metrics else ""
                )
                pose_str = f" pose={sel_cur:.4f}" if best_metric == "pose" else ""
                print(
                    f"[val] step={step} loss={total_cur:.4f}{pose_str} "
                    f"abs={metrics.get('loss_abs_pose', float('nan')):.4f} "
                    f"rel={metrics.get('loss_rel_pose', float('nan')):.4f}{val_rot_str} "
                    f"depth={metrics.get('loss_depth', float('nan')):.4f} "
                    f"best({best_metric})={best_val:.4f}{tag}"
                )

        # --- checkpointing ------------------------------------------------
        if step % int(train_cfg["checkpointing"]["save_every_steps"]) == 0 or step == total_steps:
            payload = build_ckpt_payload()
            safe_torch_save(payload, latest_ckpt)
            safe_torch_save(payload, out_dir / f"step_{step:07d}.pt")
            removed = prune_step_checkpoints(
                out_dir, int(train_cfg["checkpointing"].get("keep_last_k", 0))
            )
            sync_names = ["latest.pt", "run_state.json"]
            if step >= total_steps and not (out_dir / "best.pt").exists():
                # No validation ever ran (val_every_steps<=0 or empty manifests), so
                # `best.pt` would be missing. Emit the final weights under that name
                # so downstream tools (run_odometry.py --ckpt .../best.pt) still work.
                safe_torch_save(
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "best_val": best_val,
                        "best_val_metric": best_metric,
                    },
                    out_dir / "best.pt",
                )
                sync_names.append("best.pt")
                print("[warn] 本阶段没有跑过验证，best.pt = 最后一步权重（未做模型选择）")
            synced = sync_artifacts(out_dir, sync_dir, sync_names, log_path=_LOG_PATH)
            print(
                f"[ckpt] step={step} -> {latest_ckpt}"
                + (f" | pruned {len(removed)} old step file(s)" if removed else "")
                + (f" | synced {synced} file(s) -> {sync_dir}" if synced else "")
            )

    if _STOP_REQUESTED:
        save_emergency_ckpt("interrupted")
        print(
            f"[stop] 已保存 {latest_ckpt} (step={step}, chunk={cur_chunk}, group={cur_group})；"
            "重跑同一条命令会自动续训"
        )
        return 130

    _write_state(
        out_dir,
        stage=args.stage,
        step=step,
        total_steps=total_steps,
        status="finished",
        error=None,
        traceback_tail=None,
    )
    sync_artifacts(out_dir, sync_dir, ("latest.pt", "best.pt", "run_state.json"), log_path=_LOG_PATH)
    print(f"[done] 训练结束 step={step}/{total_steps}，产物在 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
