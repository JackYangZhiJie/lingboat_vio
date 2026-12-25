"""Training preflight: missing/empty manifests and truncated shards are caught early."""

from __future__ import annotations

import importlib.util
import json
import os
import zipfile
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train" / "run" / "train_distill.py"


def _load():
    spec = importlib.util.spec_from_file_location("train_distill", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_shard(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        images=np.zeros((2, 8, 8, 3), np.uint8),
        intrinsics=np.tile(np.array([4.0, 4.0, 4.0, 4.0], np.float32), (2, 1)),
        pose_c2w_metric=np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
        depth_metric=np.ones((2, 2, 2), np.float16),
        depth_conf=np.ones((2, 2, 2), np.float16),
        scale_valid=np.array(True),
    )
    assert zipfile.is_zipfile(path)


def _manifest(path: Path, entries) -> None:
    path.write_text(json.dumps({"sequences": entries}), encoding="utf-8")


def test_sigint_requests_confirmation_and_sigterm_stops_directly() -> None:
    """Ctrl+C 只发起确认请求；SIGTERM（kill PID）直接置优雅退出标志。"""
    td = _load()
    td._STOP_REQUESTED = False
    td._STOP_CONFIRM_REQUESTED = False
    td._request_stop(2, None)  # SIGINT
    assert td._STOP_CONFIRM_REQUESTED is True
    assert td._STOP_REQUESTED is False
    td._STOP_CONFIRM_REQUESTED = False
    td._request_stop(15, None)  # SIGTERM
    assert td._STOP_REQUESTED is True


def test_repeated_stop_signal_never_raises() -> None:
    """重复 Ctrl+C / SIGTERM 不能在 backward 里抛 KeyboardInterrupt（会绕过保存）。"""
    td = _load()
    td._STOP_REQUESTED = False
    td._STOP_CONFIRM_REQUESTED = False
    td._request_stop(2, None)
    td._request_stop(2, None)  # 旧实现会 raise KeyboardInterrupt
    assert td._STOP_CONFIRM_REQUESTED is True
    td._request_stop(15, None)
    assert td._STOP_REQUESTED is True


def test_parse_stop_confirmation_variants() -> None:
    td = _load()
    for text in ("y", "Y", "yes", " YES "):
        assert td.parse_stop_confirmation(text) is True
    for text in ("n", "N", "no", " NO ", ""):
        assert td.parse_stop_confirmation(text) is False
    for text in ("maybe", "1", "yess"):
        assert td.parse_stop_confirmation(text) is None


def test_tee_survives_closed_terminal_oserror() -> None:
    """终端/pty 断开后写 stdout 会抛 OSError(EIO)，不能因此杀掉训练。"""
    import io

    td = _load()

    class BrokenTerminal:
        def write(self, data):
            raise OSError(5, "Input/output error")

        def flush(self):
            raise OSError(5, "Input/output error")

    log = io.StringIO()
    tee = td._Tee(BrokenTerminal(), log)
    assert tee.write("hello\n") == 6
    tee.flush()
    assert log.getvalue() == "hello\n"
    # all streams broken: still must not raise
    td._Tee(BrokenTerminal()).write("x")


def test_repeated_sigint_while_waiting_is_silent(capsys) -> None:
    """Ctrl+C 重复按不应反复刷屏：第一次提示，后续只等待用户输入。"""
    td = _load()
    td._STOP_REQUESTED = False
    td._STOP_CONFIRM_REQUESTED = False
    td._request_stop(2, None)
    assert "收到 Ctrl+C" in capsys.readouterr().out
    td._request_stop(2, None)
    assert capsys.readouterr().out == ""
    assert td._STOP_CONFIRM_REQUESTED is True


def test_confirm_stop_request_accepts_yes_and_rejects_no(monkeypatch) -> None:
    import builtins

    td = _load()
    td._STOP_REQUESTED = False
    td._STOP_CONFIRM_REQUESTED = True
    monkeypatch.setattr(td.sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(builtins, "input", lambda prompt="": "y")
    assert td._confirm_stop_request() is True
    assert td._STOP_REQUESTED is True
    assert td._STOP_CONFIRM_REQUESTED is False

    td2 = _load()
    td2._STOP_REQUESTED = False
    td2._STOP_CONFIRM_REQUESTED = True
    monkeypatch.setattr(td2.sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(builtins, "input", lambda prompt="": "no")
    assert td2._confirm_stop_request() is False
    assert td2._STOP_REQUESTED is False
    assert td2._STOP_CONFIRM_REQUESTED is False


def test_confirm_stop_request_noninteractive_stops_gracefully(monkeypatch) -> None:
    """后台/nohup 没有 stdin 可确认时，显式 SIGINT 直接优雅保存退出，不阻塞。"""
    td = _load()
    td._STOP_REQUESTED = False
    td._STOP_CONFIRM_REQUESTED = True
    monkeypatch.setattr(td.sys, "stdin", type("NotTty", (), {"isatty": lambda self: False})())
    assert td._confirm_stop_request() is True
    assert td._STOP_REQUESTED is True
    assert td._STOP_CONFIRM_REQUESTED is False


def test_oom_chunk_backoff_shrinks_but_keeps_floor() -> None:
    td = _load()
    assert td.oom_chunk_backoff(16) < 16
    assert td.oom_chunk_backoff(16) >= td.OOM_CHUNK_FLOOR
    assert td.oom_chunk_backoff(5) == td.OOM_CHUNK_FLOOR
    assert td.oom_chunk_backoff(td.OOM_CHUNK_FLOOR) == td.OOM_CHUNK_FLOOR


def test_micro_group_helpers_keep_effective_batch() -> None:
    td = _load()
    assert td.micro_group_choices(4) == (1, 2, 4)
    assert td.micro_group_choices(3) == (1, 3)
    assert td.micro_group_choices(0) == (1,)
    assert td.group_down(4, (1, 2, 4)) == 2
    assert td.group_down(1, (1, 2, 4)) == 1
    assert td.group_up(1, (1, 2, 4), cap=4) == 2
    assert td.group_up(2, (1, 2, 4), cap=2) == 2


def test_is_cuda_oom_matches_runtime_messages() -> None:
    td = _load()
    assert td.is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not td.is_cuda_oom(RuntimeError("shape mismatch"))
    assert not td.is_cuda_oom(ValueError("out of memory"))


def test_single_shard_still_yields_a_batch() -> None:
    """1 shard + batch 2: drop_last=True would give ZERO batches (StopIteration)."""
    td = _load()
    assert td.should_drop_last(1, 2) is False
    assert td.should_drop_last(1, 1) is True
    assert td.should_drop_last(2, 2) is True
    assert td.should_drop_last(3, 2) is True


def test_pid_alive_helpers() -> None:
    td = _load()
    assert td._pid_alive(os.getpid()) is True
    assert td._pid_alive(99999999) is False
    assert td._pid_alive(None) is False


def test_curriculum_seq_len_uses_resumed_step() -> None:
    """resume 到任意 step 时应立即使用对应 seq_len，而不是回到 seq_len_start。"""
    td = _load()
    fn = td.curriculum_seq_len
    assert fn(0, 40000, 16, 32) == 16
    assert fn(20000, 40000, 16, 32) == 24
    assert fn(20900, 40000, 16, 32) == 24  # 非 refresh 倍数也要正确
    assert fn(40000, 40000, 16, 32) == 32


def test_adaptive_chunk_scales_with_resolution() -> None:
    """小分辨率桶自动放大 chunk，使每个 chunk 的 token 数（≈峰值显存）恒定。"""
    td = _load()
    fn = td.adaptive_chunk_for_resolution
    assert fn(20, (280, 504), (280, 504), 14) == 20
    assert fn(20, (280, 504), (252, 448), 14) == 25
    assert fn(20, (280, 504), (196, 336), 14) == 43
    assert fn(4, (280, 504), (196, 336), 14) >= 4  # 不降到 4 以下
    # 14GiB 预算下的基础值：16 → 280x504=16 / 252x448=20 / 196x336=34
    assert fn(16, (280, 504), (280, 504), 14) == 16
    assert fn(16, (280, 504), (252, 448), 14) == 20
    assert fn(16, (280, 504), (196, 336), 14) == 34


def test_vram_fraction_cap() -> None:
    td = _load()
    total = 16 * 2**30
    assert td.vram_fraction(14, total) == 14 / 16
    assert td.vram_fraction(0, total) == 1.0
    assert td.vram_fraction(20, total) == 1.0


def test_stage_hardware_overrides_are_per_stage() -> None:
    """stage1 可以单独关梯度检查点，不影响 stage2，也不改动原配置。"""
    td = _load()
    base = {
        "hardware": {
            "use_flex_attention": True,
            "use_compiled_flex_attention": True,
            "use_gradient_checkpoint": True,
            "backbone_frame_chunk_size": 32,
        },
        "curriculum": {
            "stage1": {"use_gradient_checkpoint": False},
            "stage2": {},
        },
    }
    merged1 = td.apply_stage_overrides(base, base["curriculum"]["stage1"])
    assert merged1["hardware"]["use_gradient_checkpoint"] is False
    assert merged1["hardware"]["backbone_frame_chunk_size"] == 32
    assert base["hardware"]["use_gradient_checkpoint"] is True  # 原配置不被修改

    merged2 = td.apply_stage_overrides(base, base["curriculum"]["stage2"])
    assert merged2["hardware"]["use_gradient_checkpoint"] is True


def test_missing_manifest_is_reported(tmp_path: Path) -> None:
    mod = _load()
    problems = mod._check_manifest(tmp_path / "nope.json", "train")
    assert any("不存在" in p for p in problems)


def test_empty_manifest_is_reported(tmp_path: Path) -> None:
    mod = _load()
    manifest = tmp_path / "train_manifest.json"
    _manifest(manifest, [])
    assert any("为空" in p for p in mod._check_manifest(manifest, "train"))


def test_truncated_shard_is_reported(tmp_path: Path) -> None:
    mod = _load()
    bad = tmp_path / "broken.npz"
    bad.write_bytes(b"not a zip")
    manifest = tmp_path / "train_manifest.json"
    _manifest(manifest, [str(bad)])
    problems = mod._check_manifest(manifest, "train")
    assert any("不是完整 npz" in p for p in problems)


def test_valid_manifest_and_shard_pass(tmp_path: Path) -> None:
    mod = _load()
    shard = tmp_path / "ok.npz"
    _write_shard(shard)
    manifest = tmp_path / "train_manifest.json"
    _manifest(manifest, [str(shard)])
    assert mod._check_manifest(manifest, "train") == []


def test_safe_torch_save_is_atomic_and_leaves_no_tmp(tmp_path: Path) -> None:
    import torch

    mod = _load()
    dest = tmp_path / "stage2" / "latest.pt"
    assert mod.safe_torch_save({"step": 123, "val": 1.5}, dest) is True
    assert dest.is_file()
    assert not list(dest.parent.glob("*.tmp*"))
    loaded = torch.load(dest, map_location="cpu", weights_only=False)
    assert loaded["step"] == 123


def test_sync_artifacts_mirrors_atomically_to_sync_dir(tmp_path: Path) -> None:
    mod = _load()
    out_dir = tmp_path / "local"
    sync_dir = tmp_path / "drive"
    out_dir.mkdir()
    (out_dir / "latest.pt").write_bytes(b"ckpt-bytes")
    (out_dir / "run_state.json").write_text('{"step": 500}', encoding="utf-8")
    log_file = tmp_path / "stage2.log"
    log_file.write_text("line1\n", encoding="utf-8")

    count = mod.sync_artifacts(
        out_dir, sync_dir, ("latest.pt", "best.pt", "run_state.json"), log_path=log_file
    )
    assert count == 3  # latest.pt, run_state.json, stage2.log (best.pt absent -> skipped)
    assert (sync_dir / "latest.pt").read_bytes() == b"ckpt-bytes"
    assert (sync_dir / "run_state.json").read_text(encoding="utf-8") == '{"step": 500}'
    assert (sync_dir / "stage2.log").read_text(encoding="utf-8") == "line1\n"
    assert not list(sync_dir.glob("*.tmp*"))


def test_resolve_amp_dtype_and_scaler_handles_bf16_and_t4_fp16(monkeypatch) -> None:
    import torch

    mod = _load()
    cpu_dtype, cpu_scaler = mod.resolve_amp_dtype_and_scaler(torch.device("cpu"), "bf16")
    assert cpu_dtype == torch.float16
    assert cpu_scaler.is_enabled() is False

    # Simulate BF16-capable CUDA GPU (L4/A100/RTX 5070 Ti)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    bf_dtype, bf_scaler = mod.resolve_amp_dtype_and_scaler(torch.device("cuda"), "bf16")
    assert bf_dtype == torch.bfloat16
    assert bf_scaler.is_enabled() is False

    # Simulate non-BF16 CUDA GPU (Colab T4 sm_75) requesting bf16 -> falls back to fp16 + GradScaler
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    t4_dtype, t4_scaler = mod.resolve_amp_dtype_and_scaler(torch.device("cuda"), "bf16")
    assert t4_dtype == torch.float16
    assert t4_scaler.is_enabled() is True

    # Explicit fp16 on CUDA -> GradScaler enabled
    fp_dtype, fp_scaler = mod.resolve_amp_dtype_and_scaler(torch.device("cuda"), "fp16")
    assert fp_dtype == torch.float16
    assert fp_scaler.is_enabled() is True


def test_oom_chunk_backoff_activates_checkpoint_when_chunk_exceeds_flat_frames() -> None:
    td = _load()
    # A100 chunk=205 with flat_frames=128 (uncheckpointed): first backoff must drop < 128!
    new_chunk = td.oom_chunk_backoff(205, flat_frames=128)
    assert new_chunk < 128
    assert new_chunk >= td.OOM_CHUNK_FLOOR


def test_resume_sampler_epoch_advances_with_start_step() -> None:
    td = _load()
    assert td.resume_sampler_epoch(0, 1000) == 0
    assert td.resume_sampler_epoch(9062, 1000) == 9
    assert td.resume_sampler_epoch(20000, 1000) == 20


def test_model_skips_distill_proj_and_loss_gates_zero_lambda() -> None:
    import torch
    from lingbot_mono_vo.data.dataset import _SHARD_CACHE, clear_shard_cache
    from lingbot_mono_vo.losses.vo_loss import CompositeVOLoss, VOLossConfig
    from lingbot_mono_vo.models.gct_small_vo import GCTSmallVO, GCTSmallVOConfig

    cfg = GCTSmallVOConfig(
        embed_dim=64,
        num_heads=4,
        depth=2,
        selected_idx=[0, 1],
        gca_grid_hw=(4, 6),
        camera_trunk_depth=1,
        rope_fhw_dim=(4, 6, 6),
    )
    model = GCTSmallVO(cfg)
    model.train()
    x = torch.randn(1, 4, 5, 56, 84)
    out_off = model(x, run_depth=False, run_distill=False)
    assert "student_special_proj" not in out_off
    out_on = model(x, run_depth=False, run_distill=True)
    assert "student_special_proj" in out_on

    # Zero lambda_token_distill must not emit loss_token_distill even if teacher_special exists
    crit = CompositeVOLoss(VOLossConfig(lambda_token_distill=0.0))
    batch = {
        "pose_c2w_metric": torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(1, 4, 1, 1),
        "teacher_special": torch.randn(1, 4, 6, cfg.teacher_dim),
        "scale_valid": torch.tensor([True]),
    }
    losses = crit(out_on, batch)
    assert "loss_token_distill" not in losses

    _SHARD_CACHE["dummy"] = {}
    clear_shard_cache()
    assert len(_SHARD_CACHE) == 0
