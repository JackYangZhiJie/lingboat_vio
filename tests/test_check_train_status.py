"""Tests for scripts/train/monitor/check_train_status.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "train" / "monitor"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_train_status as cts  # noqa: E402


def _setup_run(
    root: Path,
    *,
    step: int = 12000,
    scale_err: float = 2.4,
    rel_ate: float = 2.1,
    rpe_rot: float = 0.35,
    log_text: str | None = None,
    skipped: int = 0,
    status: str = "running",
    length_ratio: float = 1.0,
    write_metrics: bool = True,
    failed: int = 0,
    sequences: int = 2,
    eval_sha: str | None = None,
) -> Path:
    stage_dir = root / "outputs" / "gct_small_vo_v1" / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "run_state.json").write_text(
        json.dumps({"stage": "stage1", "step": step, "total_steps": 500000, "skipped_steps": skipped, "status": status}),
        encoding="utf-8",
    )
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "train_manifest.json").write_text(json.dumps({"sequences": ["t1.npz"]}), encoding="utf-8")
    (proc_dir / "val_manifest.json").write_text(json.dumps({"sequences": ["v1.npz"]}), encoding="utf-8")
    if log_text is not None:
        log_dir = root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "stage1.log").write_text(log_text, encoding="utf-8")
    if write_metrics:
        bs_dir = root / "outputs" / "odom" / "stage1_val"
        bs_dir.mkdir(parents=True, exist_ok=True)
        summary: dict = {"sequences": sequences, "failed": failed}
        if eval_sha:
            summary["ckpt_sha256_16"] = eval_sha
        if failed < sequences:
            summary["median"] = {
                "scale_error_pct": scale_err,
                "rel_ate_pct": rel_ate,
                "rpe_rot_deg": rpe_rot,
                "rpe_trans_m": 0.02,
            }
        (bs_dir / "batch_summary.json").write_text(
            json.dumps(
                {
                    "summary": summary,
                    "rows": [{"gt_length_m": 100.0, "pred_length_m": 100.0 * length_ratio}],
                }
            ),
            encoding="utf-8",
        )
    return stage_dir


def test_pending_without_metrics(tmp_path: Path) -> None:
    _setup_run(tmp_path, write_metrics=False)
    rep = cts.evaluate_training_status(tmp_path, stage="stage1")
    assert rep["level"] == "PENDING"
    assert rep["label"] == "待评测"


def test_success_with_plateau(tmp_path: Path) -> None:
    lines = [
        "[val] step=10000 loss=0.4000 abs=0.1000 rel=0.1000 depth=0.1000 best=0.4000 (new best)",
        "[val] step=10200 loss=0.4020 abs=0.1000 rel=0.1000 depth=0.1000 best=0.4000",
        "[val] step=10400 loss=0.4010 abs=0.1000 rel=0.1000 depth=0.1000 best=0.4000",
        "[val] step=10600 loss=0.4050 abs=0.1000 rel=0.1000 depth=0.1000 best=0.4000",
        "[val] step=10800 loss=0.4030 abs=0.1000 rel=0.1000 depth=0.1000 best=0.4000",
        "[val] step=11000 loss=0.4040 abs=0.1000 rel=0.1000 depth=0.1000 best=0.4000",
    ]
    _setup_run(tmp_path, step=11000, scale_err=2.1, rel_ate=2.4, rpe_rot=0.31, log_text="\n".join(lines))
    rep = cts.evaluate_training_status(tmp_path, stage="stage1")
    assert rep["level"] == "SUCCESS"
    assert "停止训练" in rep["action"]
    assert cts.main(["--root", str(tmp_path), "--stage", "stage1", "--json"]) == 0


def test_usable_and_minimal_and_fail_levels(tmp_path: Path) -> None:
    r_u = tmp_path / "u"
    _setup_run(r_u, step=12000, scale_err=4.2, rel_ate=4.5, rpe_rot=0.42)
    assert cts.evaluate_training_status(r_u, stage="stage1")["level"] == "USABLE"

    r_m = tmp_path / "m"
    _setup_run(r_m, step=12000, scale_err=12.0, rel_ate=10.0, rpe_rot=1.2)
    assert cts.evaluate_training_status(r_m, stage="stage1")["level"] == "MINIMAL"

    r_f = tmp_path / "f"
    _setup_run(r_f, step=2000, scale_err=45.0, rel_ate=35.0, rpe_rot=5.0, length_ratio=0.3)
    rep_f = cts.evaluate_training_status(r_f, stage="stage1")
    assert rep_f["level"] == "FAIL"
    # Low length_ratio should mark stability FAIL, not false-positive ROLLBACK
    stab = next(c for c in rep_f["checks"] if c["key"] == "stability")
    assert stab["status"] == "FAIL"


def test_distinguishes_current_step_and_best_step(tmp_path: Path, monkeypatch) -> None:
    stage_dir = _setup_run(tmp_path, step=330100, scale_err=2.5, rel_ate=2.2, rpe_rot=0.3)
    (stage_dir / "best.pt").write_bytes(b"fake-best")
    (stage_dir / "step_0330100.pt").write_bytes(b"fake-step")
    monkeypatch.setattr(cts, "_read_ckpt_meta", lambda p: {"exists": True, "path": str(p), "step": 194400, "best_val": 0.25})
    rep = cts.evaluate_training_status(tmp_path, stage="stage1")
    si = rep["step_info"]
    assert si["current_step"] == 330100
    assert si["best_step"] == 194400
    assert si["steps_behind_best"] == 135700
    assert si["latest_step_file"] == "step_0330100.pt"
    assert "330,100" in rep["checks"][0]["value"] and "194,400" in rep["checks"][0]["value"]
    assert any("135,700" in r for r in rep["reasons"])
    # Without log, step-gap plateau fallback recognizes convergence -> SUCCESS
    assert rep["level"] == "SUCCESS"


def test_stale_eval_and_all_failed_and_historical_nan(tmp_path: Path) -> None:
    # 1. Stale report detected via sha256 mismatch
    r_stale = tmp_path / "stale"
    stage_dir = _setup_run(r_stale, eval_sha="0000000000000000")
    (stage_dir / "best.pt").write_bytes(b"different-ckpt-bytes")
    rep_s = cts.evaluate_training_status(r_stale, stage="stage1")
    assert rep_s["eval_stale"] is True
    assert any("过期" in r for r in rep_s["reasons"])

    # 2. All sequences failed in batch_summary -> PENDING (not silent FAIL)
    r_af = tmp_path / "all_fail"
    _setup_run(r_af, failed=2, sequences=2)
    rep_af = cts.evaluate_training_status(r_af, stage="stage1")
    assert rep_af["level"] == "PENDING"
    assert any("失败" in r for r in rep_af["reasons"])

    # 3. Historical NaN in an earlier run segment must NOT trigger ROLLBACK for a clean rerun
    log = "\n".join(
        [
            "[run ] pid=100 stage=stage1",
            "[stage1] step=100/500000 loss=nan abs=nan rel=nan",
            "[run ] pid=200 stage=stage1",
            "[stage1] step=12000/500000 loss=0.3500 abs=0.1000 rel=0.1000",
            "[val] step=12000 loss=0.3800 abs=0.1000 rel=0.1000 depth=0.1000 best=0.3800 (new best)",
        ]
    )
    r_hist = tmp_path / "hist"
    _setup_run(r_hist, step=12000, log_text=log)
    rep_h = cts.evaluate_training_status(r_hist, stage="stage1")
    assert rep_h["log"]["has_nan"] is False
    assert rep_h["log"]["historical_nan"] is True
    assert rep_h["level"] == "USABLE"


def test_rollback_on_latest_nan_or_crash_and_skip_warning(tmp_path: Path) -> None:
    r_nan = tmp_path / "nan"
    _setup_run(r_nan, log_text="[run ] pid=1 stage=stage1\n[stage1] step=12000/500000 loss=nan abs=0.1 rel=0.1\n")
    assert cts.evaluate_training_status(r_nan, stage="stage1")["level"] == "ROLLBACK"

    r_crash = tmp_path / "crash"
    _setup_run(r_crash, status="crashed")
    assert cts.evaluate_training_status(r_crash, stage="stage1")["level"] == "ROLLBACK"

    # Single transient skipped step should warn without forcing ROLLBACK
    r_skip = tmp_path / "skip1"
    _setup_run(r_skip, skipped=1)
    rep_sk = cts.evaluate_training_status(r_skip, stage="stage1")
    assert rep_sk["level"] == "USABLE"
    assert any("skip=1" in r for r in rep_sk["reasons"])
