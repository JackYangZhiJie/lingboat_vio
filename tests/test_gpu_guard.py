"""Tests for the pre-flight GPU guard (no GPU, no nvidia-smi required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ops" / "check" / "gpu_guard.py"


def _load():
    spec = importlib.util.spec_from_file_location("gpu_guard", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


HEALTHY = "NVIDIA GeForce RTX 5070 Ti, 580.178.04, 45, 16303, 512, 210.5, 300.0\n"


def test_healthy_card_passes() -> None:
    mod = _load()
    code, lines = mod.evaluate(0, HEALTHY, "", min_free_gb=8.0, max_temp=85.0)
    assert code == mod.EXIT_OK
    assert any("[ok]" in line for line in lines)


def test_fallen_off_the_bus_is_no_device() -> None:
    mod = _load()
    stderr = (
        "Unable to determine the device handle for GPU0: 0000:01:00.0: Unknown Error\n"
        "No devices were found\n"
    )
    code, lines = mod.evaluate(1, "", stderr, min_free_gb=8.0, max_temp=85.0)
    assert code == mod.EXIT_NO_DEVICE
    assert any("冷启动" in line for line in lines)


def test_empty_output_is_no_device() -> None:
    mod = _load()
    code, _ = mod.evaluate(0, "", "", min_free_gb=8.0, max_temp=85.0)
    assert code == mod.EXIT_NO_DEVICE


def test_hot_card_is_unhealthy() -> None:
    mod = _load()
    hot = "NVIDIA GeForce RTX 5070 Ti, 580.178.04, 92, 16303, 512, 280.0, 300.0\n"
    code, lines = mod.evaluate(0, hot, "", min_free_gb=8.0, max_temp=85.0)
    assert code == mod.EXIT_UNHEALTHY
    assert any("温度" in line for line in lines)


def test_busy_card_is_unhealthy() -> None:
    mod = _load()
    busy = "NVIDIA GeForce RTX 5070 Ti, 580.178.04, 50, 16303, 15000, 200.0, 300.0\n"
    code, lines = mod.evaluate(0, busy, "", min_free_gb=8.0, max_temp=85.0)
    assert code == mod.EXIT_UNHEALTHY
    assert any("显存" in line for line in lines)


def test_na_power_readings_are_tolerated() -> None:
    mod = _load()
    no_power = "NVIDIA GeForce RTX 5070 Ti, 580.178.04, 40, 16303, 100, [N/A], [N/A]\n"
    code, lines = mod.evaluate(0, no_power, "", min_free_gb=8.0, max_temp=85.0)
    assert code == mod.EXIT_OK
    assert any("功耗" in line for line in lines)


def test_main_honours_quiet(monkeypatch, capsys) -> None:
    mod = _load()
    monkeypatch.setattr(mod, "smi_query", lambda: (0, HEALTHY, ""))
    assert mod.main(["--quiet"]) == mod.EXIT_OK
    assert capsys.readouterr().out == ""
