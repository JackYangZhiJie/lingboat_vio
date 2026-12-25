"""Downloader filters + GrandTour completeness warning (pure stdlib, no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "download" / "download_datasets.py"


def _load():
    spec = importlib.util.spec_from_file_location("download_datasets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_tartanground_patterns_keep_depth_and_metadata() -> None:
    mod = _load()
    patterns = mod.TARTANGROUND_MODALITY_PATTERNS
    # depth + poses live in these two archives; dropping them forces the teacher path
    assert "*/depth_lcam_front.zip" in patterns
    assert "*/metadata.zip" in patterns
    assert "*/image_lcam_front.zip" in patterns


def test_grandtour_minimal_patterns_keep_images_and_gt() -> None:
    mod = _load()
    patterns = mod.GRANDTOUR_MINIMAL_PATTERNS
    assert "*/images/hdr_front.tar" in patterns
    assert "*/data/cpt7_ie_tc_odometry.tar" in patterns
    assert "*/metadata/tf.yaml" in patterns


def test_warn_incomplete_grandtour_flags_mission_without_images(tmp_path: Path, capsys) -> None:
    mod = _load()
    good = tmp_path / "2024-10-01-11-29-55"
    (good / "images").mkdir(parents=True)
    (good / "images" / "hdr_front.tar").write_bytes(b"x")
    bad = tmp_path / "2024-10-01-11-47-44"
    (bad / "images").mkdir(parents=True)

    mod._warn_incomplete_grandtour(tmp_path)
    out = capsys.readouterr().out
    assert "2024-10-01-11-47-44" in out
    assert "unusable" in out
    assert "2024-10-01-11-29-55" not in out


def test_warn_incomplete_grandtour_is_quiet_when_all_have_images(tmp_path: Path, capsys) -> None:
    mod = _load()
    mission = tmp_path / "m"
    (mission / "images").mkdir(parents=True)
    (mission / "images" / "hdr_front.tar").write_bytes(b"x")
    mod._warn_incomplete_grandtour(tmp_path)
    assert capsys.readouterr().out == ""
