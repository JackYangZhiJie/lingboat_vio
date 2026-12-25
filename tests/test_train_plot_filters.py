"""``datasets/train/*/plot_odometry.py --only`` selection rules (no plotting)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts" / "dataset" / "validate" / "dataset_train_tools.py"


def _tools():
    spec = importlib.util.spec_from_file_location("dataset_train_tools_filter", TOOLS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def sequences(tmp_path: Path) -> list[Path]:
    rels = [
        "AbandonedCable/Data_diff/P1000",
        "AbandonedSchool/Data_diff/P1000",
        "AbandonedSchool/Data_omni/P1000",
        "AbandonedSchool/Data_diff/P1001",
    ]
    out = []
    for rel in rels:
        path = tmp_path / rel
        path.mkdir(parents=True)
        out.append(path)
    return out


def test_exact_relative_path_selects_one_sequence(tmp_path: Path, sequences: list[Path]) -> None:
    mod = _tools()
    chosen = mod.select_sequences(sequences, tmp_path, ["AbandonedSchool/Data_diff/P1000"])
    assert [p.relative_to(tmp_path).as_posix() for p in chosen] == [
        "AbandonedSchool/Data_diff/P1000"
    ]


def test_absolute_path_and_windows_separators(sequences: list[Path], tmp_path: Path) -> None:
    mod = _tools()
    target = tmp_path / "AbandonedSchool" / "Data_diff" / "P1000"
    absolute = str(target.resolve())
    assert mod.select_sequences(sequences, tmp_path, [absolute]) == [target]
    windows = str(target).replace("/", "\\")
    assert mod.select_sequences(sequences, tmp_path, [windows]) == [target]


def test_output_slug_matches_exactly(sequences: list[Path], tmp_path: Path) -> None:
    mod = _tools()
    chosen = mod.select_sequences(sequences, tmp_path, ["abandonedschool_data_diff_p1000"])
    assert [p.parent.name + "/" + p.name for p in chosen] == ["Data_diff/P1000"]
    assert chosen[0].parent.parent.name == "AbandonedSchool"


def test_scene_and_data_prefix(sequences: list[Path], tmp_path: Path) -> None:
    mod = _tools()
    scene = mod.select_sequences(sequences, tmp_path, ["AbandonedSchool"])
    assert len(scene) == 3
    data = mod.select_sequences(sequences, tmp_path, ["AbandonedSchool/Data_diff"])
    assert len(data) == 2


def test_substring_keeps_old_behaviour(sequences: list[Path], tmp_path: Path) -> None:
    mod = _tools()
    assert len(mod.select_sequences(sequences, tmp_path, ["p1000"])) == 3
    assert len(mod.select_sequences(sequences, tmp_path, ["p1001"])) == 1
    assert len(mod.select_sequences(sequences, tmp_path, ["data_diff"])) == 3


def test_no_filter_keeps_everything(sequences: list[Path], tmp_path: Path) -> None:
    mod = _tools()
    assert len(mod.select_sequences(sequences, tmp_path, None)) == 4
    assert len(mod.select_sequences(sequences, tmp_path, [])) == 4


def test_matches_are_case_insensitive(sequences: list[Path], tmp_path: Path) -> None:
    mod = _tools()
    chosen = mod.select_sequences(sequences, tmp_path, ["ABANDONEDSCHOOL/data_diff/p1000"])
    assert [p.relative_to(tmp_path).as_posix() for p in chosen] == [
        "AbandonedSchool/Data_diff/P1000"
    ]
