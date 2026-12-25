"""manage_shards: status scan, multi-select parsing, dry-run conversion, manifest rebuild."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "convert" / "manage_shards.py"


def _load():
    spec = importlib.util.spec_from_file_location("manage_shards", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_shard(path: Path) -> None:
    np.savez_compressed(
        path,
        images=np.zeros((2, 8, 8, 3), np.uint8),
        intrinsics=np.tile(np.array([4.0, 4.0, 4.0, 4.0], np.float32), (2, 1)),
        pose_c2w_metric=np.tile(np.eye(4, dtype=np.float32), (2, 1, 1)),
        depth_metric=np.ones((2, 2, 2), np.float16),
        depth_conf=np.ones((2, 2, 2), np.float16),
        scale_valid=np.array(True),
    )


def test_parse_selection_forms() -> None:
    mod = _load()
    assert mod.parse_selection("", 5) == []
    assert mod.parse_selection("all", 3) == [1, 2, 3]
    assert mod.parse_selection("1,3,5", 5) == [1, 3, 5]
    assert mod.parse_selection("1 3，3、5", 5) == [1, 3, 5]
    for bad in ("0", "6", "x", "1,,x"):
        try:
            mod.parse_selection(bad, 5)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"{bad!r} should be rejected")


def test_tg_shard_names_include_aliases() -> None:
    mod = _load()
    names = mod.tg_shard_names("AbandonedCable/Data_diff/P1000")
    assert names[0] == "tg_abandonedcable_data_diff_p1000"
    assert "tg_abandonedcable_diff_p1000" in names
    assert "tg_abandonedcable_p1000" in names
    assert "p1000" in names


def test_collect_prefers_train_copy(tmp_path: Path) -> None:
    mod = _load()
    train = tmp_path / "train" / "tartanground" / "SceneA" / "Data_diff" / "P1000"
    train.mkdir(parents=True)
    (train / "metadata.zip").write_bytes(b"PK")
    download = tmp_path / "download" / "tartanground" / "SceneA" / "Data_diff" / "P1000"
    download.mkdir(parents=True)
    (download / "image_lcam_front.zip").write_bytes(b"PK")
    other = tmp_path / "download" / "tartanground" / "SceneB" / "Data_omni" / "P0000"
    other.mkdir(parents=True)
    (other / "metadata.zip").write_bytes(b"PK")

    found = mod.collect_tartanground(tmp_path / "train", tmp_path / "download")
    assert set(found) == {"SceneA/Data_diff/P1000", "SceneB/Data_omni/P0000"}
    assert found["SceneA/Data_diff/P1000"] == train


def test_build_rows_states(tmp_path: Path) -> None:
    mod = _load()
    train = tmp_path / "train"
    download = tmp_path / "download"
    processed = tmp_path / "processed"
    processed.mkdir()

    for rel in ("A/Data_diff/P1000", "B/Data_diff/P0001", "C/Data_diff/P0002"):
        folder = download / "tartanground" / rel
        folder.mkdir(parents=True)
        (folder / "metadata.zip").write_bytes(b"PK")

    ok_path = processed / "tg_a_data_diff_p1000.npz"
    _write_shard(ok_path)
    (processed / "train_manifest.json").write_text(
        json.dumps({"sequences": [ok_path.as_posix()]}), encoding="utf-8"
    )
    stale_path = processed / "tg_b_data_diff_p0001.npz"
    _write_shard(stale_path)
    broken_path = processed / "tg_c_data_diff_p0002.npz"
    np.savez_compressed(broken_path, pose_c2w_metric=np.eye(4)[None])

    rows = {r.key: r for r in mod.build_rows(["tartanground"], train, download, processed)}
    assert rows["A/Data_diff/P1000"].state == mod.OK
    assert rows["B/Data_diff/P0001"].state == mod.STALE
    assert rows["C/Data_diff/P0002"].state == mod.BROKEN


def _layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    train = tmp_path / "train"
    download = tmp_path / "download"
    processed = tmp_path / "processed"
    processed.mkdir()
    seq = download / "tartanground" / "S" / "Data_diff" / "P1000"
    seq.mkdir(parents=True)
    (seq / "metadata.zip").write_bytes(b"PK")
    return train, download, processed


def test_split_parts_are_recognised_as_one_sequence(tmp_path: Path) -> None:
    """After auto-split the base npz is gone; parts must not look like `missing`."""
    mod = _load()
    train = tmp_path / "train"
    download = tmp_path / "download"
    processed = tmp_path / "processed"
    processed.mkdir()
    seq = download / "tartanground" / "S" / "Data_diff" / "P1000"
    seq.mkdir(parents=True)
    (seq / "metadata.zip").write_bytes(b"PK")
    p1 = processed / "tg_s_data_diff_p1000_p1.npz"
    p2 = processed / "tg_s_data_diff_p1000_p2.npz"
    _write_shard(p1)
    _write_shard(p2)

    (processed / "train_manifest.json").write_text(
        json.dumps({"sequences": [p1.as_posix(), p2.as_posix()]}), encoding="utf-8"
    )
    rows = {r.key: r for r in mod.build_rows(["tartanground"], train, download, processed)}
    row = rows["S/Data_diff/P1000"]
    assert row.state == mod.OK
    assert row.n_parts == 2
    assert mod.needs_split(row.npz, 1e-9, 600) is False  # a part is never re-cut

    # one part missing from the manifest -> the whole sequence is stale
    (processed / "train_manifest.json").write_text(
        json.dumps({"sequences": [p1.as_posix()]}), encoding="utf-8"
    )
    rows = {r.key: r for r in mod.build_rows(["tartanground"], train, download, processed)}
    assert rows["S/Data_diff/P1000"].state == mod.STALE


def test_cli_dry_run_all(tmp_path: Path, capsys) -> None:
    mod = _load()
    train, download, processed = _layout(tmp_path)
    rc = mod.main(
        [
            "--dataset", "tartanground",
            "--all",
            "--dry-run",
            "--no-manifest",
            "--train-root", str(train),
            "--download-root", str(download),
            "--processed-dir", str(processed),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[dry ]" in out
    assert "tg_s_data_diff_p1000" in out
    assert not (processed / "tg_s_data_diff_p1000.npz").exists()


def test_cli_select_uses_input(tmp_path: Path, capsys, monkeypatch) -> None:
    mod = _load()
    train, download, processed = _layout(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _prompt: "1")
    rc = mod.main(
        [
            "--dataset", "tartanground",
            "--select",
            "--dry-run",
            "--no-manifest",
            "--train-root", str(train),
            "--download-root", str(download),
            "--processed-dir", str(processed),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("S/Data_diff/P1000") >= 1
    assert "转换 1 个 + 重切 0 个" in out


def test_needs_split_rules(tmp_path: Path) -> None:
    mod = _load()
    big = tmp_path / "tg_x.npz"
    big.write_bytes(b"0" * 2048)
    assert mod.needs_split(big, 1e-6, 600) is True
    assert mod.needs_split(big, 0.0, 600) is False  # threshold disabled
    assert mod.needs_split(big, 1e-6, 0) is False  # splitting disabled
    part = tmp_path / "tg_x_p1.npz"
    part.write_bytes(b"0" * 2048)
    assert mod.needs_split(part, 1e-6, 600) is False  # already a part
    assert mod.needs_split(None, 1e-6, 600) is False


def test_holdout_covers_every_part_of_a_test_trajectory(tmp_path: Path, monkeypatch) -> None:
    """A split test trajectory must leave the manifest completely, not only its p1."""
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    for name in ("tg_test_p1", "tg_test_p2", "tg_train_p1"):
        _write_shard(processed / f"{name}.npz")

    card = tmp_path / "datasets" / "test" / "src" / "dataset.yaml"
    card.parent.mkdir(parents=True)
    card.write_text("data:\n  shard: tg_test_p1.npz\n", encoding="utf-8")

    held = mod.holdout_files(processed, mod.holdout_stems())
    assert [p.name for p in held] == ["tg_test_p1.npz", "tg_test_p2.npz"]


def test_holdout_key_ignores_data_segment(tmp_path: Path, monkeypatch) -> None:
    """Test cards use the short alias; newer conversions use the canonical name."""
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    _write_shard(processed / "tg_abandonedfactory_data_omni_p0000.npz")

    card = tmp_path / "datasets" / "test" / "src" / "dataset.yaml"
    card.parent.mkdir(parents=True)
    card.write_text("data:\n  shard: tg_abandonedfactory_p0000.npz\n", encoding="utf-8")

    assert mod._holdout_key("tg_abandonedfactory_p0000.npz") == "abandonedfactory/p0000"
    assert mod._holdout_key("tg_abandonedfactory_data_omni_p0000_p3.npz") == "abandonedfactory/p0000"
    assert [p.name for p in mod.holdout_files(processed, mod.holdout_stems())] == [
        "tg_abandonedfactory_data_omni_p0000.npz"
    ]


def test_test_source_shows_as_holdout_not_stale(tmp_path: Path, monkeypatch) -> None:
    """After a rebuild the test shard is legitimately absent -> `holdout`, not `stale`."""
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    seq = tmp_path / "download" / "tartanground" / "S" / "Data_diff" / "P1000"
    seq.mkdir(parents=True)
    (seq / "metadata.zip").write_bytes(b"PK")
    _write_shard(processed / "tg_s_data_diff_p1000.npz")
    (processed / "train_manifest.json").write_text(
        json.dumps({"sequences": []}), encoding="utf-8"
    )
    card = tmp_path / "datasets" / "test" / "src" / "dataset.yaml"
    card.parent.mkdir(parents=True)
    card.write_text("data:\n  shard: tg_s_p1000.npz\n", encoding="utf-8")

    rows = mod.build_rows(["tartanground"], tmp_path / "train", tmp_path / "download", processed)
    assert rows[0].state == mod.HOLDOUT


def test_grandtour_scan_skips_dot_and_underscore_dirs(tmp_path: Path) -> None:
    mod = _load()
    root = tmp_path / "download" / "grandtour"
    for name in (".cache", "_gt", "2024-10-01-11-29-55"):
        (root / name).mkdir(parents=True)
    assert mod.collect_grandtour(tmp_path / "train", tmp_path / "download") == [
        "2024-10-01-11-29-55"
    ]


def test_rebuild_manifest_removes_all_parts_then_restores(tmp_path: Path, monkeypatch) -> None:
    import lingbot_mono_vo.data.dataset as dataset_mod

    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    for name in ("tg_test_p1", "tg_test_p2", "tg_train_p1"):
        _write_shard(processed / f"{name}.npz")
    card = tmp_path / "datasets" / "test" / "src" / "dataset.yaml"
    card.parent.mkdir(parents=True)
    card.write_text("data:\n  shard: tg_test_p1.npz\n", encoding="utf-8")

    seen: dict[str, list[str]] = {}

    def fake_build_manifest(npz_dir, out_dir=None, val_ratio=0.1, seed=0, pattern="**/*.npz"):
        seen["during"] = sorted(p.name for p in processed.glob("*.npz"))
        return {"train": [], "val": []}

    monkeypatch.setattr(dataset_mod, "build_manifest", fake_build_manifest)
    assert mod.rebuild_manifest(processed, 0.2, holdout=True) == 0
    assert seen["during"] == ["tg_train_p1.npz"]  # both parts were out
    assert sorted(p.name for p in processed.glob("*.npz")) == [
        "tg_test_p1.npz",
        "tg_test_p2.npz",
        "tg_train_p1.npz",
    ]  # ... and put back


def test_cli_dry_run_previews_existing_split(tmp_path: Path, capsys) -> None:
    mod = _load()
    train = tmp_path / "empty_train"
    download = tmp_path / "download"
    processed = tmp_path / "processed"
    processed.mkdir()
    seq = download / "tartanground" / "S" / "Data_diff" / "P1000"
    seq.mkdir(parents=True)
    (seq / "metadata.zip").write_bytes(b"PK")
    shard = processed / "tg_s_data_diff_p1000.npz"
    _write_shard(shard)
    (processed / "train_manifest.json").write_text(
        json.dumps({"sequences": [shard.as_posix()]}), encoding="utf-8"
    )

    rc = mod.main(
        [
            "--dataset", "tartanground",
            "--rebuild-manifest",
            "--no-holdout",
            "--dry-run",
            "--max-shard-gb", "1e-9",
            "--split-frames", "500",
            "--train-root", str(train),
            "--download-root", str(download),
            "--processed-dir", str(processed),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "--frames-per-shard 500" in out
    assert shard.exists()  # dry-run must not move/delete anything
    assert not shard.with_name("tg_s_data_diff_p1000_p1.npz").exists()


def test_cli_no_split_disables_split(tmp_path: Path, capsys) -> None:
    mod = _load()
    train = tmp_path / "empty_train"
    download = tmp_path / "download"
    processed = tmp_path / "processed"
    processed.mkdir()
    seq = download / "tartanground" / "S" / "Data_diff" / "P1000"
    seq.mkdir(parents=True)
    (seq / "metadata.zip").write_bytes(b"PK")
    shard = processed / "tg_s_data_diff_p1000.npz"
    _write_shard(shard)
    (processed / "train_manifest.json").write_text(
        json.dumps({"sequences": [shard.as_posix()]}), encoding="utf-8"
    )
    rc = mod.main(
        [
            "--dataset", "tartanground",
            "--rebuild-manifest",
            "--no-holdout",
            "--dry-run",
            "--no-split",
            "--max-shard-gb", "1e-9",
            "--train-root", str(train),
            "--download-root", str(download),
            "--processed-dir", str(processed),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "--frames-per-shard" not in out


def test_cli_rebuild_manifest(tmp_path: Path) -> None:
    mod = _load()
    processed = tmp_path / "processed"
    processed.mkdir()
    _write_shard(processed / "tg_a_data_diff_p1000.npz")
    rc = mod.main(
        [
            "--dataset", "tartanground",
            "--rebuild-manifest",
            "--no-holdout",
            "--train-root", str(tmp_path / "empty_train"),
            "--download-root", str(tmp_path / "empty_download"),
            "--processed-dir", str(processed),
        ]
    )
    assert rc == 0
    payload = json.loads((processed / "train_manifest.json").read_text(encoding="utf-8"))
    assert payload["sequences"] == [(processed / "tg_a_data_diff_p1000.npz").as_posix()]
    assert json.loads((processed / "val_manifest.json").read_text(encoding="utf-8"))["sequences"] == []
