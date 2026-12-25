"""Dataset workspace: zone layout, data cards, wrappers and staging (no downloads)."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
TRAIN_DATASETS = ("tartanground", "grandtour", "tum_rgbd")
TEST_DATASETS = ("tartanground_p1000", "grandtour_20241001_112955", "tum_pioneer_slam")
POSE_ROWS = "0 0 0 0 0 0 1\n1 0 0 0 0 0 1\n2 0 0 0 0 0 1\n"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_workspace_skeleton_covers_dataset_zones() -> None:
    from lingbot_mono_vo.workspace import STANDARD_DIRS

    for rel in ("datasets/download", "datasets/train", "datasets/test", "datasets/plots"):
        assert rel in STANDARD_DIRS


def test_train_zone_has_readme_and_plot_script_per_dataset() -> None:
    assert (DATASETS / "README.md").is_file()
    assert (DATASETS / "train" / "README.md").is_file()
    assert (DATASETS / "train" / "stage.py").is_file()
    for name in TRAIN_DATASETS:
        folder = DATASETS / "train" / name
        assert (folder / "README.md").is_file(), name
        assert (folder / "plot_odometry.py").is_file(), name


def test_test_zone_data_cards_are_complete() -> None:
    assert (DATASETS / "test" / "README.md").is_file()
    assert (DATASETS / "test" / "plot_route_map.py").is_file()
    for name in TEST_DATASETS:
        folder = DATASETS / "test" / name
        for required in ("README.md", "dataset.yaml", "plot_gt_odometry.py", "plot_model_odometry.py"):
            assert (folder / required).is_file(), f"{name}/{required}"
        cfg = yaml.safe_load((folder / "dataset.yaml").read_text(encoding="utf-8"))
        assert cfg["name"] == name
        assert cfg["dataset"] in {"tartanground", "grandtour", "tum"}
        assert cfg["gt"]["kind"] in {"tartanground", "tum", "grandtour", "shard", "precomputed"}
        assert cfg["model"]["out_dir"]
        assert cfg["plots"]["dir"].startswith("datasets/plots/")


def test_template_zone_is_usable() -> None:
    template = DATASETS / "test" / "_template"
    for required in ("README.md", "dataset.yaml", "plot_gt_odometry.py", "plot_model_odometry.py"):
        assert (template / required).is_file(), required


def test_download_wrapper_injects_default_output_dir() -> None:
    mod = _load("download_zone", DATASETS / "download" / "download.py")
    command = mod.build_command(["--dataset", "tartanground"])
    assert "--output-dir" in command
    assert command[command.index("--output-dir") + 1] == str(mod.DOWNLOAD_DIR)
    assert mod.DOWNLOAD_DIR == mod.ROOT.parent / "datasets"

    explicit = mod.build_command(["--dataset", "tartanground", "--output-dir", "/tmp/raw"])
    assert explicit.count("--output-dir") == 1
    assert "/tmp/raw" in explicit


def test_download_wrapper_rejects_inplace_extract() -> None:
    mod = _load("download_zone_extract", DATASETS / "download" / "download.py")
    assert mod.main(["--dataset", "tartanground", "--extract"]) == 2


def test_download_wrapper_routes_tum_extras_to_fetch_tum() -> None:
    mod = _load("download_zone_tum", DATASETS / "download" / "download.py")
    command = mod.build_tum_command(["--dataset", "tum_rgbd", "--to-shard", "--hf-mirror", "--no-proxy"])
    assert command[1].endswith("fetch_tum_samples.py")
    assert "--raw-dir" in command
    assert command[command.index("--raw-dir") + 1] == str(mod.DOWNLOAD_DIR / "tum_rgbd")
    assert "--to-shard" in command
    assert "--no-proxy" in command
    # HF-only flags must not leak into the TUM fetcher
    assert "--hf-mirror" not in command
    assert "tum_rgbd" not in command[command.index("--raw-dir") + 2:]


def test_download_wrapper_rejects_tum_extras_with_other_datasets() -> None:
    mod = _load("download_zone_tum_mix", DATASETS / "download" / "download.py")
    assert mod.main(["--dataset", "all", "--to-shard"]) == 2
    assert mod.main(["--dataset", "tartanground", "--fps", "10"]) == 2


def _make_zip(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)


def test_stage_tartanground_extracts_and_keeps_originals(tmp_path: Path) -> None:
    mod = _load("stage_train", DATASETS / "train" / "stage.py")
    seq = tmp_path / "download" / "tartanground" / "SceneA" / "Data_diff" / "P0000"
    _make_zip(seq / "image_lcam_front.zip", {"image_lcam_front/000000_lcam_front.png": b"png"})
    _make_zip(seq / "depth_lcam_front.zip", {"depth_lcam_front/000000_lcam_front_depth.png": b"d"})
    _make_zip(seq / "metadata.zip", {"pose_lcam_front.txt": b"0 0 0 0 0 0 1\n"})

    target = tmp_path / "train"
    rc = mod.main([
        "--dataset", "tartanground",
        "--from", str(tmp_path / "download"),
        "--to", str(target),
    ])
    assert rc == 0
    out_seq = target / "tartanground" / "SceneA" / "Data_diff" / "P0000"
    assert (out_seq / "image_lcam_front" / "000000_lcam_front.png").is_file()
    assert (out_seq / "depth_lcam_front" / "000000_lcam_front_depth.png").is_file()
    assert (out_seq / "metadata.zip").is_file()
    # the download zone must keep every original archive
    assert (seq / "image_lcam_front.zip").is_file()
    assert (seq / "depth_lcam_front.zip").is_file()


def test_stage_tum_extracts_tgz_and_keeps_originals(tmp_path: Path) -> None:
    mod = _load("stage_train_tum", DATASETS / "train" / "stage.py")
    seq_name = "rgbd_dataset_freiburg2_pioneer_slam"
    raw = tmp_path / "download" / "tum_rgbd"
    payload = tmp_path / "payload" / seq_name
    payload.mkdir(parents=True)
    (payload / "groundtruth.txt").write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")
    (payload / "rgb.txt").write_text("", encoding="utf-8")
    raw.mkdir(parents=True)
    archive = raw / f"{seq_name}.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(payload, arcname=seq_name)

    target = tmp_path / "train"
    rc = mod.main([
        "--dataset", "tum_rgbd",
        "--from", str(tmp_path / "download"),
        "--to", str(target),
    ])
    assert rc == 0
    out = target / "tum_rgbd" / seq_name
    assert (out / "groundtruth.txt").is_file()
    assert (out / "rgb.txt").is_file()
    # the download zone must keep the original tgz
    assert archive.is_file()


def test_stage_select_items_accepts_indices_and_all(tmp_path: Path) -> None:
    mod = _load("stage_select", DATASETS / "train" / "stage.py")
    items = [
        mod.StageItem("tartanground", "S/D/P0000", tmp_path, tmp_path / "a", False),
        mod.StageItem("tartanground", "S/D/P0001", tmp_path, tmp_path / "b", False),
    ]
    assert mod.select_items(items, "2") == [items[1]]
    assert mod.select_items(items, "1, 2") == items
    assert mod.select_items(items, "all") == items
    assert mod.select_items(items, "") == items
    try:
        mod.select_items(items, "3")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid index must raise")


def test_stage_auto_creates_test_source(tmp_path: Path) -> None:
    mod = _load("stage_auto_test", DATASETS / "train" / "stage.py")
    seq = tmp_path / "download" / "tartanground" / "AbandonedSchool" / "Data_omni" / "P0002"
    _make_zip(seq / "image_lcam_front.zip", {"image_lcam_front/000000_lcam_front.png": b"png"})
    _make_zip(seq / "depth_lcam_front.zip", {"depth_lcam_front/000000_lcam_front_depth.png": b"d"})
    _make_zip(seq / "metadata.zip", {"pose_lcam_front.txt": b"0 0 0 0 0 0 1\n"})

    target = tmp_path / "train"
    test_root = tmp_path / "test"
    rc = mod.main([
        "--dataset", "tartanground",
        "--from", str(tmp_path / "download"),
        "--to", str(target),
        "--test-root", str(test_root),
    ])
    assert rc == 0
    source = test_root / "tg_abandonedschool_omni_p0002"
    assert (source / "dataset.yaml").is_file()
    assert (source / "plot_gt_odometry.py").is_file()
    assert (source / "plot_model_odometry.py").is_file()
    cfg = yaml.safe_load((source / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["name"] == "tg_abandonedschool_omni_p0002"
    assert cfg["data"]["raw_dir"] == str((target / "tartanground" / "AbandonedSchool" / "Data_omni" / "P0002").resolve())
    assert cfg["gt"]["kind"] == "tartanground"
    assert cfg["gt"]["out_dir"] == str((source / "gt").resolve())
    assert cfg["model"]["out_dir"] == "outputs/odom/tg_abandonedschool_p0002"
    assert cfg["plots"]["dir"] == "datasets/plots/test/tg_abandonedschool_omni_p0002"


def test_tg_test_source_name_encodes_scene_route_and_sequence(tmp_path: Path) -> None:
    mod = _load("stage_tg_names", DATASETS / "train" / "stage.py")
    item = mod.StageItem(
        "tartanground", "AbandonedCable/Data_diff/P1004", tmp_path, tmp_path / "P1004", False
    )
    assert mod._test_base_name(item) == "tg_abandonedcable_diff_p1004"
    # Fallback when an old/hand-made key does not have three components.
    weak = mod.StageItem("tartanground", "P0002", tmp_path, tmp_path / "P0002", False)
    assert mod._test_base_name(weak) == "tg_p0002"


def test_stage_renames_legacy_auto_generated_test_source(tmp_path: Path) -> None:
    mod = _load("stage_legacy_rename", DATASETS / "train" / "stage.py")
    raw_dir = tmp_path / "train" / "tartanground" / "AbandonedSchool" / "Data_omni" / "P0002"
    raw_dir.mkdir(parents=True)
    test_root = tmp_path / "test"
    old = test_root / "tartanground_p0002_2"
    old.mkdir(parents=True)
    (old / "plot_gt_odometry.py").write_text("x", encoding="utf-8")
    (old / "plot_model_odometry.py").write_text("x", encoding="utf-8")
    (old / "dataset.yaml").write_text(
        f"name: tartanground_p0002_2\n"
        f"data:\n  raw_dir: {raw_dir}\n"
        f"gt:\n  kind: tartanground\n  out_dir: {old / 'gt'}\n"
        f"plots:\n  dir: datasets/plots/test/tartanground_p0002_2\n",
        encoding="utf-8",
    )
    item = mod.StageItem(
        "tartanground", "AbandonedSchool/Data_omni/P0002", raw_dir, raw_dir, True
    )

    mod.create_test_sources([item], test_root=test_root)

    new = test_root / "tg_abandonedschool_omni_p0002"
    assert not old.exists()
    assert (new / "dataset.yaml").is_file()
    cfg = yaml.safe_load((new / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["name"] == "tg_abandonedschool_omni_p0002"
    assert cfg["gt"]["out_dir"] == str((new / "gt").resolve())
    assert cfg["plots"]["dir"] == "datasets/plots/test/tg_abandonedschool_omni_p0002"


def test_stage_auto_creates_grandtour_test_source(tmp_path: Path) -> None:
    mod = _load("stage_auto_gt", DATASETS / "train" / "stage.py")
    mission = tmp_path / "download" / "grandtour" / "2024-10-01-11-29-55"
    (mission / "images").mkdir(parents=True)
    with tarfile.open(mission / "images" / "hdr_front.tar", "w") as tf:
        info = tarfile.TarInfo("hdr_front/000000.jpeg")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"jk"))
    (mission / "data").mkdir()
    (mission / "data" / "cpt7_ie_tc_odometry.tar").write_bytes(b"gt")
    (mission / "metadata").mkdir()
    (mission / "metadata" / "tf.yaml").write_text("x", encoding="utf-8")

    test_root = tmp_path / "test"
    rc = mod.main([
        "--dataset", "grandtour",
        "--from", str(tmp_path / "download"),
        "--to", str(tmp_path / "train"),
        "--test-root", str(test_root),
    ])
    assert rc == 0
    source = test_root / "grandtour_2024_10_01_11_29_55"
    cfg = yaml.safe_load((source / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["dataset"] == "grandtour"
    assert cfg["gt"]["kind"] == "grandtour"
    assert cfg["data"]["images"].endswith("hdr_front")


def test_stage_auto_creates_tum_test_source(tmp_path: Path) -> None:
    mod = _load("stage_auto_tum", DATASETS / "train" / "stage.py")
    seq_name = "rgbd_dataset_freiburg2_pioneer_slam"
    raw = tmp_path / "download" / "tum_rgbd"
    payload = tmp_path / "payload" / seq_name
    payload.mkdir(parents=True)
    (payload / "groundtruth.txt").write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")
    (payload / "rgb.txt").write_text("", encoding="utf-8")
    (payload / "rgb").mkdir()
    (payload / "rgb" / "000000.png").write_bytes(b"png")
    raw.mkdir(parents=True)
    archive = raw / f"{seq_name}.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(payload, arcname=seq_name)

    test_root = tmp_path / "test"
    rc = mod.main([
        "--dataset", "tum_rgbd",
        "--from", str(tmp_path / "download"),
        "--to", str(tmp_path / "train"),
        "--test-root", str(test_root),
    ])
    assert rc == 0
    source = test_root / f"tum_{seq_name}"
    cfg = yaml.safe_load((source / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["dataset"] == "tum"
    assert cfg["gt"]["kind"] == "tum"
    assert cfg["data"]["images"].endswith("rgb")


def test_stage_zip_rejects_path_traversal(tmp_path: Path) -> None:
    mod = _load("stage_train_safe", DATASETS / "train" / "stage.py")
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../evil.txt", b"boom")
        zf.writestr("ok.txt", b"fine")
    target = tmp_path / "extracted"
    mod.extract_zip(archive, target)
    assert (target / "ok.txt").is_file()
    assert not (tmp_path / "evil.txt").exists()


def test_stage_grandtour_extracts_images_and_copies_gt(tmp_path: Path) -> None:
    mod = _load("stage_grandtour", DATASETS / "train" / "stage.py")
    mission = tmp_path / "download" / "grandtour" / "2024-10-01-11-29-55"
    (mission / "images").mkdir(parents=True)
    with tarfile.open(mission / "images" / "hdr_front.tar", "w") as tf:
        info = tarfile.TarInfo("hdr_front/000000.jpeg")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"jk"))
    (mission / "data").mkdir()
    (mission / "data" / "cpt7_ie_tc_odometry.tar").write_bytes(b"gt")
    (mission / "metadata").mkdir()
    (mission / "metadata" / "tf.yaml").write_text("x", encoding="utf-8")

    target = tmp_path / "train"
    rc = mod.main([
        "--dataset", "grandtour",
        "--from", str(tmp_path / "download"),
        "--to", str(target),
    ])
    assert rc == 0
    out = target / "grandtour" / "2024-10-01-11-29-55"
    assert (out / "images" / "hdr_front" / "000000.jpeg").is_file()
    assert (out / "data" / "cpt7_ie_tc_odometry.tar").is_file()
    assert (out / "metadata" / "tf.yaml").is_file()
    assert (mission / "images" / "hdr_front.tar").is_file()


def test_stage_source_falls_back_to_legacy_raw(tmp_path: Path, monkeypatch) -> None:
    mod = _load("stage_fallback", DATASETS / "train" / "stage.py")
    monkeypatch.setattr(mod, "DOWNLOAD_ROOT", tmp_path / "download")
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path / "repo")

    source, note = mod._resolve_source(None, ["tartanground"])
    assert source == tmp_path / "download" and note is None  # nothing anywhere yet

    legacy_seq = tmp_path / "repo" / "data" / "raw" / "tartanground" / "S" / "D" / "P"
    legacy_seq.mkdir(parents=True)
    (legacy_seq / "image_lcam_front.zip").write_bytes(b"x")
    source, note = mod._resolve_source(None, ["tartanground"])
    assert source == tmp_path / "repo" / "data" / "raw"
    assert note and "data" in note

    download_seq = tmp_path / "download" / "tartanground" / "S" / "D" / "P"
    download_seq.mkdir(parents=True)
    (download_seq / "image_lcam_front.zip").write_bytes(b"x")
    source, note = mod._resolve_source(None, ["tartanground"])
    assert source == tmp_path / "download" and note is None

    # mixed layout: TG already in download, GrandTour still only in legacy data/raw
    legacy_gt = tmp_path / "repo" / "data" / "raw" / "grandtour" / "2024-10-01-11-29-55" / "images"
    legacy_gt.mkdir(parents=True)
    (legacy_gt / "hdr_front.tar").write_bytes(b"x")
    assert mod._resolve_source(None, ["tartanground"])[0] == tmp_path / "download"
    assert mod._resolve_source(None, ["grandtour"])[0] == tmp_path / "repo" / "data" / "raw"


def test_plot_gt_main_raw_dir_override(tmp_path: Path) -> None:
    mod = _load("dataset_test_tools_override", ROOT / "scripts" / "test" / "plot" / "dataset_test_tools.py")
    seq = tmp_path / "other_seq"
    seq.mkdir()
    (seq / "pose_lcam_front.txt").write_text(POSE_ROWS, encoding="utf-8")

    dataset_dir = tmp_path / "source"
    dataset_dir.mkdir()
    (dataset_dir / "dataset.yaml").write_text(
        "name: source\n"
        "dataset: tartanground\n"
        "gt:\n  kind: tartanground\n"
        f"  out_dir: {(dataset_dir / 'gt').as_posix()}\n"
        "model:\n  out_dir: outputs/odom/source\n"
        f"plots:\n  dir: {(tmp_path / 'plots').as_posix()}\n",
        encoding="utf-8",
    )
    rc = mod.plot_gt_main(dataset_dir, ["--raw-dir", str(seq), "--no-plot"])
    assert rc == 0
    npz = dataset_dir / "gt" / "trajectory.npz"
    assert npz.is_file()
    with np.load(npz, allow_pickle=False) as data:
        assert data["pose_c2w_metric"].shape == (3, 4, 4)


def test_test_tools_resolve_paths_and_export_precomputed(tmp_path: Path) -> None:
    mod = _load("dataset_test_tools", ROOT / "scripts" / "test" / "plot" / "dataset_test_tools.py")
    assert mod.resolve_repo_path("") is None
    assert mod.resolve_repo_path(None) is None
    assert mod.resolve_repo_path("data/x") == ROOT / "data" / "x"
    absolute = tmp_path / "abs"
    assert mod.resolve_repo_path(str(absolute)) == absolute

    # candidate lists: first existing path wins
    existing = tmp_path / "exists"
    existing.mkdir()
    assert mod.resolve_existing([str(tmp_path / "missing"), str(existing)]) == existing
    assert mod.resolve_existing([str(tmp_path / "missing")]) is None

    # optional-dependency exit codes must survive the wrapper layers
    assert mod._exit_code(SystemExit(3)) == 3
    assert mod._exit_code(SystemExit("message")) == 2
    assert mod._exit_code(ValueError("bad")) == 2

    # precomputed GT: dataset.yaml points at an existing trajectory
    traj = tmp_path / "src_traj.npz"
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [0, 1, 2]
    np.savez_compressed(traj, pose_c2w_metric=poses, timestamps=np.array([0.0, 0.1, 0.2]))

    dataset_dir = tmp_path / "my_test_source"
    dataset_dir.mkdir()
    (dataset_dir / "dataset.yaml").write_text(
        "name: my_test_source\n"
        "dataset: tartanground\n"
        f"gt:\n  kind: precomputed\n  trajectory: {traj.as_posix()}\n"
        "model:\n  out_dir: outputs/odom/my_test_source\n"
        "plots:\n  dir: datasets/plots/test/my_test_source\n",
        encoding="utf-8",
    )
    cfg = mod.load_dataset_config(dataset_dir)
    npz_path = mod.export_dataset_gt(dataset_dir, cfg)
    assert npz_path.is_file()
    assert npz_path == dataset_dir / "gt" / "trajectory.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        assert data["pose_c2w_metric"].shape == (3, 4, 4)

    # --no-model must work without any ckpt/trajectory
    rc = mod.route_map_main(
        tmp_path,
        [
            "my_test_source",
            "--no-model",
            "--no-plot",
            "--metrics-json",
            str(tmp_path / "route_metrics.json"),
        ],
    )
    assert rc == 0
    assert (tmp_path / "route_metrics.json").is_file()


def test_slugify_accepts_path_and_plain_string() -> None:
    mod = _load("dataset_train_tools_slug", ROOT / "scripts" / "dataset" / "validate" / "dataset_train_tools.py")
    assert mod.slugify(Path("SceneA/Data_diff/P1000")) == "scenea_data_diff_p1000"
    assert mod.slugify("2024-10-01-11-29-55") == "2024_10_01_11_29_55"


def test_plot_all_discovers_existing_scripts() -> None:
    mod = _load("plot_all", DATASETS / "plot_all.py")
    tasks = mod.discover_tasks(skip_model=True, with_route=True, ckpt=None)
    names = {Path(task[1]).name for task in tasks}
    assert "plot_odometry.py" in names
    assert "plot_gt_odometry.py" in names
    assert "plot_route_map.py" in names
    assert "plot_model_odometry.py" not in names
    assert "_template" not in {Path(task[1]).parent.name for task in tasks}


def test_route_map_all_rejects_shared_output_path(tmp_path: Path) -> None:
    mod = _load("dataset_test_tools_route", ROOT / "scripts" / "test" / "plot" / "dataset_test_tools.py")
    rc = mod.route_map_main(DATASETS / "test", ["--all", "--out", str(tmp_path / "x.png")])
    assert rc == 2
