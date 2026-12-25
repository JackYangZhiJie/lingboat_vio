"""Raw dataset completeness checker (synthetic zips/tars, no downloads)."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset" / "download" / "check_raw_datasets.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_raw_datasets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _zip_with(path: Path, names) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for n in names:
            zf.writestr(n, b"x")


def _make_tg_seq(root: Path, frames: int, depth: int, poses: int) -> Path:
    seq = root / "SceneA" / "Data_diff" / "P0000"
    _zip_with(seq / "image_lcam_front.zip", [f"{i:06d}_lcam_front.png" for i in range(frames)])
    _zip_with(seq / "depth_lcam_front.zip", [f"{i:06d}_lcam_front_depth.png" for i in range(depth)])
    seq.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(seq / "metadata.zip", "w") as zf:
        zf.writestr("pose_lcam_front.txt", "\n".join(["0 0 0 0 0 0 1"] * poses) + "\n")
    return seq


def test_tartanground_ok_when_counts_match(tmp_path: Path) -> None:
    mod = _load()
    _make_tg_seq(tmp_path, frames=4, depth=4, poses=4)
    rows = mod.check_tartanground(tmp_path)
    assert len(rows) == 1
    seq, images, depth, poses, verdict = rows[0]
    assert (images, depth, poses) == (4, 4, 4)
    assert verdict == "OK"


def test_tartanground_flags_count_mismatch(tmp_path: Path) -> None:
    mod = _load()
    _make_tg_seq(tmp_path, frames=4, depth=3, poses=4)
    verdict = mod.check_tartanground(tmp_path)[0][4]
    assert verdict.startswith("INCOMPLETE")
    assert "depth(3) != image(4)" in verdict


def test_grandtour_requires_images_and_reports_odometry(tmp_path: Path) -> None:
    mod = _load()

    good = tmp_path / "2024-10-01-11-29-55"
    (good / "images").mkdir(parents=True)
    with tarfile.open(good / "images" / "hdr_front.tar", "w") as tf:
        info = tarfile.TarInfo("hdr_front/000000.jpeg")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    zarr = good / "data" / "cpt7_ie_tc_odometry" / "pose_pos"
    zarr.mkdir(parents=True)
    (zarr / ".zarray").write_text('{"shape": [42, 3], "dtype": "<f8"}', encoding="utf-8")
    (good / "metadata").mkdir()
    (good / "metadata" / "tf.yaml").write_text("x", encoding="utf-8")

    bad = tmp_path / "2024-10-01-11-47-44"
    (bad / "images").mkdir(parents=True)
    (bad / "metadata").mkdir()

    rows = {r[0]: r for r in mod.check_grandtour(tmp_path)}
    assert rows["2024-10-01-11-29-55"][1:4] == (1, 42, 1)
    assert rows["2024-10-01-11-29-55"][4] == "OK"
    assert rows["2024-10-01-11-47-44"][4].startswith("INCOMPLETE")


def test_tum_requires_rgb_depth_and_groundtruth(tmp_path: Path) -> None:
    mod = _load()
    good = tmp_path / "rgbd_dataset_freiburg2_pioneer_slam"
    for folder in (good / "rgb", good / "depth"):
        folder.mkdir(parents=True)
        (folder / "000000.png").write_bytes(b"x")
    (good / "groundtruth.txt").write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")

    bad = tmp_path / "rgbd_dataset_freiburg1_desk"
    bad.mkdir()
    (bad / "groundtruth.txt").write_text("", encoding="utf-8")

    rows = {r[0]: r for r in mod.check_tum(tmp_path)}
    assert rows["rgbd_dataset_freiburg2_pioneer_slam"][1:4] == (1, 1, 1)
    assert rows["rgbd_dataset_freiburg2_pioneer_slam"][4] == "OK"
    assert rows["rgbd_dataset_freiburg1_desk"][4].startswith("INCOMPLETE")


def test_cli_returns_2_when_something_is_incomplete(tmp_path: Path) -> None:
    mod = _load()
    _make_tg_seq(tmp_path, frames=2, depth=2, poses=2)
    assert mod.main(["--tartanground", str(tmp_path), "--skip-grandtour", "--skip-tum"]) == 0

    # same 3-level layout: SceneB/Data_diff/P0000 with 2 images but 1 depth map
    bad = tmp_path / "SceneB" / "Data_diff" / "P0000"
    _zip_with(bad / "image_lcam_front.zip", ["000000_lcam_front.png", "000001_lcam_front.png"])
    _zip_with(bad / "depth_lcam_front.zip", ["000000_lcam_front_depth.png"])
    with zipfile.ZipFile(bad / "metadata.zip", "w") as zf:
        zf.writestr("pose_lcam_front.txt", "\n".join(["0 0 0 0 0 0 1"] * 2) + "\n")
    assert mod.main(["--tartanground", str(tmp_path), "--skip-grandtour", "--skip-tum"]) == 2


def test_default_root_prefers_download_zone(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    legacy = tmp_path / "data" / "raw" / "tartanground"
    legacy.mkdir(parents=True)
    assert mod._default_root("tartanground") == legacy

    zone = tmp_path / "datasets" / "download" / "tartanground"
    zone.mkdir(parents=True)
    assert mod._default_root("tartanground") == zone
