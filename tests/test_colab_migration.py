"""Tests for Google Colab migration utilities, hardware auto-config, bundler, and notebook."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_shard(path: Path) -> None:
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


@pytest.mark.parametrize(
    "gpu,vram,cc,ram,expected_tier,expected_prec,expected_flex,expected_workers,expected_s2_bs,expected_s2_chunk",
    [
        ("Tesla T4", 15.0, "7.5", 12.7, "t4_16g", "fp16", False, 2, 1, 12),
        ("NVIDIA L4", 22.5, "8.9", 53.0, "l4_24g", "bf16", True, 4, 1, 28),
        ("NVIDIA A100-SXM4-40GB", 40.0, "8.0", 83.5, "a100_40g", "bf16", True, 6, 2, 96),
        ("NVIDIA A100-SXM4-80GB", 80.0, "8.0", 167.0, "a100_80g", "bf16", True, 8, 4, 160),
    ],
)
def test_colab_configure_tiers_keep_effective_batch_8(
    gpu: str,
    vram: float,
    cc: str,
    ram: float,
    expected_tier: str,
    expected_prec: str,
    expected_flex: bool,
    expected_workers: int,
    expected_s2_bs: int,
    expected_s2_chunk: int,
) -> None:
    mod = _load_script("scripts/ops/deploy/colab_configure.py", "colab_configure")
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "train_distill.yaml").read_text(encoding="utf-8"))
    profile = mod.detect_hardware(
        mock_gpu=gpu,
        mock_vram_gb=vram,
        mock_cc=cc,
        mock_ram_gb=ram,
        mock_torch="2.6.0+cu124",
    )
    cfg, tier = mod.build_colab_config(base_cfg, profile, data_dir="/content/data/processed")

    assert tier["tier"] == expected_tier
    assert cfg["hardware"]["precision"] == expected_prec
    assert cfg["hardware"]["use_flex_attention"] is expected_flex
    assert cfg["hardware"]["use_compiled_flex_attention"] is expected_flex
    assert cfg["hardware"]["num_workers"] == expected_workers
    assert cfg["curriculum"]["stage2"]["batch_size"] == expected_s2_bs
    assert cfg["curriculum"]["stage2"]["backbone_frame_chunk_size"] == expected_s2_chunk
    # Effective batch must stay strictly 8 across all GPU tiers for Stage 2 resume parity
    assert cfg["curriculum"]["stage2"]["batch_size"] * cfg["curriculum"]["stage2"]["grad_accum_steps"] == 8
    assert cfg["curriculum"]["stage1"]["batch_size"] * cfg["curriculum"]["stage1"]["grad_accum_steps"] == 8
    assert cfg["checkpointing"]["auto_resume"] is True
    assert cfg["checkpointing"]["keep_last_k"] == 2
    assert cfg["data"]["train_manifest"] == "/content/data/processed/train_manifest.json"
    assert cfg["data"]["val_manifest"] == "/content/data/processed/val_manifest.json"


def test_colab_configure_disables_flex_on_old_torch() -> None:
    mod = _load_script("scripts/ops/deploy/colab_configure.py", "colab_configure")
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "train_distill.yaml").read_text(encoding="utf-8"))
    profile = mod.detect_hardware(
        mock_gpu="NVIDIA A100-SXM4-40GB",
        mock_vram_gb=40.0,
        mock_cc="8.0",
        mock_ram_gb=83.0,
        mock_torch="2.4.1+cu121",
    )
    cfg, _ = mod.build_colab_config(base_cfg, profile)
    assert cfg["hardware"]["use_flex_attention"] is False
    assert cfg["hardware"]["use_compiled_flex_attention"] is False


def test_colab_notebook_is_valid_and_uses_auto_resume_without_resume_flag() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_train_stage2.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    train_cells = [src for src in code_cells if "train_distill.py" in src]
    assert len(train_cells) == 1
    train_cmd = train_cells[0]
    assert "--sync-dir" in train_cmd
    assert "--stage stage2" in train_cmd
    # Critical regression guard: passing --resume resets optimizer & start_step to 0!
    assert "--resume" not in train_cmd

    all_code = "\n".join(code_cells)
    assert "REQUIRE_EXISTING_CKPT = True" in all_code
    assert "check_mtime=True" in all_code
    assert '"fetch", "--depth", "1", auth_url' in all_code
    # Regression guard: plot_trajectory.py requires --curve NAME=PATH (not --pred/--gt)
    assert '--curve "GT=' in all_code
    assert "--pred " not in all_code


def test_prepare_colab_bundle_inspects_synthetic_source_root(tmp_path: Path) -> None:
    mod = _load_script("scripts/ops/deploy/prepare_colab_bundle.py", "prepare_colab_bundle")
    src = tmp_path / "lingbot_mono_vo"
    proc = src / "data" / "processed"
    _make_shard(proc / "s1.npz")
    _make_shard(proc / "s2.npz")
    (proc / "train_manifest.json").write_text(
        json.dumps({"sequences": [str(proc / "s1.npz")]}), encoding="utf-8"
    )
    (proc / "val_manifest.json").write_text(
        json.dumps({"sequences": [str(proc / "s2.npz")]}), encoding="utf-8"
    )
    stage2 = src / "outputs" / "gct_small_vo_v1" / "stage2"
    stage2.mkdir(parents=True)
    (stage2 / "latest.pt").write_bytes(b"fake-latest")
    (stage2 / "best.pt").write_bytes(b"fake-best")
    (stage2 / "run_state.json").write_text(
        json.dumps({"status": "interrupted", "step": 6250, "total_steps": 60000, "pid": 99999999}),
        encoding="utf-8",
    )

    report = mod.inspect_bundle(src, stage="stage2", compute_sha256=True)
    assert report["errors"] == []
    assert report["train_shards"] == 1
    assert report["val_shards"] == 1
    assert report["live_trainer_pid"] is None
    assert any(i.rel_drive_path.endswith("latest.pt") and i.sha256 for i in report["items"])

    cmds = mod.format_upload_commands(src)
    assert "rclone copy" in cmds
    assert "latest.pt" in cmds


def test_plan_a_split_json_has_exact_137_shards() -> None:
    split = json.loads((REPO_ROOT / "configs" / "plan_a_split.json").read_text(encoding="utf-8"))
    assert len(split["tartanground"]) == 40
    assert len(split["tum"]) == 4
    assert len(split["train"]) == 110
    assert len(split["val"]) == 27
    all_from_seqs = [
        name
        for group in (split["tartanground"], split["tum"])
        for entry in group
        for name in entry["shards"]
    ]
    assert sorted(all_from_seqs) == sorted(split["train"] + split["val"])


def test_colab_fetch_datasets_resume_and_manifests(tmp_path: Path) -> None:
    mod = _load_script("scripts/ops/deploy/colab_fetch_datasets.py", "colab_fetch_datasets")
    split = {
        "tartanground_repo": "theairlabcmu/TartanGround",
        "frames_per_shard": 600,
        "tartanground": [
            {"rel": "SceneA/Data_diff/P1000", "seq": "tg_scenea_data_diff_p1000", "shards": ["tg_scenea_p1.npz", "tg_scenea_p2.npz"]}
        ],
        "tum": [
            {"name": "freiburg1_desk", "folder": "rgbd_dataset_freiburg1_desk", "url": "https://example.com/a.tgz", "shards": ["tum_desk.npz"]}
        ],
        "train": ["tum_desk.npz"],
        "val": ["tg_scenea_p1.npz", "tg_scenea_p2.npz"],
    }
    drive_root = tmp_path / "drive"
    proc = drive_root / "data" / "processed"
    _make_shard(proc / "tum_desk.npz")
    _make_shard(proc / "tg_scenea_p1.npz")
    assert mod.sequence_already_complete(proc, ["tum_desk.npz"]) is True
    # Missing p2 -> sequence must NOT be treated as complete!
    assert mod.sequence_already_complete(proc, ["tg_scenea_p1.npz", "tg_scenea_p2.npz"]) is False

    _make_shard(proc / "tg_scenea_p2.npz")
    assert mod.sequence_already_complete(proc, ["tg_scenea_p1.npz", "tg_scenea_p2.npz"]) is True

    res = mod.run_pipeline(
        split=split,
        drive_root=drive_root,
        work_dir=tmp_path / "work",
        skip_weights=True,
    )
    assert res["skipped"] == 2
    assert res["failed"] == []
    assert json.loads((proc / "train_manifest.json").read_text())["sequences"] == ["tum_desk.npz"]
    assert json.loads((proc / "val_manifest.json").read_text())["sequences"] == ["tg_scenea_p1.npz", "tg_scenea_p2.npz"]


def test_colab_fetch_datasets_tum_cmd_passes_camera_and_seq(tmp_path: Path) -> None:
    mod = _load_script("scripts/ops/deploy/colab_fetch_datasets.py", "colab_fetch_datasets")
    entry_360 = {
        "name": "freiburg2_pioneer_360",
        "folder": "rgbd_dataset_freiburg2_pioneer_360",
        "shards": ["tum_pioneer_360.npz"],
    }
    entry_office = {
        "name": "freiburg3_long_office_household",
        "folder": "rgbd_dataset_freiburg3_long_office_household",
        "shards": ["tum_long_office_household.npz"],
    }
    cmd1 = mod.build_converter_cmd("tum", entry_360, tmp_path / "s1", tmp_path / "out")
    assert "--camera" in cmd1 and cmd1[cmd1.index("--camera") + 1] == "freiburg2"
    assert "--seq" in cmd1 and cmd1[cmd1.index("--seq") + 1] == "tum_pioneer_360"

    cmd2 = mod.build_converter_cmd("tum", entry_office, tmp_path / "s2", tmp_path / "out")
    assert "--camera" in cmd2 and cmd2[cmd2.index("--camera") + 1] == "freiburg3"
    assert "--seq" in cmd2 and cmd2[cmd2.index("--seq") + 1] == "tum_long_office_household"


def test_static_a100_yaml_preset_is_valid() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "train_distill_a100.yaml").read_text(encoding="utf-8"))
    assert cfg["hardware"]["precision"] == "bf16"
    assert cfg["hardware"]["use_compiled_flex_attention"] is True
    assert cfg["hardware"]["max_vram_gb"] == 36
    assert cfg["curriculum"]["stage2"]["batch_size"] * cfg["curriculum"]["stage2"]["grad_accum_steps"] == 8
    assert cfg["curriculum"]["stage2"]["backbone_frame_chunk_size"] == 96
    assert cfg["checkpointing"]["auto_resume"] is True


def test_colab_download_notebook_is_valid_json() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_download_datasets.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "colab_fetch_datasets.py" in joined
    assert "HF_XET_HIGH_PERFORMANCE=1" in joined
    assert "https://github.com/JackYangZhiJie/lingboat_vio.git" in joined
