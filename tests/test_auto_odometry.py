"""One-command orchestration: video -> segments -> teacher -> shard -> odom -> stitch."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "test" / "odometry" / "auto_odometry.py"


def _load():
    spec = importlib.util.spec_from_file_location("auto_odometry", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_video(root: Path) -> Path:
    video = root / "videos" / "s.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"\x00")
    return video


def test_list_parts_is_contiguous(tmp_path: Path) -> None:
    mod = _load()
    frames = tmp_path / "frames"
    for index in (1, 2, 3):
        (frames / f"s_p{index}").mkdir(parents=True)
    assert [p.name for p in mod.list_parts(frames, "s")] == ["s_p1", "s_p2", "s_p3"]
    (frames / "s_p5").mkdir()
    assert [p.name for p in mod.list_parts(frames, "s")] == ["s_p1", "s_p2", "s_p3"]


def test_dry_run_extracts_when_no_parts(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--out-root", str(tmp_path / "odom"), "--dry-run",
    ])

    assert mod.main() == 0
    assert len(calls) == 1
    joined = " ".join(calls[0])
    assert "extract_frames.py" in joined
    assert "--split-size" in calls[0]


def test_dry_run_plans_teacher_odometry_and_stitch(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    frames = tmp_path / "frames"
    for index in (1, 2):
        (frames / f"s_p{index}").mkdir(parents=True)

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(frames),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--max-segment-frames", "24",
        "--segment-overlap", "60",
        "--dry-run",
    ])

    assert mod.main() == 0
    joined = [" ".join(cmd) for cmd in calls]
    assert sum("run_teacher.py" in cmd for cmd in joined) == 2
    assert sum("convert_v2_npz.py" in cmd for cmd in joined) == 2
    assert sum("run_odometry.py" in cmd for cmd in joined) == 2
    assert any("stitch_trajectories.py" in cmd for cmd in joined)
    assert all("--max-segment-frames 24" in cmd for cmd in joined if "run_odometry" in cmd)
    odom_cmds = [cmd for cmd in calls if "run_odometry.py" in " ".join(cmd)]
    for index, cmd in enumerate(odom_cmds, 1):
        assert "--images" in cmd and "--gt-shard" in cmd
        assert cmd[cmd.index("--images") + 1] == str(frames / f"s_p{index}")
        assert cmd[cmd.index("--gt-shard") + 1] == str(tmp_path / "processed" / f"s_p{index}.npz")
        assert "--shard" not in cmd, "模型输入必须是 raw frames，shard 只能作为 --gt-shard"
    # 默认必须走官方 Uniform320：不显式覆盖教师关键帧参数
    teacher_cmds = [cmd for cmd in calls if "run_teacher.py" in " ".join(cmd)]
    assert all("--keyframe-interval" not in cmd for cmd in teacher_cmds)
    assert all("--max-frames" not in cmd for cmd in teacher_cmds)


def test_undetectable_overlap_requires_explicit_value(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    frames = tmp_path / "frames"
    for index in (1, 2):
        (frames / f"s_p{index}").mkdir(parents=True)

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(frames),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--dry-run",
    ])

    try:
        mod.main()
    except SystemExit as exc:
        assert "segment-overlap" in str(exc)
    else:
        raise AssertionError("undetectable overlap must not silently fall back to 8")
    assert calls == []


def test_whole_mode_extracts_without_split(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--out-root", str(tmp_path / "odom"),
        "--whole", "--dry-run",
    ])

    assert mod.main() == 0
    assert len(calls) == 1
    assert "extract_frames.py" in " ".join(calls[0])
    assert "--split-size" not in calls[0]


def test_whole_mode_uses_existing_frames_and_skips_stitch(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    whole = tmp_path / "frames" / "s"
    whole.mkdir(parents=True)
    (whole / "000001.jpg").write_bytes(b"\x00")

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--whole", "--dry-run",
    ])

    assert mod.main() == 0
    joined = [" ".join(cmd) for cmd in calls]
    assert not any("extract_frames.py" in cmd for cmd in joined)
    assert sum("run_teacher.py" in cmd for cmd in joined) == 1
    assert sum("run_odometry.py" in cmd for cmd in joined) == 1
    assert not any("stitch_trajectories.py" in cmd for cmd in joined)
    odom = next(cmd for cmd in calls if "run_odometry.py" in " ".join(cmd))
    assert str(tmp_path / "odom" / "s") in odom
    # 教师路径只生成一张最终对比图 teacher_vs_model.png（不再重复生成 trajectory.png）
    assert "--plot" not in odom
    assert "--images" in odom and "--gt-shard" in odom
    assert odom[odom.index("--images") + 1] == str(whole)
    assert odom[odom.index("--gt-shard") + 1] == str(tmp_path / "processed" / "s.npz")
    assert "--shard" not in odom


def test_residual_teacher_output_is_overwritten(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    whole = tmp_path / "frames" / "s"
    whole.mkdir(parents=True)
    (whole / "000001.jpg").write_bytes(b"\x00")
    (tmp_path / "teacher" / "outputs" / "s").mkdir(parents=True)

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--teacher-repo", str(tmp_path / "teacher"),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--whole", "--dry-run",
    ])

    assert mod.main() == 0
    teacher = next(cmd for cmd in calls if "run_teacher.py" in " ".join(cmd))
    assert "--overwrite" in teacher


def test_detect_overlap_from_frame_content(tmp_path: Path) -> None:
    """旧 300/8 分片与新 1024/60 分片共存时，必须按帧内容识别真实重叠。"""
    mod = _load()
    prev = tmp_path / "p1"
    nxt = tmp_path / "p2"
    prev.mkdir()
    nxt.mkdir()
    frames = [f"frame-{i:03d}".encode() for i in range(20)]
    for index, payload in enumerate(frames):
        (prev / f"{index + 1:06d}.jpg").write_bytes(payload)
    # 下一段开头 5 帧是上一段结尾 5 帧的拷贝，然后才是新帧
    for index, payload in enumerate(frames[-5:] + [b"new"]):
        (nxt / f"{index + 1:06d}.jpg").write_bytes(payload)

    assert mod.detect_overlap(prev, nxt) == 5


def test_detect_overlap_returns_none_without_shared_frames(tmp_path: Path) -> None:
    mod = _load()
    prev = tmp_path / "p1"
    nxt = tmp_path / "p2"
    prev.mkdir()
    nxt.mkdir()
    for index in range(10):
        (prev / f"{index + 1:06d}.jpg").write_bytes(f"a{index}".encode())
        (nxt / f"{index + 1:06d}.jpg").write_bytes(f"b{index}".encode())

    assert mod.detect_overlap(prev, nxt) is None


def test_teacher_keyframe_override_is_explicit(tmp_path: Path, monkeypatch) -> None:
    """做 A/B 时才允许覆盖教师关键帧策略，且必须原样透传。"""
    mod = _load()
    video = _make_video(tmp_path)
    whole = tmp_path / "frames" / "s"
    whole.mkdir(parents=True)
    (whole / "000001.jpg").write_bytes(b"\x00")

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--whole", "--dry-run",
        "--teacher-keyframe-interval", "1",
        "--teacher-max-frames", "900",
    ])

    assert mod.main() == 0
    teacher = next(cmd for cmd in calls if "run_teacher.py" in " ".join(cmd))
    assert "--keyframe-interval" in teacher and "1" in teacher
    assert "--max-frames" in teacher and "900" in teacher


def test_whole_mode_plans_compare_plot_from_same_run(tmp_path: Path, monkeypatch, capsys) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    whole = tmp_path / "frames" / "s"
    whole.mkdir(parents=True)
    (whole / "000001.jpg").write_bytes(b"\x00")

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--whole", "--dry-run",
    ])

    assert mod.main() == 0
    out = capsys.readouterr().out
    model_arg = f"model={tmp_path / 'odom' / 's' / 'trajectory.npz'}"
    gt_arg = f"teacher pseudo-GT={tmp_path / 'processed' / 's.npz'}"
    assert "plot_trajectory.py" in out
    assert model_arg in out and gt_arg in out
    assert out.index(model_arg) < out.index(gt_arg)  # model blue first, teacher orange second
    assert "--reference teacher pseudo-GT" in out
    assert str(tmp_path / "odom" / "s" / "teacher_vs_model.png") in out
    assert str(tmp_path / "odom" / "s" / "teacher_vs_model.json") in out


def test_multisegment_mode_uses_stitched_gt_for_compare_plot(tmp_path: Path, monkeypatch, capsys) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    frames = tmp_path / "frames"
    for index in (1, 2):
        part = frames / f"s_p{index}"
        part.mkdir(parents=True)
        (part / "000001.jpg").write_bytes(b"\x00")

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(frames),
        "--shard-dir", str(tmp_path / "processed"),
        "--out-root", str(tmp_path / "odom"),
        "--segment-overlap", "60", "--dry-run",
    ])

    assert mod.main() == 0
    out = capsys.readouterr().out
    stitch = next(cmd for cmd in calls if "stitch_trajectories.py" in " ".join(cmd))
    assert "--gt-inputs" in stitch
    assert "--plot" not in stitch
    model_arg = f"model={tmp_path / 'odom' / 's' / 'trajectory.npz'}"
    gt_arg = f"teacher pseudo-GT={tmp_path / 'odom' / 's' / 'trajectory_gt.npz'}"
    assert model_arg in out and gt_arg in out
    assert out.index(model_arg) < out.index(gt_arg)



def test_existing_teacher_output_and_shard_is_overwritten_on_rerun(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    whole = tmp_path / "frames" / "s"
    whole.mkdir(parents=True)
    (whole / "000001.jpg").write_bytes(b"\x00")
    shard_dir = tmp_path / "processed"
    shard_dir.mkdir()
    (shard_dir / "s.npz").write_bytes(b"\x00")
    (tmp_path / "teacher" / "outputs" / "s").mkdir(parents=True)

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--teacher-repo", str(tmp_path / "teacher"),
        "--shard-dir", str(shard_dir),
        "--out-root", str(tmp_path / "odom"),
        "--whole", "--dry-run",
    ])

    assert mod.main() == 0
    teacher = next(cmd for cmd in calls if "run_teacher.py" in " ".join(cmd))
    assert "--overwrite" in teacher


def test_default_out_root_separates_teacher_outputs(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    video = _make_video(tmp_path)
    whole = tmp_path / "frames" / "s"
    whole.mkdir(parents=True)
    (whole / "000001.jpg").write_bytes(b"\x00")

    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "run", lambda cmd, dry: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "auto_odometry", str(video), "--ckpt", "ckpt.pt",
        "--frames-root", str(tmp_path / "frames"),
        "--shard-dir", str(tmp_path / "processed"),
        "--whole", "--dry-run",
    ])

    assert mod.main() == 0
    odom = next(cmd for cmd in calls if "run_odometry.py" in " ".join(cmd))
    assert str(Path("outputs/odom_teacher") / "s") in odom


def _pair_args(cmd: list[str]) -> dict[str, str | None]:
    """Parse ``--flag value`` / ``--flag`` tokens into a dict (values are strings)."""
    out: dict[str, str | None] = {}
    index = 2  # skip python executable + script path
    while index < len(cmd):
        token = cmd[index]
        if token.startswith("--"):
            if index + 1 < len(cmd) and not cmd[index + 1].startswith("--"):
                out[token] = cmd[index + 1]
                index += 2
            else:
                out[token] = None
                index += 1
        else:
            index += 1
    return out


def _model_inference_args(cmd: list[str]) -> dict[str, str | None]:
    args = _pair_args(cmd)
    # Post-inference-only options (output destination / GT source / plotting).
    for key in ("--out-dir", "--gt-shard", "--plot", "--plot-name"):
        args.pop(key, None)
    return args


def test_auto_and_video_wrappers_build_identical_model_inference_args(tmp_path: Path) -> None:
    """同一视频/权重/内参/尺度配置下，两条流程送给 run_odometry 的模型推理参数必须完全一致。"""
    auto_mod = _load_video_module("video_to_odometry", "video_to_odometry.py")
    auto = _load()
    common = dict(
        ckpt=tmp_path / "best.pt",
        model_config=tmp_path / "model.yaml",
        train_config=tmp_path / "train.yaml",
        calib=tmp_path / "calib.yaml",
        fps=10.0,
        scale_factor=1.0,
        max_segment_frames=24,
        keyframe_gating=False,
        t_base_cam=False,
    )
    auto_args = SimpleNamespace(**common)
    video_args = SimpleNamespace(**common, mode="incremental", max_frames=0, plot=True)

    frames = tmp_path / "frames" / "s"
    shard = tmp_path / "processed" / "s.npz"
    auto_cmd = auto.build_odom_cmd("python", frames, shard, tmp_path / "out_auto", auto_args)
    video_cmd = auto_mod.build_odom_cmd(
        "python", "--images", frames, tmp_path / "out_video", video_args, gt_shard=shard
    )

    assert _model_inference_args(auto_cmd) == _model_inference_args(video_cmd)


def _load_video_module(name: str, filename: str):
    script = Path(__file__).resolve().parents[1] / "scripts" / {"convert_v2_npz.py": "dataset/convert", "extract_frames.py": "dataset/frames", "run_teacher.py": "dataset/teacher", "stitch_trajectories.py": "dataset/teacher", "auto_odometry.py": "test/odometry", "video_to_odometry.py": "test/odometry"}.get(filename, "test/odometry") / filename
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_compare_plot_removes_stale_files_when_no_gt(tmp_path: Path) -> None:
    mod = _load()
    final_dir = tmp_path / "odom" / "s"
    final_dir.mkdir(parents=True)
    png, metrics = mod.compare_plot_files(final_dir)
    png.write_bytes(b"old")
    metrics.write_text("{}", encoding="utf-8")
    model = final_dir / "trajectory.npz"
    model.write_bytes(b"x")

    mod.run_compare_plot("python", final_dir, None, model, dry=False)

    assert not png.exists()
    assert not metrics.exists()
