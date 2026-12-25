"""Tests for shard-sticky batch sampling and training data-pipeline config."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

from lingbot_mono_vo.data.dataset import ShardStickyBatchSampler


def _runs(values: list[int]) -> list[int]:
    lengths: list[int] = []
    for v in values:
        if not lengths or v != values[sum(lengths) - 1]:
            lengths.append(1)
        else:
            lengths[-1] += 1
    return lengths


def test_sticky_sampler_groups_same_shard_into_batches_and_covers_all() -> None:
    sampler = ShardStickyBatchSampler(
        5, 2, num_workers=2, samples_per_shard=4, shuffle=True, seed=0
    )
    batches = list(sampler)
    assert len(batches) == len(sampler) == 12  # 2 lanes x ceil(5/2)=3 visits x 2 batches
    assert all(len(b) == 2 and b[0] == b[1] for b in batches)
    flat = [i for b in batches for i in b]
    counts = Counter(flat)
    # every shard is visited at least once (each visit = samples_per_shard samples)
    assert set(counts) == set(range(5))
    assert all(c % 4 == 0 for c in counts.values())

    # DataLoader assigns batch i to worker i % 2. Each worker lane must see long
    # runs of the same shard (one run per shard visit) instead of random switches.
    for lane in (0, 1):
        lane_shards = [b[0] for idx, b in enumerate(batches) if idx % 2 == lane]
        runs = _runs(lane_shards)
        assert all(length % 2 == 0 for length in runs)  # batches_per_shard == 2
        assert len(runs) <= 3  # ceil(5/2) shard visits per lane
        assert len(lane_shards) == 6


def test_sticky_sampler_single_worker_and_epoch_changes_order() -> None:
    sampler = ShardStickyBatchSampler(
        5, 2, num_workers=0, samples_per_shard=4, shuffle=True, seed=1
    )
    assert len(sampler) == 10
    first = list(sampler)
    second = list(sampler)
    assert all(b[0] == b[1] for b in first)
    assert [b[0] for b in first] != [b[0] for b in second]  # new permutation per epoch


def test_train_config_uses_sticky_sampling_and_higher_chunk_under_cap() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "train_distill.yaml").read_text(encoding="utf-8"))
    assert cfg["hardware"]["max_vram_gb"] == 14
    assert cfg["hardware"]["use_compiled_flex_attention"] is True
    assert int(cfg["data"]["samples_per_shard"]) >= 32
    assert int(cfg["curriculum"]["stage1"]["backbone_frame_chunk_size"]) >= 64
    assert int(cfg["curriculum"]["stage2"]["backbone_frame_chunk_size"]) == 16
