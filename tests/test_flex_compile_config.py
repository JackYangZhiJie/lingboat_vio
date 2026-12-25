"""compiled_flex_attention must use dynamic compilation (curriculum changes shapes).

Regression guard for the late-training OOM where Dynamo exhausted
``cache_size_limit`` and silently fell back to eager flex_attention, which
materialises the full LxL score matrix.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torch.nn.attention.flex_attention")


def test_compiled_flex_attention_is_dynamic(monkeypatch: pytest.MonkeyPatch) -> None:
    import lingbot_mono_vo.models.gct_small_vo as mod

    monkeypatch.setattr(mod, "_COMPILED_FLEX_ATTENTION", None)
    seen: dict[str, object] = {}

    def fake_compile(fn, **kwargs):
        seen.update(kwargs)
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    fn = mod.compiled_flex_attention()
    assert callable(fn)
    assert seen.get("dynamic") is True
    import torch._dynamo as dynamo

    assert dynamo.config.cache_size_limit >= 64
