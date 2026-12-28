# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest

from turbo_physai.engine import _apply_group_overrides
from turbo_physai.engine.config import load_optimization_config, resolve_optimization_config_path
from turbo_physai.engine.definitions.registry import default_registry


@pytest.mark.parametrize("disabled, expected", [
    ("zero3_module_compile", {"flash_attention", "segmented_fa2"}),
    ("segmented_fa2", {"flash_attention", "zero3_module_compile"}),
    ("flash_attention", set()),
])
def test_segmentation_only_depends_on_fa2(disabled, expected):
    config = load_optimization_config(resolve_optimization_config_path(model="alpamayo2"))
    groups = {"flash_attention", "segmented_fa2", "zero3_module_compile"}
    effective, _, _ = _apply_group_overrides(config, default_registry, (), ["alpamayo2." + disabled])
    enabled = {g.id.removeprefix("alpamayo2.") for g in effective.optimization_groups if g.enabled}
    assert enabled & groups == expected


def test_separate_padding_and_samples():
    torch = pytest.importorskip("torch")
    from turbo_physai.optimizations.models.alpamayo2 import flash_attention, segmented_fa2

    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]])
    meta = segmented_fa2.segmented_metadata(mask)
    assert meta.cu_seqlens.tolist() == [0, 2, 4, 8, 9, 12]
    assert meta.cu_seqlens.dtype == torch.int32
    assert torch.equal(meta.cu_seqlens, meta.cu_seqlens_k)
    assert meta.cu_seqlens.data_ptr() != meta.cu_seqlens_k.data_ptr()

    def attention(q, k, v, attention_mask, query_length, is_causal, **kwargs):
        assert attention_mask is None and kwargs["cu_seq_lens_q"] is meta.cu_seqlens
        return q

    q = torch.ones(3, 4, 1, 1, requires_grad=True)
    forward = flash_attention.flash_metadata_wrapper(attention, {})
    out = forward(q, q, q, mask, 4, True, _alpamayo_fa_metadata=meta)
    out.sum().backward()
    assert torch.equal(out[:, :, 0, 0], mask)
    assert torch.equal(q.grad[:, :, 0, 0], mask)


def test_segmentation_requires_left_padded_fa2_prefill():
    torch = pytest.importorskip("torch")
    from turbo_physai.optimizations.models.alpamayo2.segmented_fa2 import supports_segmentation

    config = SimpleNamespace(_attn_implementation="flash_attention_2", attention_dropout=0.0)
    model = SimpleNamespace(language_model=SimpleNamespace(config=config))
    ids = torch.ones(1, 3, dtype=torch.long)
    mask = torch.tensor([[0, 1, 1]])
    assert supports_segmentation(model, ids, mask)
    assert not supports_segmentation(model, ids, torch.tensor([[1, 0, 1]]))
    assert not supports_segmentation(model, ids, torch.tensor([[1, 1, 0]]))
    assert not supports_segmentation(model, ids, mask, past_key_values=object())
    config._attn_implementation = "sdpa"
    assert not supports_segmentation(model, ids, mask)
