# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Select attention backends and pass prepared variable-length boundaries to FA2."""

from functools import wraps
from threading import local
from typing import NamedTuple

import torch

from . import TRAINING_STAGE


def flash_attention_wrapper(original, options):
    @wraps(original)
    def wrapped(model, config, training_stage="vlm"):
        if training_stage != TRAINING_STAGE:
            raise ValueError(f"ALPAMAYO2_STAGE selects {TRAINING_STAGE}, got {training_stage}")
        # Transformers propagates the parent backend to every nested config.
        config._attn_implementation = "flash_attention_2"
        if training_stage == "expert":
            config.expert_config._attn_implementation = "sdpa"
        return original(model, config, training_stage)

    return wrapped


_region = local()


def _run_region(model, *args, **kwargs):
    # This scope is outside torch.compile. Missing metadata must not select ordinary FA2.
    previous = getattr(_region, "active", False)
    _region.active = True
    try:
        return model._alpamayo_compiled_region(model, *args, **kwargs)
    finally:
        _region.active = previous


class AttentionMetadata(NamedTuple):
    indices: torch.Tensor | None
    cu_seqlens: torch.Tensor
    max_length: int
    cu_seqlens_k: torch.Tensor
    valid: torch.Tensor | None = None


def flash_metadata_condition(*args, **kwargs):
    return "_alpamayo_fa_metadata" in kwargs or getattr(_region, "active", False)


def flash_metadata_wrapper(original, options):
    """Use original vendor FA; move only padding/scalar preparation out of graphs."""
    @wraps(original)
    def wrapped(q, k, v, attention_mask, query_length, is_causal, *args,
                _alpamayo_fa_metadata=None, **kwargs):
        meta = _alpamayo_fa_metadata
        if meta is None:
            raise RuntimeError("Alpamayo 2 FlashAttention requires per-batch attention metadata")
        kwargs.update(position_ids=None, cu_seq_lens_q=meta.cu_seqlens,
            cu_seq_lens_k=meta.cu_seqlens_k, max_length_q=meta.max_length, max_length_k=meta.max_length)
        if meta.indices is None:
            output = original(q, k, v, None, query_length, is_causal, *args, **kwargs)
            if meta.valid is not None:
                output = output.masked_fill(~meta.valid[..., None, None], 0)
            return output
        shape = q.shape
        q = q.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        k = k.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        v = v.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        output = original(q, k, v, None, query_length, is_causal, *args, **kwargs)
        flat = output.reshape(-1, shape[-2], shape[-1])
        return flat.new_zeros((shape[0] * shape[1], shape[-2], shape[-1])).index_copy(
            0, meta.indices, flat).reshape(shape)
    return wrapped
