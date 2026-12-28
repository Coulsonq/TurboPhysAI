# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Segment each VLM sample into a padding prefix and a causal text suffix."""

from functools import wraps

import torch

from .flash_attention import AttentionMetadata


def supports_segmentation(self, input_ids=None, attention_mask=None, position_ids=None,
                          past_key_values=None, inputs_embeds=None, *args, **kwargs):
    config = self.language_model.config
    inputs = inputs_embeds if inputs_embeds is not None else input_ids
    return (
        config._attn_implementation == "flash_attention_2" and config.attention_dropout == 0
        and past_key_values is None and inputs is not None and isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2 and attention_mask.shape == inputs.shape[:2]
        and attention_mask.device == inputs.device
        and not any(key in kwargs for key in ("cu_seq_lens_q", "cu_seq_lens_k"))
        and not bool((attention_mask[:, 1:] < attention_mask[:, :-1]).any())
    )


def segmented_metadata(mask):
    valid = mask.bool()
    width = mask.shape[1]
    ends = torch.arange(1, mask.shape[0] + 1, device=mask.device, dtype=torch.int32) * width
    starts = ends - valid.sum(-1, dtype=torch.int32)
    boundaries = torch.stack((starts, ends), dim=1).flatten()
    # Full and empty rows contribute one segment each. FA2 needs distinct Q/K tensors.
    cu = torch.nn.functional.pad(boundaries, (1, 0)).unique_consecutive()
    return AttentionMetadata(None, cu, width, cu.clone(), valid)


def vlm_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(self, input_ids=None, attention_mask=None, *args, **kwargs):
        # Keep the original mask for multimodal position IDs. Only text FA2 consumes the boundaries.
        kwargs["_alpamayo_fa_metadata"] = segmented_metadata(attention_mask)
        return original(self, input_ids, attention_mask, *args, **kwargs)
    return wrapped
