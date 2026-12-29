# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Limit temporary FP32 gradient buffers during Stage 1 ZeRO-3 updates."""

from functools import wraps

from . import small_memory_stage1


def use_zero3_subgroup(self, args, auto_find_batch_size=False):
    return (
        self.is_zero3()
        and "sub_group_size" not in self.config["zero_optimization"]
        and small_memory_stage1(args.device)
    )


def subgroup_wrapper(original, options):
    @wraps(original)
    def wrapped(self, args, auto_find_batch_size=False):
        self.config["zero_optimization"]["sub_group_size"] = 134217728
        return original(self, args, auto_find_batch_size=auto_find_batch_size)

    return wrapped
