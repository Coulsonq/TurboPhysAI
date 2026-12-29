# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Limit temporary FP32 gradient buffers during Stage 1 ZeRO-3 updates."""

from functools import wraps

from . import IS_STAGE1


def use_zero3_subgroup(self, args, auto_find_batch_size=False):
    return IS_STAGE1 and self.is_zero3() and "sub_group_size" not in self.config["zero_optimization"]


def subgroup_wrapper(original, options):
    size = options["sub_group_size"]
    if type(size) is not int or size <= 0:
        raise ValueError("sub_group_size must be a positive integer")

    @wraps(original)
    def wrapped(self, args, auto_find_batch_size=False):
        self.config["zero_optimization"]["sub_group_size"] = size
        return original(self, args, auto_find_batch_size=auto_find_batch_size)

    return wrapped
