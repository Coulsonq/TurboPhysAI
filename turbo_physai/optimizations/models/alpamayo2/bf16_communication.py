# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Use BF16 gradient communication in both Alpamayo 2 training stages."""

from functools import wraps


def bf16_communication_wrapper(original, options):
    @wraps(original)
    def wrapped(self, mixed_precision):
        self.deepspeed_config["communication_data_type"] = "bf16"
        return original(self, mixed_precision)

    return wrapped
