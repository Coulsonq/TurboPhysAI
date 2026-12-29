# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Disable transparent huge pages in each Alpamayo training rank before device setup."""

import ctypes
from functools import wraps

PR_SET_THP_DISABLE = 41


def training_arguments_wrapper(original, options):
    @wraps(original)
    def wrapped(self):
        # Linux applies this policy to the current process and its future workers.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_THP_DISABLE")
        return original(self)

    return wrapped
