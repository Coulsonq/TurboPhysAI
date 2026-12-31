# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stream ZeRO-3 AdamW moments through two device buffers, keeping updates on HCU."""

from functools import wraps

import torch
from deepspeed.checkpoint.constants import FP32_FLAT_GROUPS, OPTIMIZER_STATE_DICT

from . import small_memory_stage1

_MOMENTS = ("exp_avg", "exp_avg_sq")


def use_moment_offload(self):
    return small_memory_stage1(self.fp32_partitioned_groups_flat[0].device)


def has_offloaded_moments(self, *args, **kwargs):
    return hasattr(self, "_alpamayo_moments")


def _plan(masters, budget):
    """Offload the largest subgroups first, allowing one partial subgroup."""
    sizes = [p.numel() for p in masters]
    plan = {}
    for i in sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True):
        if not budget or not sizes[i]:
            break
        plan[i] = min(sizes[i], budget)
        budget -= plan[i]
    return plan


def _check_groups(groups):
    if any(not g.get("fused") or g.get("amsgrad") or g.get("differentiable") for g in groups):
        raise ValueError("moment_offload requires fused AdamW without AMSGrad or differentiable updates")


class _Moments:
    def __init__(self, zero, budget, block):
        if zero.offload_optimizer or zero.swap_optimizer:
            raise ValueError("moment_offload cannot be combined with ZeRO optimizer offload")
        if not isinstance(zero.optimizer, torch.optim.AdamW) or zero.torch_autocast_gradscaler or zero.zenflow:
            raise ValueError("moment_offload requires torch.optim.AdamW without GradScaler or ZenFlow")
        _check_groups(zero.optimizer.param_groups)
        masters = zero.fp32_partitioned_groups_flat
        self.device = masters[0].device
        if any(not p.is_cuda or p.device != self.device or p.dtype != torch.float32
               or p.ndim != 1 or not p.is_contiguous() for p in masters):
            raise ValueError("moment_offload requires flat FP32 ZeRO-3 master weights on one device")
        self.plan = _plan(masters, budget)
        self.block = block
        self.read = torch.cuda.Stream(device=self.device)
        self.write = torch.cuda.Stream(device=self.device)
        self.chunks = {}

    def _split(self, i, p, saved=None):
        """Keep two pinned moments per block and an optional device-resident tail."""
        count = self.plan[i]
        chunks = []
        for start in range(0, count, self.block):
            n = min(count - start, self.block)
            host = torch.empty((2, n), dtype=torch.float32, device="cpu", pin_memory=True)
            if saved is not None:
                for dst, key in zip(host, _MOMENTS):
                    dst.copy_(saved[key][start:start + n])
            chunks.append(host)
        tail = None
        if count < p.numel():
            tail = torch.empty((2, p.numel() - count), dtype=p.dtype, device=p.device)
            if saved is None:
                tail.zero_()
            else:
                for dst, key in zip(tail, _MOMENTS):
                    dst.copy_(saved[key][count:])
        steps = torch.zeros(len(chunks) + int(tail is not None), device=p.device, dtype=torch.float32)
        if saved is not None:
            steps.copy_(saved["step"].expand_as(steps))
        self.chunks[i] = (chunks, tail, steps)

    def _update_slice(self, zero, i, original, start, moments, step):
        masters = zero.fp32_partitioned_groups_flat
        p = masters[i]
        n = moments.shape[1]
        part = p.detach().narrow(0, start, n)
        part.grad = p.grad.narrow(0, start, n)
        masters[i] = part
        zero.optimizer.state[part] = dict(step=step, exp_avg=moments[0], exp_avg_sq=moments[1])
        try:
            original(zero, i)
        finally:
            masters[i] = p
            zero.optimizer.state.pop(part, None)
            zero.optimizer.param_groups[zero.sub_group_to_group_id[i]]["params"] = []

    @torch.no_grad()
    def update(self, zero, i, original):
        masters = zero.fp32_partitioned_groups_flat
        p = masters[i]
        if zero.optimizer.state.get(p):
            raise RuntimeError("Unexpected resident AdamW state for an offloaded subgroup")
        first = i not in self.chunks
        if first:
            self._split(i, p)
        chunks, tail, steps = self.chunks[i]
        main = torch.cuda.current_stream(p.device)
        slots = torch.empty((2, 2, min(self.block, self.plan[i])), device=p.device, dtype=p.dtype)
        self.read.wait_stream(main)
        pending = [None, None]

        try:
            for j, host in enumerate(chunks):
                slot = j % 2
                buf = slots[slot].view(-1)[:host.numel()].view_as(host)
                with torch.cuda.stream(self.read):
                    if pending[slot] is not None:
                        self.read.wait_event(pending[slot])
                    if first:
                        buf.zero_()
                    else:
                        buf.copy_(host, non_blocking=True)
                main.wait_stream(self.read)
                self._update_slice(zero, i, original, j * self.block, buf, steps[j])
                with torch.cuda.stream(self.write):
                    self.write.wait_stream(main)
                    host.copy_(buf, non_blocking=True)
                    pending[slot] = self.write.record_event()
            if tail is not None:
                self._update_slice(zero, i, original, self.plan[i], tail, steps[-1])
        finally:
            # Both streams must finish before the allocator can reuse these slots.
            main.wait_stream(self.read)
            main.wait_stream(self.write)

    def drain(self):
        self.write.synchronize()

    def packed(self, i):
        chunks, tail, steps = self.chunks[i]
        counters = steps.cpu()
        if not counters.eq(counters[0]).all():
            raise RuntimeError("AdamW block step counters diverged")
        parts = chunks if tail is None else [*chunks, tail.cpu()]
        state = {"step": counters[0].clone()}
        for row, key in enumerate(_MOMENTS):
            state[key] = torch.cat([part[row] for part in parts])
        return state


def initialize_wrapper(original, options):
    budget = options.get("offload_mib", 30794)
    block = options.get("block_mib", 128)
    if any(type(n) is not int or n <= 0 for n in (budget, block)):
        raise ValueError("offload_mib and block_mib must be positive integers")

    @wraps(original)
    def initialize(self):
        # Each element has two FP32 moments (8 bytes).
        self._alpamayo_moments = _Moments(self, budget * 2**17, block * 2**17)
        return original(self)

    return initialize


def step_wrapper(original, options):
    @wraps(original)
    def step(self, sub_group_id):
        moments = self._alpamayo_moments
        if sub_group_id in moments.plan:
            return moments.update(self, sub_group_id, original)
        return original(self, sub_group_id)

    return step


def _state_ids(zero, optimizer):
    # ZeRO packs master weights by optimizer param group, not by subgroup size.
    ids = [iter(group["params"]) for group in optimizer["param_groups"]]
    return [next(ids[zero.sub_group_to_group_id[i]]) for i in range(len(zero.fp32_partitioned_groups_flat))]


def save_wrapper(original, options):
    @wraps(original)
    def save(self):
        moments = self._alpamayo_moments
        moments.drain()
        checkpoint = original(self)
        optimizer = checkpoint[OPTIMIZER_STATE_DICT]
        ids = _state_ids(self, optimizer)
        for i in moments.chunks:
            optimizer["state"][ids[i]] = moments.packed(i)
        return checkpoint

    return save


def load_wrapper(original, options):
    @wraps(original)
    def load(self, state_dict, load_optimizer_states=True):
        self._alpamayo_moments.drain()
        if not load_optimizer_states:
            return original(self, state_dict, load_optimizer_states=False)
        masters = self.fp32_partitioned_groups_flat
        if [p.shape for p in state_dict[FP32_FLAT_GROUPS]] != [p.shape for p in masters]:
            raise ValueError("moment_offload requires the same ZeRO-3 partition and subgroup layout")
        optimizer = state_dict[OPTIMIZER_STATE_DICT]
        _check_groups(optimizer["param_groups"])
        ids = _state_ids(self, optimizer)
        moments = self._alpamayo_moments
        # Remove the host portion before AdamW.load_state_dict casts tensors to HCU.
        states = dict(optimizer["state"])
        selected = {}
        if states:
            for i in moments.plan:
                saved = states.pop(ids[i], None)
                if (not saved or set(saved) != {"step", *_MOMENTS}
                        or saved["step"].numel() != 1
                        or any(saved[k].shape != masters[i].shape or saved[k].dtype != torch.float32
                               for k in _MOMENTS)):
                    raise ValueError(f"Missing or incompatible AdamW moments for ZeRO-3 subgroup {i}")
                selected[i] = saved
        checkpoint = {**state_dict, OPTIMIZER_STATE_DICT: {**optimizer, "state": states}}
        result = original(self, checkpoint, load_optimizer_states=True)
        moments.chunks.clear()
        for i, saved in selected.items():
            moments._split(i, masters[i], saved)
        return result

    return load
