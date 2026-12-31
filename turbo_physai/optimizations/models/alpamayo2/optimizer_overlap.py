# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Overlap ZeRO-3 AdamW updates and moment transfers with Stage 1 DeepCompile."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import wraps

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .moment_offload import _Moments


class StreamingMoments(_Moments):
    def __init__(self, zero, base):
        # Keep the pinned blocks and step counters restored from a checkpoint.
        self.__dict__.update(vars(base))
        self.overlap = getattr(zero, "_alpamayo_optimizer_overlap", False)
        self.prefetch = getattr(zero, "_alpamayo_moment_prefetch", False)
        self.first_update = True
        self.last = max(self.plan)
        self.pending_jobs = {}
        self.futures = {}
        self.prefetched = {}
        self.prefetch_bytes = 0
        self.slots = None
        self.inflight = deque()
        self.group_by_id = {}
        self.async_groups = set()
        self.seen = set()
        self.checked_groups = set()
        language = zero.module.vlm.model.language_model
        if self.prefetch:
            self.layer_by_id = {p.ds_id: i for i, layer in enumerate(language.layers) for p in layer.parameters()}
        if self.overlap:
            self._bind_text_groups(zero, language)
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.background = torch.cuda.Stream(device=self.device)
            zero.module.vlm.model.visual.register_forward_pre_hook(self.start_updates)

    def _bind_text_groups(self, zero, language):
        # Embeddings and the visual encoder are needed before the text graph runs.
        text = {p.ds_id for p in language.parameters()} - {p.ds_id for p in language.embed_tokens.parameters()}
        head = {p.ds_id for p in zero.module.vlm.lm_head.parameters()}
        for i in sorted(self.plan, reverse=True):
            ids = {p.ds_id for p in zero.fp16_groups[i]}
            if not ids & text or not ids <= text | head:
                break
            self.async_groups.add(i)
            self.group_by_id.update(dict.fromkeys(ids & text, i))
        if not self.async_groups:
            raise RuntimeError("optimizer_overlap requires an offloaded text subgroup at the end of the ZeRO plan")

    def after_step(self):
        if self.first_update and len(self.chunks) == len(self.plan):
            self.first_update = False

    def deferred(self, i):
        return not self.first_update and i in self.async_groups

    def prepare_gradient(self, zero, i):
        flat = zero.grad_partitions_flat_buffer
        grads = zero.averaged_gradients[i]
        offset = grads[0].storage_offset() - flat.storage_offset()
        size = zero.fp16_partitioned_groups_flat[i].numel()
        grad = flat.narrow(0, offset, size)
        if self.seen is not None:
            missing = self.group_by_id.keys() - self.seen
            if missing:
                raise RuntimeError(f"DeepCompile did not gather {len(missing)} text parameters before reuse")
            self.seen = None
        if i not in self.checked_groups:
            pos = 0
            for part in grads:
                if not part.is_contiguous() or part.data_ptr() != grad.data_ptr() + pos * grad.element_size():
                    raise RuntimeError("ZeRO-3 gradient layout does not match its flat subgroup")
                pos += part.numel()
            if pos != size:
                raise RuntimeError("ZeRO-3 gradient subgroup size mismatch")
            self.checked_groups.add(i)
        self.grad = grad
        zero.averaged_gradients[i] = None

    def submit(self, zero, i):
        # Snapshot the LR before the scheduler advances at the end of this step.
        group = zero.optimizer.param_groups[zero.sub_group_to_group_id[i]]
        options = {key: group[key] for key in ("eps", "weight_decay", "maximize", "lr", "amsgrad")}
        options["beta1"], options["beta2"] = group["betas"]
        event = torch.cuda.current_stream(self.device).record_event()
        if isinstance(self.scale, torch.Tensor):
            self.scale.record_stream(self.background)
        job = (zero, i, event, self.grad, self.scale, options)
        if not self.pending_jobs and (i, len(self.chunks[i][0]) - 1) in self.prefetched:
            self.futures[i] = self.pool.submit(self._work, *job)
        else:
            self.pending_jobs[i] = job

    def start_updates(self, *args):
        for i, job in self.pending_jobs.items():
            self.futures[i] = self.pool.submit(self._work, *job)
        self.pending_jobs.clear()

    @torch.no_grad()
    def _work(self, zero, i, event, grad, scale, options):
        with torch.cuda.device(self.device), torch.cuda.stream(self.background):
            self.background.wait_event(event)
            self._stream_update(zero, i, None, (grad, scale, options))
            return self.background.record_event()

    def gate(self, param_ids):
        if self.pending_jobs:
            self.start_updates()
        if self.seen is not None:
            self.seen.update(param_ids)
        for param_id in param_ids:
            future = self.futures.pop(self.group_by_id.get(param_id), None)
            if future is not None:
                torch.cuda.current_stream(self.device).wait_event(future.result())

    def drain(self):
        """Finish all updates before checkpointing, evaluation or ending training."""
        self.start_updates()
        for future in self.futures.values():
            future.result().synchronize()
        self.futures.clear()
        self.write.synchronize()

    @torch.no_grad()
    def prime(self, target_mib):
        # Budget from the BW1000 backward profile, with 1280 MiB of workspace headroom.
        room = (47300 - 1280) * 2**20 - torch.cuda.memory_allocated(self.device)
        available = min(target_mib * 2**20 - self.prefetch_bytes, room)
        if available <= 0:
            return
        main = torch.cuda.current_stream(self.device)
        self.read.wait_stream(self.write)
        self.read.wait_stream(main)
        for i in sorted(self.chunks):
            for j, host in enumerate(self.chunks[i][0]):
                key = (i, j)
                if key in self.prefetched:
                    continue
                if host.nbytes > available:
                    return
                buf = torch.empty_like(host, device=self.device)
                with torch.cuda.stream(self.read):
                    buf.copy_(host, non_blocking=True)
                    self.prefetched[key] = (buf, self.read.record_event())
                self.prefetch_bytes += host.nbytes
                available -= host.nbytes

    def _finish_update(self, main):
        self.write.wait_stream(main)
        with torch.cuda.stream(self.write):
            for (i, j), (buf, _) in self.prefetched.items():
                self.chunks[i][0][j].copy_(buf, non_blocking=True)
                buf.record_stream(self.write)
        self.prefetched.clear()
        self.slots.record_stream(main)
        self.slots.record_stream(self.read)
        self.slots.record_stream(self.write)
        self.slots = self.pending = None
        self.inflight.clear()

    @torch.no_grad()
    def update(self, zero, i, original):
        if self.first_update:
            super().update(zero, i, original)
        elif self.deferred(i):
            self.submit(zero, i)
        else:
            self._stream_update(zero, i, original, None)

    def _stream_update(self, zero, i, original, payload):
        masters = zero.fp32_partitioned_groups_flat
        master = masters[i]
        if zero.optimizer.state.get(master):
            raise RuntimeError("Unexpected resident AdamW state for an offloaded subgroup")
        chunks, tail, steps = self.chunks[i]
        main = torch.cuda.current_stream(self.device)
        if self.slots is None:
            self.slots = torch.empty((4, 2, min(self.block, max(self.plan.values()))),
                                     device=self.device, dtype=torch.float32)
            self.pending = [None] * len(self.slots)
            self.slot = 0
            self.read.wait_stream(self.write)
            self.read.wait_stream(main)
        elif self.slot_stream != main:
            main.wait_stream(self.slot_stream)
        self.slot_stream = main

        def run_slice(start, moments, step):
            n = moments.shape[1]
            if payload is not None:
                part = master.detach().narrow(0, start, n)
                grad, scale, options = payload
                scaled = grad.narrow(0, start, n).float().mul_(scale)
                torch._foreach_add_([step], 1)
                torch._fused_adamw_([part], [scaled], [moments[0]], [moments[1]], [], [step], **options)
                return
            self._update_slice(zero, i, original, start, moments, step)

        for j, host in enumerate(chunks):
            cached = self.prefetched.get((i, j))
            if cached is not None:
                buf, ready = cached
                main.wait_event(ready)
                run_slice(j * self.block, buf, steps[j])
                continue
            slot = self.slot
            self.slot = (slot + 1) % len(self.slots)
            buf = self.slots[slot].view(-1)[:host.numel()].view_as(host)
            with torch.cuda.stream(self.read):
                if self.pending[slot] is not None:
                    self.read.wait_event(self.pending[slot])
                buf.copy_(host, non_blocking=True)
            main.wait_stream(self.read)
            run_slice(j * self.block, buf, steps[j])
            with torch.cuda.stream(self.write):
                self.write.wait_stream(main)
                host.copy_(buf, non_blocking=True)
                self.pending[slot] = self.write.record_event()
            if payload is not None:
                # Bound queued copies so the background stream cannot monopolize the HCU.
                self.inflight.append(self.pending[slot])
                if len(self.inflight) >= 3:
                    self.inflight.popleft().synchronize()
        if tail is not None:
            run_slice(self.plan[i], tail, steps[-1])
        if payload is not None:
            zero.fp16_partitioned_groups_flat[i].copy_(master)
        if i == self.last:
            self._finish_update(main)
        if not self.overlap:
            main.wait_stream(self.write)


class WaitForUpdates(TorchDispatchMode):
    def __init__(self, moments):
        super().__init__()
        self.moments = moments
        self.prefetch_op = torch.ops.dc.prefetch_params_fused.default
        self.gather_op = torch.ops.dc.allgather_param.default

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is self.prefetch_op:
            self.moments.gate(args[2])
        elif func is self.gather_op:
            self.moments.gate((args[2],))
        return func(*args, **(kwargs or {}))


class PrefetchBackward(TorchDispatchMode):
    def __init__(self, moments):
        super().__init__()
        self.moments = moments
        self.trigger = 26
        self.prefetch_op = torch.ops.dc.prefetch_params_fused.default

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is self.prefetch_op:
            layer = min((self.moments.layer_by_id.get(i, self.trigger + 1) for i in args[2]),
                        default=self.trigger + 1)
            if 0 <= layer <= self.trigger:
                self.moments.prime(2400)
                self.trigger = layer - 4
        return func(*args, **(kwargs or {}))


def optimizer_wrapper(original, options):
    @wraps(original)
    def wrapped(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if hasattr(self.optimizer, "_alpamayo_moments"):
            self.optimizer._alpamayo_optimizer_overlap = True
        return result
    return wrapped


def compile_state_wrapper(original, options):
    @wraps(original)
    def wrapped(self, engine):
        result = original(self, engine)
        if hasattr(engine.optimizer, "_alpamayo_moments"):
            engine.optimizer._alpamayo_moment_prefetch = True
        return result
    return wrapped


def configure(engine):
    zero = engine.optimizer
    if getattr(zero, "_alpamayo_optimizer_overlap", False):
        engine.tput_timer.config.synchronized = False
    elif not getattr(zero, "_alpamayo_moment_prefetch", False):
        return
    zero._alpamayo_moments = StreamingMoments(zero, zero._alpamayo_moments)


def deferred_group(*args, **kwargs):
    zero = args[0] if args else kwargs["self"]
    group = args[1] if len(args) > 1 else kwargs["sub_group_id"]
    moments = getattr(zero, "_alpamayo_moments", None)
    return isinstance(moments, StreamingMoments) and moments.deferred(group)


def prepare_wrapper(original, options):
    @wraps(original)
    def wrapped(self, sub_group_id, timer_names):
        self._alpamayo_moments.prepare_gradient(self, sub_group_id)
    return wrapped


def clip_wrapper(original, options):
    @wraps(original)
    def wrapped(self, sub_group_id, total_norm):
        scale = self.loss_scale
        if self.clip_grad > 0:
            scale = torch.clamp((total_norm / scale + 1e-6) / self.clip_grad, min=1.) * scale
        self._alpamayo_moments.scale = 1. / scale
    return wrapped


def assign_wrapper(original, options):
    @wraps(original)
    def wrapped(self, sub_group_id):
        # The background update casts the finished FP32 shard back to the BF16 flat buffer.
        return None
    return wrapped


def prefetch_boundary(*args, **kwargs):
    engine = args[0] if args else kwargs["self"]
    moments = getattr(engine.optimizer, "_alpamayo_moments", None)
    return (isinstance(moments, StreamingMoments) and moments.prefetch and not moments.first_update
            and engine.is_gradient_accumulation_boundary())


def backward_wrapper(original, options):
    @wraps(original)
    def wrapped(self, *args, **kwargs):
        moments = self.optimizer._alpamayo_moments
        if moments.prefetched:
            raise RuntimeError("Stale moment prefetch buffers at the next update")
        moments.prefetch_bytes = 0
        with PrefetchBackward(moments):
            result = original(self, *args, **kwargs)
        moments.prime(4608)
        return result
    return wrapped


def flush_boundary(*args, **kwargs):
    trainer = args[0] if args else kwargs["self"]
    control = trainer.control
    return (getattr(trainer, "deepspeed", None) is not None
            and (control.should_save or control.should_evaluate or control.should_training_stop))


def flush_wrapper(original, options):
    @wraps(original)
    def wrapped(self, *args, **kwargs):
        moments = getattr(self.deepspeed.optimizer, "_alpamayo_moments", None)
        if isinstance(moments, StreamingMoments):
            moments.drain()
        return original(self, *args, **kwargs)
    return wrapped
