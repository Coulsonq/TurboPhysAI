# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Queue the next training epoch on the existing DataLoader workers."""

from functools import wraps
from weakref import ref

from accelerate.data_loader import BatchSamplerShard, DataLoaderShard, SeedableRandomSampler
from torch.utils.data import BatchSampler


class _EpochPrefetchLoader:
    """Present one finite epoch while priming the next on the same worker pool."""

    def __init__(self, loader, sampler, trainer):
        self.loader = loader
        self.sampler = sampler
        self.trainer = ref(trainer)
        self.pending = None

    def __len__(self):
        return len(self.loader)

    @property
    def __class__(self):
        # Accelerate exposes the underlying DataLoader class for isinstance checks.
        return self.loader.__class__

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "loader"), name)

    def __iter__(self):
        epoch = self.sampler.epoch
        pending = self.pending
        self.pending = None
        iterator = pending[1] if pending is not None and pending[0] == epoch else iter(self.loader)
        last_batch = len(self.loader) - 1
        for batch_index in range(last_batch + 1):
            batch = next(iterator)
            if batch_index == last_batch:
                trainer = self.trainer()
                if trainer is not None and epoch + 1 < trainer.state.num_train_epochs:
                    # Accelerate has already pulled the last CPU batch during its
                    # lookahead. Queue the next epoch while the last two batches train.
                    self.sampler.set_epoch(epoch + 1)
                    self.pending = (epoch + 1, iter(self.loader))
            yield batch


def use_epoch_prefetch(self, dataset, description, batch_size, sampler_fn=None,
                       is_training=False, dataloader_key=None):
    return (
        is_training
        and self.args.dataloader_num_workers > 0
        and self.args.dataloader_persistent_workers
        and not hasattr(dataset, "set_epoch")
    )


def dataloader_wrapper(original, options):
    @wraps(original)
    def wrapped(trainer, *args, **kwargs):
        loader = original(trainer, *args, **kwargs)
        if (
            type(loader) is DataLoaderShard
            and not loader.use_stateful_dataloader
            and loader.synchronized_generator is None
            and type(loader.batch_sampler) in (BatchSampler, BatchSamplerShard)
            and type(loader.batch_sampler.sampler) is SeedableRandomSampler
        ):
            loader.base_dataloader = _EpochPrefetchLoader(
                loader.base_dataloader, loader.batch_sampler.sampler, trainer
            )
        return loader

    return wrapped
