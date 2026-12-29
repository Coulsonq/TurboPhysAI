# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise streaming with the installed ZeRO-3 update and checkpoint methods."""

from types import SimpleNamespace

import pytest

from turbo_physai.engine.config import load_optimization_config, resolve_optimization_config_path
from turbo_physai.engine.definitions.registry import default_registry


def test_enabled_by_default_and_independent():
    config = load_optimization_config(resolve_optimization_config_path(model="alpamayo2"))
    entry = next(g for g in config.optimization_groups if g.id == "alpamayo2.moment_offload")
    assert entry.enabled
    assert not default_registry.get_group(entry.id).depends_on


@pytest.mark.parametrize("stage1,capacity,expected", [
    (True, 64 * 1024**3, True),
    (True, 70 * 1024**3 - 1, True),
    (True, 70 * 1024**3, False),
    (True, 144 * 1024**3, False),
    (False, 64 * 1024**3, False),
])
def test_stage1_device_capacity(monkeypatch, stage1, capacity, expected):
    torch = pytest.importorskip("torch")
    pytest.importorskip("deepspeed")
    from turbo_physai.optimizations.models import alpamayo2
    from turbo_physai.optimizations.models.alpamayo2 import moment_offload, zero3_subgroup_size

    device = torch.device("cuda:3")

    def properties(actual):
        assert actual == device
        return SimpleNamespace(total_memory=capacity)

    monkeypatch.setattr(alpamayo2, "IS_STAGE1", stage1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    args = SimpleNamespace(device=device)
    config = SimpleNamespace(is_zero3=lambda: True, config={"zero_optimization": {}})
    zero = SimpleNamespace(fp32_partitioned_groups_flat=[args])
    assert zero3_subgroup_size.use_zero3_subgroup(config, args) is expected
    assert moment_offload.use_moment_offload(zero) is expected
    config.config["zero_optimization"]["sub_group_size"] = 123
    assert not zero3_subgroup_size.use_zero3_subgroup(config, args)


def test_streamed_checkpoint_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a device with fused AdamW")
    pytest.importorskip("deepspeed")
    from deepspeed.checkpoint.constants import FP32_FLAT_GROUPS, OPTIMIZER_STATE_DICT
    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3 as Zero
    from turbo_physai.optimizations.models.alpamayo2 import moment_offload as mo

    def make_zero(weights, budget):
        params = [p.clone() for p in weights]
        adam = torch.optim.AdamW([{"params": []}, {"params": [], "lr": 0.0007}], fused=True)
        zero = SimpleNamespace(optimizer=adam, fp32_partitioned_groups_flat=params,
                               sub_group_to_group_id={0: 1, 1: 0, 2: 1}, fp16_groups=[[], [], []],
                               fp16_partitioned_groups_flat=[p.bfloat16() for p in params],
                               fp16_partitioned_groups=[[p.bfloat16()] for p in params],
                               unflatten=torch._utils._unflatten_dense_tensors,
                               loss_scaler=None, dynamic_loss_scale=False,
                               overflow=False, partition_count=1, swap_optimizer=False, offload_optimizer=False,
                               zenflow=False, torch_autocast_gradscaler=None, _zero3_partition_group_metadata=lambda: None)
        zero._set_fp32_optimizer_param_groups = Zero._set_fp32_optimizer_param_groups.__get__(zero)
        zero._clear_fp32_optimizer_param_groups = Zero._clear_fp32_optimizer_param_groups.__get__(zero)
        if budget:
            mo.initialize_wrapper(lambda z: None, {"offload_mib": budget, "block_mib": 1})(zero)
        return zero

    def advance(zero, grads):
        update = Zero._optimizer_step
        if hasattr(zero, "_alpamayo_moments"):
            update = mo.step_wrapper(update, {})
        for i, (master, grad) in enumerate(zip(zero.fp32_partitioned_groups_flat, grads)):
            master.grad = grad
            update(zero, i)
        assert all(not g["params"] for g in zero.optimizer.param_groups)

    def save(zero):
        fn = Zero._rigid_state_dict
        if hasattr(zero, "_alpamayo_moments"):
            fn = mo.save_wrapper(fn, {})
        return fn(zero)

    # One fully streamed group, one partial and one resident, with a short last block.
    weights = [torch.randn(n, device="cuda") for n in (400003, 300077, 1024)]
    baseline = make_zero(weights, 0)
    streamed = make_zero(weights, 5)
    for _ in range(2):
        grads = [torch.randn_like(p) for p in weights]
        advance(baseline, grads)
        advance(streamed, grads)
    path = tmp_path / "zero.pt"
    torch.save(save(streamed), path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    resumed = make_zero(weights, 3)
    load = mo.load_wrapper(Zero._rigid_load_state_dict, {})
    load(resumed, checkpoint)
    grads = [torch.randn_like(p) for p in weights]
    for z in (baseline, streamed, resumed):
        advance(z, grads)
    expected = save(baseline)
    for z in (streamed, resumed):
        actual = save(z)
        for key in (FP32_FLAT_GROUPS, OPTIMIZER_STATE_DICT):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, check_device=False)
    bad = checkpoint[OPTIMIZER_STATE_DICT]["state"][0]
    bad.pop("exp_avg")
    with pytest.raises(ValueError, match="incompatible AdamW moments"):
        load(make_zero(weights, 5), checkpoint)
