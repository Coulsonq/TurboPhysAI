# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 optimization groups that also work without DeepCompile."""

from types import SimpleNamespace

import pytest

from turbo_physai.engine import _apply_group_overrides
from turbo_physai.engine.config import load_optimization_config, resolve_optimization_config_path
from turbo_physai.engine.definitions.registry import default_registry


@pytest.mark.parametrize("pair", [("reduce_recompute", "fused_rope"), ("gemm_layout", "kv_pacing")])
@pytest.mark.parametrize("flags", [(False, False), (False, True), (True, False), (True, True)])
def test_stage1_groups_without_compile(pair, flags):
    config = load_optimization_config(resolve_optimization_config_path(model="alpamayo2"))
    requested = {f"alpamayo2.{name}": flag for name, flag in zip(pair, flags)}
    disabled = ["alpamayo2.zero3_module_compile"]
    disabled.extend(name for name, enabled in requested.items() if not enabled)

    effective, _, _ = _apply_group_overrides(config, default_registry, (), disabled)
    enabled = {group.id for group in effective.optimization_groups if group.enabled}
    assert "alpamayo2.zero3_module_compile" not in enabled
    assert "alpamayo2.compile_cache" not in enabled
    assert {name: name in enabled for name in requested} == requested


@pytest.mark.parametrize("batch,tokens,out_dim,layout,pace", [
    (1, 5120, 1024, True, True),
    (1, 5376, 1024, False, True),
    (2, 5120, 1024, False, True),
    (1, 5376, 5120, True, False),
    (1, 5120, 25600, False, False),
])
def test_zero3_projection_conditions(batch, tokens, out_dim, layout, pace):
    torch = pytest.importorskip("torch")
    from turbo_physai.optimizations.models.alpamayo2 import gemm_layout, kv_pacing

    width = 25600 if out_dim == 5120 else 5120
    x = SimpleNamespace(ndim=3, shape=(batch, tokens, width), device="cuda", is_cuda=True, dtype=torch.bfloat16)
    w = SimpleNamespace(shape=(out_dim, width), device=x.device, dtype=x.dtype, is_contiguous=lambda: True)
    assert gemm_layout.projection_condition(x, w) is layout
    assert kv_pacing.linear_condition(x, w) is pace


def test_head_backward_layout_keeps_input_gradient(monkeypatch):
    torch = pytest.importorskip("torch")
    from turbo_physai.optimizations.models.alpamayo2 import gemm_layout

    packed = []
    original = gemm_layout._layout_mm

    def capture(a, b):
        packed.append((a.shape, b.shape))
        return original(a, b)

    monkeypatch.setattr(gemm_layout, "_layout_mm", capture)
    # Meta tensors exercise the real LM head dimensions without allocating its weights.
    dy = torch.empty(128, 155776, device="meta", dtype=torch.bfloat16)
    x = torch.empty(128, 5120, device="meta", dtype=dy.dtype)
    w = torch.empty(155776, 5120, device="meta", dtype=dy.dtype)
    with gemm_layout._HeadWeightLayout():
        dx = dy @ w
        dw = dy.t() @ x
    assert dx.shape == x.shape and dw.shape == w.shape
    assert packed == [((155776, 128), (128, 5120))]
