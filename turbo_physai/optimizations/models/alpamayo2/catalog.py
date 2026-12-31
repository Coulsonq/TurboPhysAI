# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Alpamayo 2 optimization declarations."""

from turbo_physai.engine.definitions import group, replace, wrap

from . import IS_STAGE1


DISABLE_THP = group(
    "alpamayo2.disable_thp",
    wrap(
        target="alpamayo2_sft.trainer.TrainingArguments.__post_init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.disable_thp.training_arguments_wrapper",
    ),
)


ZERO3_SUBGROUP = group(
    "alpamayo2.zero3_subgroup",
    wrap(
        target="transformers.integrations.deepspeed.HfTrainerDeepSpeedConfig.trainer_config_process",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_subgroup_size.subgroup_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.zero3_subgroup_size.use_zero3_subgroup",
    ),
)


RESUME_SAMPLER_EPOCH = group(
    "alpamayo2.resume_sampler_epoch",
    wrap(
        target="transformers.trainer.skip_first_batches",
        replacement="turbo_physai.optimizations.models.alpamayo2.resume_sampler_epoch.skip_first_batches_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.resume_sampler_epoch.supports_sampler_epoch",
    ),
)


DATALOADER_PADDING_CROP = group(
    "alpamayo2.padding_crop",
    wrap(
        target="alpamayo2_sft.trainer.Alpamayo2SuperTrainer.get_train_dataloader",
        replacement="turbo_physai.optimizations.models.alpamayo2.padding_crop.train_dataloader_wrapper",
    ),
)


EPOCH_PREFETCH = group(
    "alpamayo2.epoch_prefetch",
    wrap(
        target="alpamayo2_sft.trainer.Alpamayo2SuperTrainer._get_dataloader",
        replacement="turbo_physai.optimizations.models.alpamayo2.epoch_prefetch.dataloader_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.epoch_prefetch.use_epoch_prefetch",
    ),
)


FLASH_ATTENTION = group(
    "alpamayo2.flash_attention",
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.flash_attention.flash_attention_wrapper",
    ),
    wrap(
        target="transformers.modeling_flash_attention_utils._flash_attention_forward",
        aliases=("transformers.integrations.flash_attention._flash_attention_forward",),
        replacement="turbo_physai.optimizations.models.alpamayo2.flash_attention.flash_metadata_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.flash_attention.flash_metadata_condition",
    ),
)


SEGMENTED_FA2 = group(
    "alpamayo2.segmented_fa2",
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.segmented_fa2.vlm_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.segmented_fa2.supports_segmentation",
    ),
    depends_on=("alpamayo2.flash_attention",),
)


BF16_COMMUNICATION = group(
    "alpamayo2.bf16_communication",
    wrap(
        target="accelerate.utils.dataclasses.DeepSpeedPlugin.set_mixed_precision",
        replacement="turbo_physai.optimizations.models.alpamayo2.bf16_communication.bf16_communication_wrapper",
    ),
)


ZERO3_MODULE_COMPILE = group(
    "alpamayo2.zero3_module_compile",
    wrap(
        target="deepspeed.compile.patch_fake_tensor.patch_fake_tensor",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_compat.skip_native_patch_wrapper",
        aliases=("deepspeed.compile.init_z3.patch_fake_tensor",),
    ),
    wrap(
        target="torch._dynamo.variables.builder.wrap_to_fake_tensor_and_record",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_compat.fake_record_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_compat.fake_tensor_condition",
    ),
    wrap(
        target="torch._dynamo.guards.GuardBuilder.TENSOR_MATCH",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_compat.tensor_match_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_compat.tensor_match_condition",
    ),
    wrap(
        target="torch._subclasses.fake_tensor.FakeTensorMode.from_tensor",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_compat.fake_from_tensor_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_compat.fake_from_tensor_condition",
    ),
    wrap(
        target="deepspeed.compile.list_schedule.get_node_requirements",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_compat.node_requirements_wrapper",
    ),
    wrap(
        target="torch._inductor.codegen.triton.TritonKernel.codegen_kernel",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.reduction_codegen_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_main.reduction_codegen_condition",
    ),
    wrap(
        target="deepspeed.compile.init_z3._allow_dynamo_dynamic_parameter_shapes_for_z3",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_compat.static_parameter_policy_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.config.DeepSpeedConfig.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.deepspeed_config_wrapper",
    ),
    wrap(
        target="accelerate.accelerator.Accelerator._prepare_deepspeed",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.accelerator_prepare_wrapper",
    ),
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.compile",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.root_compile_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.engine_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_main.engine_condition",
    ),
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.step",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.engine_step_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_main.engine_condition",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.vision_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_prepare.compiled_module_condition",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.text_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_prepare.compiled_module_condition",
    ),
    wrap(
        target="transformers.modeling_flash_attention_utils.lazy_import_flash_attention",
        aliases=("transformers.modeling_utils.lazy_import_flash_attention",),
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.flash_import_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_prepare.flash_import_condition",
    ),
    wrap(
        target="torch.nn.modules.sparse.Embedding.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.parameter_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_prepare.parameter_condition",
    ),
    wrap(
        target="torch.nn.modules.linear.Linear.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.parameter_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_prepare.parameter_condition",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextModel._deepstack_process",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.deepstack_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_prepare.compiled_module_condition",
    ),
    depends_on=("alpamayo2.flash_attention",),
)


COMPILE_CACHE = group(
    "alpamayo2.compile_cache",
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.register_compile_pass",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_cache.registration_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_cache.registration_condition",
    ),
    wrap(
        target="deepspeed.compile.backend.run_opt_passes",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_cache.pass_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_cache.pass_condition",
    ),
    wrap(
        target="deepspeed.compile.passes.zero3_compile.add_z3_gather_release",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_cache.gather_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_cache.gather_condition",
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)


LM_HEAD = group(
    "alpamayo2.lm_head",
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.set_training_stage",
        replacement="turbo_physai.optimizations.models.alpamayo2.lm_head.set_training_stage_wrapper",
    ),
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.lm_head.forward_wrapper",
        runtime_condition=(
            "turbo_physai.optimizations.models.alpamayo2.lm_head.supports_lm_head"
            if IS_STAGE1 else None
        ),
    ),
)


MOMENT_OFFLOAD = group(
    "alpamayo2.moment_offload",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.initialize_optimizer_states",
        replacement="turbo_physai.optimizations.models.alpamayo2.moment_offload.initialize_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.moment_offload.use_moment_offload",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._optimizer_step",
        replacement="turbo_physai.optimizations.models.alpamayo2.moment_offload.step_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.moment_offload.has_offloaded_moments",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._rigid_state_dict",
        replacement="turbo_physai.optimizations.models.alpamayo2.moment_offload.save_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.moment_offload.has_offloaded_moments",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._rigid_load_state_dict",
        replacement="turbo_physai.optimizations.models.alpamayo2.moment_offload.load_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.moment_offload.has_offloaded_moments",
    ),
)


GEMM_LAYOUT = group(
    "alpamayo2.gemm_layout",
    replace(
        target="deepspeed.runtime.zero.linear.LinearFunctionForZeroStage3.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.gemm_layout.projection_forward",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.gemm_layout.projection_condition",
    ),
    wrap(
        target="deepspeed.runtime.zero.linear.LinearFunctionForZeroStage3.backward",
        replacement="turbo_physai.optimizations.models.alpamayo2.gemm_layout.head_backward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.gemm_layout.head_backward_condition",
    ),
    wrap(
        target="deepspeed.compile.inductor._patch_deepcompile_aot_kwargs",
        replacement="turbo_physai.optimizations.models.alpamayo2.gemm_layout.compiler_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.gemm_layout.single_sample_condition",
    ),
)


FUSED_ROPE = group(
    "alpamayo2.fused_rope",
    replace(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.apply_rotary_pos_emb",
        replacement="turbo_physai.optimizations.models.alpamayo2.fused_rope.apply_rotary_pos_emb",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.fused_rope.supports_rope",
    ),
)


KV_PACING = group(
    "alpamayo2.kv_pacing",
    wrap(
        target="deepspeed.runtime.zero.linear.zero3_linear_wrap",
        aliases=("deepspeed.runtime.zero.partition_parameters.zero3_linear_wrap",),
        replacement="turbo_physai.optimizations.models.alpamayo2.kv_pacing.linear_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.kv_pacing.linear_condition",
    ),
    wrap(
        target="deepspeed.compile.inductor.patch_compiler",
        replacement="turbo_physai.optimizations.models.alpamayo2.kv_pacing.compiler_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.kv_pacing.zero3_condition",
    ),
)


OPTIMIZER_OVERLAP = group(
    "alpamayo2.optimizer_overlap",
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine._configure_optimizer",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.optimizer_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage1_only",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._prepare_sub_group",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.prepare_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.deferred_group",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.unscale_and_clip_grads",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.clip_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.deferred_group",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._reassign_or_swap_out_partitioned_parameters",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.assign_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.deferred_group",
    ),
    wrap(
        target="alpamayo2_sft.trainer.Alpamayo2SuperTrainer._maybe_log_save_evaluate",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.flush_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.flush_boundary",
    ),
    depends_on=("alpamayo2.zero3_module_compile", "alpamayo2.moment_offload"),
)


MOMENT_PREFETCH = group(
    "alpamayo2.moment_prefetch",
    wrap(
        target="turbo_physai.optimizations.models.alpamayo2.compile_main.CompileState.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.compile_state_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage1_only",
    ),
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.backward",
        replacement="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.backward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.optimizer_overlap.prefetch_boundary",
    ),
    depends_on=("alpamayo2.zero3_module_compile", "alpamayo2.moment_offload"),
)
