# Alpamayo 2 应用说明

## 1. 模型简介

[Alpamayo 2 Super](https://github.com/NVlabs/alpamayo2) 是面向自动驾驶的 34B 多任务模型，由 32B 视觉语言模型（VLM）和 2B 动作专家组成。使用 [NVIDIA PhysicalAI-Autonomous-Vehicles（PAI）](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) 数据集训练。本接入采用官方两阶段监督微调配方：

- **Stage 1：VLM 全参数微调。** 更新视觉编码器、语言模型和 LM head，冻结动作专家。输入多相机视频和自车历史轨迹，将真实未来轨迹离散成 token，通过自回归交叉熵损失训练 VLM 预测未来轨迹。
- **Stage 2：动作专家全参数微调。** 冻结 VLM，更新动作输入投影、专家网络和动作输出投影。以 VLM 的 KV cache 为条件，以真实未来轨迹为监督，通过扩散训练学习连续轨迹生成。

## 2. 优化接入基线

TurboPhysAI 的优化基于 Alpamayo2 官方训练配方仓库 [alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes) commit `622f9d23ff9e4961ba8c6aac71367776cdf6b016` 接入，模型源码仓库 [alpamayo2](https://github.com/NVlabs/alpamayo2) 固定为 commit `9596749e33552468f3ae70da8c237bdd0401e59a`。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

官方 Stage 1 使用 4 节点 32 卡，梯度累积 16 步。Stage 2 使用 2 节点 16 卡，梯度累积 32 步。第 5、6 节的单节点八卡验证命令保持每卡 batch size 为 1，将梯度累积设为 1 步，全局 batch size 从 512 降至 8。两个阶段均沿用官方配方，默认开启 DataLoader 锁页内存。

Stage 2 默认使用发布模型的 VLM 权重。按官方流程衔接两阶段训练时，请将 `STAGE1_VLM_CHECKPOINT` 指向 Stage 1 的 checkpoint 目录。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

请先按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，使用匹配 Python 3.12、DTK 26.10 和海光 PyTorch 2.13 的 VLA 配套镜像创建容器并安装 TurboPhysAI。下文命令均在容器内执行。

### 3.2 获取模型源码

```bash
cd /workspace

git clone https://github.com/NVlabs/alpamayo-recipes.git
git -C /workspace/alpamayo-recipes checkout --detach 622f9d23ff9e4961ba8c6aac71367776cdf6b016

git clone https://github.com/NVlabs/alpamayo2.git
git -C /workspace/alpamayo2 checkout --detach 9596749e33552468f3ae70da8c237bdd0401e59a
```

### 3.3 安装训练依赖

使用容器内的 `python3` 安装依赖。请勿执行 `uv sync`，以免安装 CUDA 版 PyTorch。

```bash
cd /workspace
python3 -m pip install \
  huggingface_hub==0.36.0 transformers==4.57.1 accelerate==1.14.0 \
  datasets==4.7.0 \
  av==18.0.0 hydra-core==1.3.4 hydra-colorlog==1.2.0 \
  mediapy==1.2.7 physical-ai-av==0.2.2 torchmetrics==1.8.2 \
  opencv-python==5.0.0.93 rich==15.0.0 wandb==0.28.1 pytest==8.4.2 \
  ninja wheel 'setuptools<81'

source /opt/dtk/env.sh
python3 -m pip install --no-deps hjson msgpack py-cpuinfo
python3 -m pip install --no-deps --only-binary=:all: \
  --index-url https://pypi.sourcefind.cn/nightly/dtk2610/+simple/ \
  'deepspeed==0.19.7+dtk2610.torch2130.2611241241.g0b8d6a'

python3 -m pip install --no-deps -e /workspace/alpamayo2 \
  -e /workspace/alpamayo-recipes/src \
  -e /workspace/alpamayo-recipes/recipes/alpamayo2_sft
```

## 4. 数据集与权重

模型权重和数据集需要 Hugging Face 访问权限。请先在[模型页面](https://huggingface.co/nvidia/Alpamayo2-Super)和[数据集页面](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)阅读并确认许可条款，并按页面要求申请访问权限。

### 4.1 下载模型权重

按照 [NVIDIA 官方说明](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/README.md#model-access)，下载完整模型快照：

```bash
export MODEL_DIR=/workspace/alpamayo2-super
huggingface-cli download nvidia/Alpamayo2-Super --local-dir "$MODEL_DIR"
```

下载目录应包含模型配置、tokenizer、processor 文件和全部权重分片。

### 4.2 下载数据集

参考 [NVIDIA 官方数据准备说明](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/README.md#prepare-pai-chunks-099)，下载 chunk 0–99 的 7 路相机、标定和 egomotion 数据：

```bash
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
cd /workspace/alpamayo-recipes

python3 scripts/download_pai.py \
  --chunk-ids 0-100 \
  --camera \
    camera_cross_left_120fov \
    camera_front_wide_120fov \
    camera_cross_right_120fov \
    camera_rear_left_70fov \
    camera_rear_tele_30fov \
    camera_rear_right_70fov \
    camera_front_tele_30fov \
  --calibration camera_intrinsics sensor_extrinsics \
  --labels egomotion \
  --output-dir "$PAI_DIR"
```

准备与训练涉及的主要一级目录及用途如下：

```text
/workspace/
├── alpamayo2/                                        # Alpamayo2 模型源码
├── alpamayo-recipes/                                 # 官方训练配方、训练入口和数据下载工具
├── alpamayo2-super/                                  # 预训练权重、模型配置及 tokenizer/processor 文件
├── PhysicalAI-Autonomous-Vehicles-stage1-7cam/         # 7 路相机视频、标定、egomotion 标签及数据索引
├── logs/                                            # 训练时生成，保存终端运行日志
└── outputs/                                         # 训练时生成，保存训练配置和运行输出
```

## 5. 单节点八卡 Stage 1 训练

两个阶段均使用持久 DataLoader worker，将下一个 epoch 的数据准备与当前 epoch 末尾的训练重叠。将 `trainer.dataloader_num_workers` 设为 0 时，请将 `+trainer.dataloader_persistent_workers` 设为 `false`。

Stage 1 默认使用完整重计算。AdamW 在 HCU 上更新，每卡最多将 30.07 GiB 动量卸载到主机锁页内存，八卡合计约 241 GiB。

两个阶段均通过 `alpamayo2.disable_thp` 关闭训练进程的透明大页（THP），不改动宿主机设置。仅 Stage 1 通过 `alpamayo2.zero3_subgroup` 将 ZeRO-3 的 `sub_group_size` 设为 `134217728`，保留用户显式指定的分组大小。两项可独立关闭，在 `--disable-numa` 前添加对应的 `--disable-group alpamayo2.disable_thp` 或 `--disable-group alpamayo2.zero3_subgroup`。

如果显存充足，可按需调整下方命令。

- 减少重计算时，移除 `--disable-group alpamayo2.reduce_recompute` 所在行。
- 将动量全部保留在 HCU 时，在 `--disable-numa` 前添加 `--disable-group alpamayo2.moment_offload \`。

使用标准 ZeRO-3 checkpoint 续训时，保持卡数和子组划分一致，可调整动量卸载量或关闭卸载。

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam

source /opt/dtk/env.sh
export LD_LIBRARY_PATH="/opt/hyhal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage1-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage1-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

turbo-physai run --model alpamayo2 \
  --set ALPAMAYO2_STAGE=1 \
  --set MIOPEN_FIND_MODE=1 \
  --set PYTORCH_MIOPEN_SUGGEST_NHWC=1 \
  --set ALPAMAYO2_GRAPH_CACHE_DIR=/tmp/alpamayo2-compile/stage1/schedules \
  --disable-group alpamayo2.reduce_recompute \
  --disable-numa \
  --log-report \
  -- \
  torchrun \
    --standalone --nnodes=1 --nproc_per_node=8 \
    -m alpamayo2_sft.train_hf \
    --config-path pkg://alpamayo2_sft/configs \
    --config-name sft_stage1 \
    model.pretrained_model_name_or_path="$MODEL_DIR" \
    data.train_dataset.local_dir="$PAI_DIR" \
    data.train_dataset.chunk_ids="0-99" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="99-100" \
    trainer.deepspeed=configs/deepspeed/zero3.json \
    +trainer.dataloader_persistent_workers=true \
    trainer.gradient_accumulation_steps=1 \
    trainer.save_steps=500 \
    +trainer.save_strategy=steps \
    trainer.resume_from_checkpoint=null \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```

## 6. 单节点八卡 Stage 2 训练

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
STAGE1_VLM_CHECKPOINT=null  # 可选 Stage1 权重目录（含 model.safetensors 或其索引）；null 使用发布模型 VLM

source /opt/dtk/env.sh
export LD_LIBRARY_PATH="/opt/hyhal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage2-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage2-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

turbo-physai run --model alpamayo2 \
  --set ALPAMAYO2_STAGE=2 \
  --set TORCH_BLAS_PREFER_HIPBLASLT=1 \
  --set ALPAMAYO2_GRAPH_CACHE_DIR=/tmp/alpamayo2-compile/stage2/schedules \
  --disable-numa \
  --log-report \
  -- \
  torchrun \
    --standalone --nnodes=1 --nproc_per_node=8 \
    -m alpamayo2_sft.train_hf \
    --config-path pkg://alpamayo2_sft/configs \
    --config-name sft_stage2 \
    model.pretrained_model_name_or_path="$MODEL_DIR" \
    model.stage1_vlm_checkpoint_path="$STAGE1_VLM_CHECKPOINT" \
    data.train_dataset.local_dir="$PAI_DIR" \
    data.train_dataset.chunk_ids="0-99" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="99-100" \
    trainer.deepspeed=configs/deepspeed/zero3.json \
    +trainer.dataloader_persistent_workers=true \
    trainer.gradient_accumulation_steps=1 \
    trainer.save_steps=500 \
    +trainer.save_strategy=steps \
    trainer.resume_from_checkpoint=null \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```

## 7. 确认优化生效

两个阶段的启动命令均启用 `--log-report`。在启动训练的终端执行以下命令查看优化报告：

```bash
grep -A 60 'TURBO_PHYSAI_OPTIMIZATION_REPORT_BEGIN' "$LOG_FILE"
```

两个阶段共用 16 个默认启用的优化组。按第 5、6 节的命令启动时，`Summary` 的预期结果如下。

| 启动配置 | `applied` | `skipped` | 预期跳过的优化组 |
| --- | ---: | ---: | --- |
| Stage 1 默认配置 | 15 | 1 | `alpamayo2.reduce_recompute` |
| Stage 1 减少重计算，保留动量卸载 | 16 | 0 | 无 |
| Stage 1 完整重计算，关闭动量卸载 | 14 | 2 | `alpamayo2.reduce_recompute`、`alpamayo2.moment_offload` |
| Stage 1 减少重计算并关闭动量卸载 | 15 | 1 | `alpamayo2.moment_offload` |
| Stage 2 默认配置 | 16 | 0 | 无 |

`blocked`、`failed` 和 `rolled_back` 均应为 `0`。使用 `--disable-group` 时，`Preparation` 中对应组显示 `decision=skip reason=disabled_by_user`，符合预期。

`Execution` 中的 `status=applied` 表示已安装替换逻辑，实际执行取决于运行条件。Stage 2 中 `alpamayo2.zero3_subgroup` 和 `alpamayo2.moment_offload` 均显示 `applied`，但运行时保留官方分组大小，不执行动量卸载。
