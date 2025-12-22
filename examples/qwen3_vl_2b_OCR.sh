#!/bin/bash
set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3
# export RAY_OBJECT_STORE_MEMORY=2147483648  # 2GB
# #关闭容易触发 peer access 的通道
# # 关掉 GPU P2P、IB 和 SHM，强制走 socket 通信，避免
# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1
# export NCCL_SHM_DISABLE=1
# export NCCL_NET_GDR_LEVEL=0
# export TORCH_NCCL_AVOID_RECORD_STREAMS=1
# export NCCL_DEBUG=INFO

########## 3. 清理旧的 Ray 进程 ##########
ray stop --force || true

########## 4. 启动训练 ##########
MODEL_PATH=/inspire/hdd/project/embodied-multimodality/public/wxw/ZIP/model/Qwen3-VL-2B-Instruct
OUTPUT_DIR=/inspire/hdd/project/embodied-multimodality/public/wxw/ZIP/result/qwen3_vl_ocr

python3 -m verl.trainer.main \
  config=examples/config_ocr_rl.yaml \
  worker.actor.model.model_path=${MODEL_PATH} \
  trainer.experiment_name=qwen3_vl_2b_ocr_grpo \
  trainer.n_gpus_per_node=4 \
  trainer.save_checkpoint_path=${OUTPUT_DIR} \
  worker.rollout.gpu_memory_utilization=0.7