#!/usr/bin/env bash
# 4B suite: one command; shared algorithm switches come from frpo_methods.py.
set -euo pipefail
ROOT=/root/KL-in-LLM-RL
export PYTHON_BIN=/root/autodl-tmp/conda/envs/kl-rl/bin/python
export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers DIFFUSERS_CACHE=$HF_HOME/diffusers
METHOD=${1:-all}; [[ $# == 0 ]] || shift
if [[ "$METHOD" == all || "$METHOD" == tune || "$METHOD" == report ]]; then
  exec "$PYTHON_BIN" "$ROOT/run_qwen3_4b.py" "$METHOD" "$@"
fi
export PROJECT_NAME=frpo-qwen3-4b-methods-250
export MODEL_PATH=/root/autodl-tmp/KL-in-LLM-RL/models/Qwen3-4B-Base
export PROFILE=reproduce FRPO_MODE=old
export TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=16 MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=4096
export ROLLOUT_N=5 LR=1e-6 SEED=42
export N_GPUS=${N_GPUS:-8} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-12288}
export INFERENCE_MAX_TOKEN_LEN_PER_GPU=${INFERENCE_MAX_TOKEN_LEN_PER_GPU:-$PPO_MAX_TOKEN_LEN_PER_GPU}
export ROLLOUT_TP=${ROLLOUT_TP:-1} OFFLOAD=${OFFLOAD:-False}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-.50}
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-64}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-250} SAVE_FREQ=${SAVE_FREQ:-50}
export TEST_FREQ=${TEST_FREQ:-25} VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-256} VAL_N=${VAL_N:-4}
export MAX_CKPTS_TO_KEEP=1
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-${METHOD}-s250-seed42-20261127-v1}
export CKPTS_DIR=${CKPTS_DIR:-/root/autodl-tmp/KL-in-LLM-RL/ckpts/$PROJECT_NAME/$EXPERIMENT_NAME}
METHOD_TEXT=$("$PYTHON_BIN" "$ROOT/frpo_methods.py" "$METHOD")
mapfile -t METHOD_ARGS <<< "$METHOD_TEXT"
ACTION=--foreground
if [[ ${1:-} == --config ]]; then ACTION=--config; shift; fi
exec bash "${FRPO_LAUNCHER:-$ROOT/launch_frpo.sh}" "$ACTION" "${METHOD_ARGS[@]}" \
 actor_rollout_ref.rollout.enforce_eager=False \
 "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$INFERENCE_MAX_TOKEN_LEN_PER_GPU" \
 "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$INFERENCE_MAX_TOKEN_LEN_PER_GPU" \
 trainer.early_stopping.enabled=False trainer.early_stopping.track_best=True \
 trainer.early_stopping.save_best_actor=False trainer.max_training_seconds=0 trainer.resume_mode=disable \
 "trainer.checkpoint_pre_save_command=[\"$PYTHON_BIN\",\"$ROOT/qwen3_4b_storage.py\",\"$CKPTS_DIR\"]" "$@"
