#!/usr/bin/env bash
# Two approved configurations; running without an experiment prints usage only.
# No training is started by --config or --check.
set +x
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GROUP=${1:-}
case "$GROUP" in
  original) export REFERENCE_REGULARIZER=original; TAG=original ;;
  tolerance) export REFERENCE_REGULARIZER=tolerance; TAG=tolerance-eps0p2 ;;
  *) echo 'Usage: bash run_frpo_comparison.sh original|tolerance [--config|--check|--foreground]'; exit 2 ;;
esac
shift
export REFERENCE_EPSILON=0.2
export FRPO_MODE=old PROFILE=reproduce
export PROJECT_NAME=frpo-tolerance-comparison
export SEED=42 FRPO_ETA=100 LR=1e-6
export PRM_KL_ESTIMATOR=reverse_k1
export PRM_K3_FUTURE_BASELINE=False PRM_LENGTH_NORMALIZE=False
export PRM_CLIP_LOW=inf PRM_CLIP_HIGH=inf
export TRAIN_BATCH_SIZE=256 PPO_MINI_BATCH_SIZE=64
export MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=8192
export ROLLOUT_N=5 VAL_N=16 VAL_MAX_SAMPLES=-1
export TOTAL_TRAINING_STEPS=3000 SAVE_FREQ=20 TEST_FREQ=10 VAL_BEFORE_TRAIN=True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 N_GPUS=8
export ROLLOUT_TP=4 ROLLOUT_GPU_MEMORY_UTILIZATION=0.55
export ROLLOUT_MAX_NUM_SEQS=64 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192
export PPO_MICRO_BATCH_SIZE_PER_GPU=1 LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1
export PPO_MAX_TOKEN_LEN_PER_GPU=10240 OFFLOAD=True
export DATA_ROOT=/root/autodl-tmp/KL-in-LLM-RL
export MODEL_PATH=$DATA_ROOT/models/Qwen3-1.7B-Base
export TRAIN_FILE=$DATA_ROOT/data/dapo_filter.parquet
export VAL_FILE=$DATA_ROOT/data/math500/test.parquet
export MAX_CKPTS_TO_KEEP=3 SWANLAB_MODE=cloud
export EXPERIMENT_NAME=qwen3-1.7b-frpo-$TAG-old-beta0p01-seed42-20261124-v1
export RUN_DIR=$DATA_ROOT/runs/$EXPERIMENT_NAME
export CKPTS_DIR=$DATA_ROOT/ckpts/$PROJECT_NAME/$EXPERIMENT_NAME
exec bash "$ROOT/launch_frpo.sh" "$@"
