#!/usr/bin/env bash
# One method: bash launch_methods_250.sh ktg --foreground
# Full sequential suite: bash launch_methods_250.sh all
# Fresh repeat: RUN_TAG=repeat01 SUITE_ID=ktg-grpo-repeat01 bash launch_methods_250.sh all
# Other choices: grpo_no_kl, grpo_kl_loss, grpo_kl_reward, frpo, frpo_tolerance.
# Paper-native KTG coefficient (not the default controlled comparison):
# LOCAL_KL_COEF=0.001 bash launch_methods_250.sh ktg --foreground
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
METHOD=${1:-all}
[[ $# == 0 ]] || shift
PYTHON_BIN=${PYTHON_BIN:-/root/autodl-tmp/conda/envs/kl-rl/bin/python}
export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export DIFFUSERS_CACHE=$HF_HOME/diffusers
if [[ "$METHOD" == all ]]; then
  exec "$PYTHON_BIN" "$ROOT/run_methods_250.py" "$@"
fi
if [[ "$METHOD" == eval ]]; then
  exec "$PYTHON_BIN" "$ROOT/evaluate_recorded_method.py" "$@"
fi
if [[ "$METHOD" == summarize ]]; then
  exec "$PYTHON_BIN" "$ROOT/refresh_experiment_catalog.py" "$@"
fi
export PROFILE=reproduce FRPO_MODE=old PYTHON_BIN
export PROJECT_NAME=${PROJECT_NAME:-frpo-ktg-methods-250}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-1.7b-${METHOD}-s250-seed42-${RUN_TAG:-20261125-v1}}
export MODEL_PATH=${MODEL_PATH:-/root/autodl-tmp/KL-in-LLM-RL/models/Qwen3-1.7B-Base}
export TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=16 MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=4096
export PPO_MAX_TOKEN_LEN_PER_GPU=12288 ROLLOUT_TP=1 ROLLOUT_N=5 OFFLOAD=False
export ROLLOUT_GPU_MEMORY_UTILIZATION=.55 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 ROLLOUT_MAX_NUM_SEQS=64
export LR=1e-6 SEED=42 N_GPUS=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VAL_MAX_SAMPLES=256 VAL_N=4 TEST_FREQ=25 SAVE_FREQ=25 TOTAL_TRAINING_STEPS=250 MAX_CKPTS_TO_KEEP=1
METHOD_TEXT=$("$PYTHON_BIN" "$ROOT/frpo_methods.py" "$METHOD")
mapfile -t METHOD_ARGS <<< "$METHOD_TEXT"
INFRA_ARGS=()
if [[ -n ${STORAGE_GUARD_PLAN:-} ]]; then
  INFRA_ARGS+=("trainer.checkpoint_pre_save_command=[\"$PYTHON_BIN\",\"$ROOT/check_methods_storage.py\",\"$STORAGE_GUARD_PLAN\",\"$CKPTS_DIR\"]")
fi
ACTION=${1:---foreground}
if [[ $# -gt 0 && ( "$ACTION" == --foreground || "$ACTION" == --config || "$ACTION" == --check ) ]]; then
  shift
else
  ACTION=--foreground
fi
exec bash "${FRPO_LAUNCHER:-$ROOT/launch_frpo.sh}" "$ACTION" "${METHOD_ARGS[@]}" "${INFRA_ARGS[@]}" \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=12288 \
  trainer.early_stopping.enabled=False trainer.early_stopping.track_best=True \
  trainer.early_stopping.save_best_actor=False \
  trainer.max_training_seconds=0 trainer.resume_mode=disable "$@"
