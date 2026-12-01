#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/KL-in-LLM-RL
METHOD=${1:-ktg}; [[ $# == 0 ]] || shift
[[ "$METHOD" == ktg ]] || { echo 'This launcher is reserved for KTG on physical GPUs0..3.' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 EVAL_DP=4
export PPO_MAX_TOKEN_LEN_PER_GPU=6144 INFERENCE_MAX_TOKEN_LEN_PER_GPU=6144
export ROLLOUT_TP=1 ROLLOUT_GPU_MEMORY_UTILIZATION=.50
export LOCAL_KL_COEF=.01 KTG_BETA=4.5 REWARD_KL_COEF=.01
exec bash "$ROOT/launch_qwen3_4b.sh" ktg "$@"
