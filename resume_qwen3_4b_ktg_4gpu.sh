#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 EVAL_DP=4
export LOCAL_KL_COEF=.01 KTG_BETA=4.5 REWARD_KL_COEF=.01
exec bash /root/KL-in-LLM-RL/launch_qwen3_4b.sh all --start
