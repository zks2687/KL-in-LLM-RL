#!/usr/bin/env bash
set +x
set -euo pipefail
export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers DIFFUSERS_CACHE=$HF_HOME/diffusers
source /root/.config/frpo/swanlab.env
export SWANLAB_API_KEY
exec /root/autodl-tmp/conda/envs/kl-rl/bin/python /root/KL-in-LLM-RL/import_qwen3_4b_canonical_curves.py
