#!/usr/bin/env bash
# Matched vLLM inference on the six local benchmarks. MODEL_DIR OUTPUT_TAG.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL_DIR=${1:?Usage: eval_frpo_vllm.sh MODEL_DIR OUTPUT_TAG}
TAG=${2:?Specify an output tag}
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/conda/envs/kl-rl
export PYTHONPATH="$ROOT/verl${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers DIFFUSERS_CACHE=$HF_HOME/diffusers
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
ASSETS=/root/autodl-tmp/KL-in-LLM-RL
export TMPDIR=$ASSETS/tmp RAY_TMPDIR=$ASSETS/ray_tmp
export TRITON_CACHE_DIR=$ASSETS/cache/triton TORCH_EXTENSIONS_DIR=$ASSETS/cache/torch_extensions
export XDG_CACHE_HOME=$ASSETS/cache
OUT=$ASSETS/eval/$TAG
mkdir -p "$OUT" "$TMPDIR"
if [[ -n ${FRPO_LOCK_FD:-} ]]; then
  [[ "$FRPO_LOCK_FD" =~ ^[0-9]+$ && $(readlink -f "/proc/self/fd/$FRPO_LOCK_FD") == "$ASSETS/frpo-training.lock" ]] || {
    echo 'Invalid inherited GPU lock descriptor.' >&2; exit 1;
  }
  flock -n "$FRPO_LOCK_FD" || exit 1
else
  exec 9> "$ASSETS/frpo-training.lock"
  flock -n 9 || { echo 'Training/evaluation still holds the GPU lock.' >&2; exit 1; }
fi
[[ -f "$MODEL_DIR/config.json" ]] || { echo 'Missing merged HF model config' >&2; exit 1; }
[[ ! -e "$OUT/results.jsonl" ]] || { echo "Output already exists: $OUT" >&2; exit 1; }
DATA_ARGS=()
for name in math500 aime24 aime25 amc23 olympiadbench minerva_math; do
  DATA_ARGS+=(--data "$name=$ASSETS/data/$name/test.parquet")
done
if [[ -n ${EVAL_SMOKE_FILE:-} ]]; then
  DATA_ARGS=(--data "smoke=$EVAL_SMOKE_FILE")
fi
python -u "$ROOT/eval/eval.py" \
  --model "$MODEL_DIR" "${DATA_ARGS[@]}" \
  --output "$OUT/results.jsonl" --summary-output "$OUT/summary.json" \
  --n "${EVAL_N:-16}" --temperature 1.0 --top-p 1.0 --seed 42 \
  --max-response-length "${EVAL_MAX_RESPONSE_LENGTH:-4096}" \
  --max-model-len "${EVAL_MAX_MODEL_LEN:-6144}" \
  --tp 1 --dp "${EVAL_DP:-8}" --dtype bfloat16 \
  --gpu-memory-utilization 0.70 --max-num-seqs 32 --generate-batch-size 8 \
  --enforce-eager --disable-custom-all-reduce \
  2>&1 | tee "$OUT/eval.log"
