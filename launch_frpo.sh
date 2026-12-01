#!/usr/bin/env bash
# FRPO / Qwen3-1.7B on one 8 x A100 node. No package installation or secrets here.
# Paper: https://arxiv.org/html/2601.10201 (Tables 6/7).
# Uses the repository implementation, including its reverse_k1 +1 boundary term.
set +x
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z ${PYTHON_BIN:-} ]]; then
  source "${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
  conda activate /root/autodl-tmp/conda/envs/kl-rl
  export PYTHON_BIN="$CONDA_PREFIX/bin/python"
fi
[[ -x "$PYTHON_BIN" ]] || { echo "Missing kl-rl Python: $PYTHON_BIN" >&2; exit 1; }
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export CONDA_PREFIX="$(dirname -- "$(dirname -- "$PYTHON_BIN")")"
export PYTHONPATH="$ROOT/verl${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export DIFFUSERS_CACHE=$HF_HOME/diffusers
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/KL-in-LLM-RL}
export MODEL_PATH=${MODEL_PATH:-$DATA_ROOT/models/Qwen3-1.7B-Base}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_ROOT/data/dapo_filter.parquet}
export VAL_FILE=${VAL_FILE:-$DATA_ROOT/data/math500/test.parquet}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export N_GPUS=${N_GPUS:-8}
export TMPDIR=${TMPDIR:-$DATA_ROOT/tmp}
export RAY_TMPDIR=${RAY_TMPDIR:-$DATA_ROOT/ray_tmp}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$DATA_ROOT/cache/triton}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$DATA_ROOT/cache/torch_extensions}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$DATA_ROOT/cache}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export FRPO_MODE=${FRPO_MODE:-old}
case "$FRPO_MODE" in
  old|current) ENTRY=train_frpo_reproduce.sh ;;
  *) echo 'FRPO_MODE must be old or current' >&2; exit 2 ;;
esac
export PROFILE=${PROFILE:-reproduce}
case "$PROFILE" in
  reproduce) BATCH=256; MINI=64; RESPONSE=8192; STEPS=3000; VALIDATION_N=16; VAL_MAX=-1 ;;
  smoke) BATCH=32; MINI=8; RESPONSE=2048; STEPS=10; VALIDATION_N=1; VAL_MAX=32 ;;
  *) echo 'PROFILE must be reproduce or smoke' >&2; exit 2 ;;
esac
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-$RESPONSE}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-$MINI}
export PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH+MAX_RESPONSE_LENGTH))}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export ROLLOUT_N=${ROLLOUT_N:-5}
export VAL_N=${VAL_N:-$VALIDATION_N}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.55}
export ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-64}
export OFFLOAD=${OFFLOAD:-True}
export PROJECT_NAME=${PROJECT_NAME:-frpo-reproduction}
export REFERENCE_REGULARIZER=${REFERENCE_REGULARIZER:-original}
export REFERENCE_EPSILON=${REFERENCE_EPSILON:-0.2}
export SEED=${SEED:-42}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-1.7b-frpo-$REFERENCE_REGULARIZER-eps$REFERENCE_EPSILON-$FRPO_MODE-$PROFILE-seed$SEED-$(date +%Y%m%d-%H%M%S)-$$}
export RUN_DIR=${RUN_DIR:-$DATA_ROOT/runs/$EXPERIMENT_NAME}
export CKPTS_DIR=${CKPTS_DIR:-$DATA_ROOT/ckpts/$PROJECT_NAME/$EXPERIMENT_NAME}
export SWANLAB_LOG_DIR=$RUN_DIR/swanlog
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
export VERL_FILE_LOGGER_PATH=$RUN_DIR/metrics.jsonl
export VERL_FILE_LOGGER_APPEND=0
[[ ${FRPO_RESUME:-0} != 1 ]] || export VERL_FILE_LOGGER_APPEND=1
export TRAINER_LOGGER='[console,swanlab,file]'
# Load the provided key only from a private file outside the repository.
KEY_FILE=${SWANLAB_KEY_FILE:-/root/.config/frpo/swanlab.env}
if [[ -z ${SWANLAB_API_KEY:-} && -r "$KEY_FILE" ]]; then
  source "$KEY_FILE"
fi
export SWANLAB_API_KEY=${SWANLAB_API_KEY:-}
mkdir -p -- "$RUN_DIR" "$TMPDIR" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
cd -- "$ROOT/verl"
ARGS=(
  "data.val_files=[\"$VAL_FILE\"]" "data.train_batch_size=${TRAIN_BATCH_SIZE:-$BATCH}"
  "data.val_max_samples=${VAL_MAX_SAMPLES:-$VAL_MAX}" data.filter_overlong_prompts_workers=8
  "data.seed=$SEED" "actor_rollout_ref.actor.data_loader_seed=$SEED"
  "actor_rollout_ref.actor.optim.lr=${LR:-1e-6}" actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.enforce_eager=True
  trainer.nnodes=1 "trainer.n_gpus_per_node=$N_GPUS" trainer.use_legacy_worker_impl=disable
  "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-$STEPS}"
  "trainer.test_freq=${TEST_FREQ:-10}" "trainer.save_freq=${SAVE_FREQ:-20}"
  "trainer.max_actor_ckpt_to_keep=${MAX_CKPTS_TO_KEEP:-3}"
  "trainer.val_before_train=${VAL_BEFORE_TRAIN:-True}" trainer.log_val_generations=2
  "hydra.run.dir=$RUN_DIR/hydra" hydra.output_subdir=.hydra
)
if [[ "$FRPO_MODE" == old ]]; then
  ARGS+=("prm.eta=${FRPO_ETA:-100}")
else
  ARGS+=("actor_rollout_ref.actor.policy_loss.prl_eta=${FRPO_ETA:-100}")
fi
ACTION=${1:-}
if [[ "$ACTION" == --check ]]; then
  shift
  exec "$PYTHON_BIN" "$ROOT/check_frpo.py"
fi
if [[ "$ACTION" == --config ]]; then
  shift
  exec bash "$ROOT/verl/rl-kl/$ENTRY" "${ARGS[@]}" "$@" --cfg job
fi
if [[ "$ACTION" != --run ]]; then
  [[ "$ACTION" == --foreground ]] && shift
  # Keep the lock inherited by the detached child so the two 8-GPU jobs
  # cannot accidentally run on top of each other through this launcher.
  exec 9> "$DATA_ROOT/frpo-training.lock"
  flock -n 9 || { echo 'Another FRPO launcher holds the training lock.' >&2; exit 1; }
  if [[ -e "$RUN_DIR/metrics.jsonl" || -e "$RUN_DIR/train.log" || -e "$RUN_DIR/console.log" ]]; then
    [[ ${FRPO_RESUME:-0} == 1 && -s "$CKPTS_DIR/latest_checkpointed_iteration.txt" ]] || {
      echo "Run already has training logs: $RUN_DIR. Choose a new EXPERIMENT_NAME or explicit checkpoint resume." >&2; exit 1;
    }
  fi
  "$PYTHON_BIN" "$ROOT/check_frpo.py"
  if [[ "$ACTION" != --foreground ]]; then
    nohup bash "$ROOT/launch_frpo.sh" --run "$@" >"$RUN_DIR/train.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$RUN_DIR/launcher.pid"
    printf 'Started launcher PID %s\nLog: %s/train.log\nMetrics: %s/metrics.jsonl\n' "$!" "$RUN_DIR" "$RUN_DIR"
    exit 0
  fi
else
  shift
fi
umask 077
git -C "$ROOT" rev-parse HEAD > "$RUN_DIR/commit.txt"
git -C "$ROOT" diff --no-ext-diff > "$RUN_DIR/working-tree.patch"
cp -- "$ROOT/launch_frpo.sh" "$ROOT/check_frpo.py" "$RUN_DIR/"
cp -- "$ROOT/verl/rl-kl/$ENTRY" "$RUN_DIR/"
cp -- "$ROOT/verl/verl/trainer/ppo/budget_stopping.py" "$RUN_DIR/" 2>/dev/null || true
cp -- "$ROOT/run_frpo_comparison.sh" "$RUN_DIR/" 2>/dev/null || true
cp -- "$DATA_ROOT/prepared-datasets-manifest.json" "$RUN_DIR/" 2>/dev/null || true
"$PYTHON_BIN" -m pip freeze > "$RUN_DIR/packages.txt"
nvidia-smi --query-gpu=index,name,memory.total --format=csv > "$RUN_DIR/gpus.csv"
printf 'Mode=%s Profile=%s Seed=%s Run=%s\n' "$FRPO_MODE" "$PROFILE" "$SEED" "$RUN_DIR"
# Persist the effective Hydra config, including caller overrides, without environment secrets.
bash "$ROOT/verl/rl-kl/$ENTRY" "${ARGS[@]}" "$@" --cfg job > "$RUN_DIR/config.yaml"
# Separate immutable process also covers trainers started with native keep=1.
"$PYTHON_BIN" "$ROOT/checkpoint_retention.py" "$CKPTS_DIR" --start --keep 1
set +e
bash "$ROOT/verl/rl-kl/$ENTRY" "${ARGS[@]}" "$@" 2>&1 | tee -a "$RUN_DIR/console.log"
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > "$RUN_DIR/exit_code"
exit "$status"
