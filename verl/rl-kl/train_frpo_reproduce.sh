#!/usr/bin/env bash
# Based on rl-kl/train.sh: same data, actor, rollout, ref and trainer layout.
# Called by /root/KL-in-LLM-RL/launch_frpo.sh, which configures kl-rl,
# credentials, disk paths, background execution and local logs.
# This is repository FRPO, including its existing +1 reverse_k1 boundary term.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$SCRIPT_DIR/.."
source "$SCRIPT_DIR/setup_logging.sh"

project_name=${PROJECT_NAME:-frpo-reproduction}
MODEL_NAME=Qwen3-1.7B-Base
DATA_ROOT=${DATA_ROOT:-/root/autodl-tmp/KL-in-LLM-RL}
MODEL_PATH=${MODEL_PATH:-$DATA_ROOT/models/$MODEL_NAME}
TRAIN_FILE=${TRAIN_FILE:-$DATA_ROOT/data/dapo_filter.parquet}
VAL_FILE=${VAL_FILE:-$DATA_ROOT/data/math500/test.parquet}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}

# train.sh uses GRPO + loss-side KL. FRPO applies future-KL AFTER outcome
# normalization, so both independent KL loss and KL-in-reward are disabled.
use_kl_in_reward=False
use_kl_loss=False
prm_eta=${FRPO_ETA:-100}
prm_kl_estimator=${PRM_KL_ESTIMATOR:-reverse_k1}
prm_k3_future_baseline=${PRM_K3_FUTURE_BASELINE:-False}
prm_length_normalize=${PRM_LENGTH_NORMALIZE:-False}
prm_clip_low=${PRM_CLIP_LOW:-inf}
prm_clip_high=${PRM_CLIP_HIGH:-inf}
reference_regularizer=${REFERENCE_REGULARIZER:-original}
reference_epsilon=${REFERENCE_EPSILON:-0.2}
case "$reference_regularizer" in
  original|tolerance) ;;
  *) echo 'REFERENCE_REGULARIZER must be original or tolerance' >&2; exit 2 ;;
esac
FRPO_ARGS=()
case "${FRPO_MODE:-old}" in
  old)
    ADV_ESTIMATOR=prm
    FRPO_ARGS=(actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
      "prm.eta=$prm_eta" "prm.kl_estimator=$prm_kl_estimator"
      "prm.k3_future_baseline=$prm_k3_future_baseline"
      "prm.length_normalize=$prm_length_normalize"
      "prm.clip_low=$prm_clip_low" "prm.clip_high=$prm_clip_high"
      prm.adv=orm prm.step_split=none
      "prm.reference_regularizer=$reference_regularizer"
      "prm.reference_epsilon=$reference_epsilon")
    ;;
  current)
    ADV_ESTIMATOR=grpo
    FRPO_ARGS=(prm.eta=0.0 actor_rollout_ref.actor.policy_loss.loss_mode=prl_current_kl
      "actor_rollout_ref.actor.policy_loss.prl_eta=$prm_eta"
      "actor_rollout_ref.actor.policy_loss.prl_kl_estimator=$prm_kl_estimator"
      "actor_rollout_ref.actor.policy_loss.prl_k3_future_baseline=$prm_k3_future_baseline"
      "actor_rollout_ref.actor.policy_loss.prl_length_normalize=$prm_length_normalize"
      "actor_rollout_ref.actor.policy_loss.prl_clip_low=$prm_clip_low"
      "actor_rollout_ref.actor.policy_loss.prl_clip_high=$prm_clip_high"
      "actor_rollout_ref.actor.policy_loss.prl_reference_regularizer=$reference_regularizer"
      "actor_rollout_ref.actor.policy_loss.prl_reference_epsilon=$reference_epsilon")
    ;;
  *) echo 'FRPO_MODE must be old or current' >&2; exit 2 ;;
esac

PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH+MAX_RESPONSE_LENGTH))}
ROLLOUT_TP=${ROLLOUT_TP:-4}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-256}
ROLLOUT_N=${ROLLOUT_N:-5}
VAL_N=${VAL_N:-16}
OFFLOAD=${OFFLOAD:-True}
experiment_name=${EXPERIMENT_NAME:-$MODEL_NAME-frpo-${FRPO_MODE:-old}-eta$prm_eta-$prm_kl_estimator}
CKPTS_DIR=${CKPTS_DIR:-$DATA_ROOT/ckpts/$project_name/$experiment_name}

"$PYTHON_BIN" -m verl.trainer.main_ppo \
    algorithm.adv_estimator="$ADV_ESTIMATOR" \
    algorithm.gamma=1.0 algorithm.lam=1.0 \
    data.train_files="$TRAIN_FILE" \
    "data.val_files=[\"$VAL_FILE\"]" \
    data.train_batch_size=256 \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.filter_overlong_prompts_workers=8 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr="${LR:-1e-6}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.actor.use_kl_loss="$use_kl_loss" \
    actor_rollout_ref.actor.correct_reverseKL_is=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload="$OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
    actor_rollout_ref.rollout.max_model_len="$((MAX_PROMPT_LENGTH+MAX_RESPONSE_LENGTH))" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$ROLLOUT_MAX_NUM_BATCHED_TOKENS" \
    actor_rollout_ref.rollout.max_num_seqs="$ROLLOUT_MAX_NUM_SEQS" \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.val_kwargs.n="$VAL_N" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward="$use_kl_in_reward" \
    "${FRPO_ARGS[@]}" \
    critic.enable=False \
    trainer.critic_warmup=0 \
    "trainer.logger=$TRAINER_LOGGER" \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.n_gpus_per_node="${N_GPUS:-8}" \
    trainer.nnodes=1 \
    trainer.use_legacy_worker_impl=disable \
    trainer.default_local_dir="$CKPTS_DIR" \
    trainer.save_freq=20 \
    trainer.test_freq=10 \
    trainer.total_epochs=100 \
    trainer.val_before_train=True \
    trainer.total_training_steps=3000 \
    "$@"
