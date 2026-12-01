# FRPO KTG experiment workflows

Training uses the existing `kl-rl` conda environment. Models, datasets, caches,
metrics and checkpoints stay outside this Git repository under
`/root/autodl-tmp/KL-in-LLM-RL`.

## Qwen3 4B KTG on four A100 GPUs

After preparing and validating the recorded four-GPU profile, resume the durable
training/evaluation queue in the background:

```bash
bash /root/KL-in-LLM-RL/resume_qwen3_4b_ktg_4gpu.sh
```

For an independent fresh training run, choose a new name and checkpoint directory:

```bash
EXPERIMENT_NAME=qwen3-4b-ktg-4gpu-fresh \
CKPTS_DIR=/root/autodl-tmp/KL-in-LLM-RL/ckpts/frpo-qwen3-4b-methods-250/qwen3-4b-ktg-4gpu-fresh \
bash /root/KL-in-LLM-RL/train_qwen3_4b_ktg_4gpu.sh ktg
```

| Setting | Four-GPU KTG |
| --- | --- |
| Physical GPU IDs | 0, 1, 2, 3 |
| GPUs reserved for other work | 4, 5, 6, 7 |
| Model | Qwen3-4B-Base |
| Steps and seed | 250; seed 42 |
| Global batch and PPO mini-batch | 64; 16 |
| Rollouts per prompt | 5 |
| Learning rate | 1e-6 |
| Maximum prompt and response | 2048; 4096 tokens |
| PPO and old/reference log-prob token caps per GPU | 6144 |
| Rollout TP and vLLM GPU fraction | 1; 0.50 |
| KTG future coefficient and local KL coefficient | 4.5; 0.01 |
| Evaluation | n=16, temperature=1, top-p=1, seed=42, TP=1, DP=4 |
| Training watchdog | 72 hours, allowing the slower four-GPU execution |

The four-GPU launcher fixes both `CUDA_VISIBLE_DEVICES=0,1,2,3` and `N_GPUS=4`.
The queue carries the same visibility into model merging and evaluation, and
uses `EVAL_DP=4`. The six earlier completed methods used eight GPUs. Global
learning settings remain the same; microbatch packing, floating-point reduction
and sampling order can differ.

The memory validation used one discarded full-length 2048+4096 update, validation,
weight synchronization and a complete four-rank checkpoint. Its configured cap
was 8192, but every sequence was 6144 tokens, so each microbatch held one sequence.
The formal 6144 cap retains that tested maximum-length packing and prevents
larger packed microbatches. Probe weights do not initialize formal training.

## Caches and credentials

Launchers set all Hugging Face caches before starting programs:

```bash
export HF_HOME=/root/autodl-tmp/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export DIFFUSERS_CACHE=$HF_HOME/diffusers
```

Store the SwanLab key outside the repository in
`/root/.config/frpo/swanlab.env` with file permissions `600`.
Training project: `frpo-qwen3-4b-methods-250`.
The four-GPU restart uses experiment name
`qwen3-4b-ktg-s250-seed42-20261127-v1-4gpu-restart0-20261201`.

## Results and storage

The suite directory is
`/root/autodl-tmp/KL-in-LLM-RL/pipelines/qwen3-4b-methods-s250-20261127-v1`.
It contains `EXPERIMENT_REPORT.html`, `REPRODUCE_COMMANDS.sh`, three benchmark
tables, `state.json`, and per-method overrides. Four-GPU settings, validation and
restart audits are under `ktg-four-gpu-transition-20261201`.

Six benchmarks contain 1546 questions in total. Accuracy/pass@1 is the fraction
of correct samples over all 16 samples per question, not greedy accuracy.
Pass@8 uses the first eight of those samples; pass@16 uses all sixteen.

The disk floor is 80 GiB. Saving requires 140 GiB free before writing.
Training retains the latest checkpoint. After final evaluation, the exact
evaluated BF16 Hugging Face weights replace redundant FSDP model/optimizer copies.
Such final archives support inference but cannot restore optimizer training.
Four- and eight-rank checkpoint archive paths are tested.
