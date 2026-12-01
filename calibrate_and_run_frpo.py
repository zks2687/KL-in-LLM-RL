"""Complete calibration, freeze a conservative time-budget plan, then run it."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
PYTHON = '/root/autodl-tmp/conda/envs/kl-rl/bin/python'
NAME = 'frpo-calibrate-tolerance-b64-l4096-tp1-20261125-01'
STATUS = ASSETS/'calibration-status.json'

def status(stage, **kwargs):
    data = dict(stage=stage, updated_at=time.time(), **kwargs)
    tmp = STATUS.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(STATUS)
    print(json.dumps(data), flush=True)

def wait_for_gpu_lock():
    with (ASSETS/'frpo-training.lock').open('a') as lock:
        deadline = time.time()+180
        while time.time()<deadline:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                time.sleep(5)
        raise RuntimeError('Previous GPU job did not release its lock')

def main():
    # This smoke eval was dispatched separately; never overlap its GPUs.
    status('waiting_for_evaluation_smoke')
    deadline = time.time()+600
    summary = ASSETS/'eval/frpo-eval-debug-02/summary.json'
    while not summary.exists():
        if time.time()>deadline:
            raise RuntimeError('Evaluation smoke did not finish; inspect eval-debug-02 logs')
        time.sleep(5)
    assert json.loads(summary.read_text())['num_questions'] == 8
    wait_for_gpu_lock()
    env = os.environ.copy()
    env.update(PROFILE='smoke', REFERENCE_REGULARIZER='tolerance', REFERENCE_EPSILON='.2',
               EXPERIMENT_NAME=NAME, TOTAL_TRAINING_STEPS='3', SAVE_FREQ='3', TEST_FREQ='3',
               VAL_BEFORE_TRAIN='False', VAL_MAX_SAMPLES='16', VAL_N='1',
               TRAIN_BATCH_SIZE='64', PPO_MINI_BATCH_SIZE='16', MAX_RESPONSE_LENGTH='4096',
               PPO_MAX_TOKEN_LEN_PER_GPU='6144', ROLLOUT_TP='1',
               ROLLOUT_MAX_NUM_BATCHED_TOKENS='8192', ROLLOUT_MAX_NUM_SEQS='64',
               ROLLOUT_GPU_MEMORY_UTILIZATION='.45')
    run = ASSETS/'runs'/NAME
    if not (run/'exit_code').exists():
        status('tolerance_calibration', experiment=NAME)
        with (ASSETS/'tolerance-calibration-launch.log').open('a') as log:
            subprocess.run(['bash', str(ROOT/'launch_frpo.sh'), '--foreground'], env=env,
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert (run/'exit_code').read_text().strip() == '0'
    rows = [json.loads(line)['data'] for line in (run/'metrics.jsonl').read_text().splitlines()]
    assert len(rows)==3, 'Expected three complete calibration steps'
    for row in rows:
        assert math.isfinite(row['actor/grad_norm']) and math.isfinite(row['actor/loss'])
        assert 0 <= row['reward/verifier_accuracy'] <= 1
    times = [row['timing_s/step'] for row in rows]
    slowest = max(times)
    # Nine hours for training, including 30 min for validation/startup; reserve
    # three hours for variance, merging and matched six-benchmark inference.
    # A further 1.5x slowdown margin covers response growth during training.
    steps = min(200, int((9*3600-1800)/(slowest*1.5))//10*10)
    if steps<40:
        raise RuntimeError('Measured throughput is too slow for a useful <=12h comparison')
    shared = dict(PROFILE='reproduce', FRPO_MODE='old', PROJECT_NAME='frpo-tolerance-12h',
                  REFERENCE_EPSILON='.2', SEED='42', FRPO_ETA='100', LR='1e-6',
                  TRAIN_BATCH_SIZE='64', PPO_MINI_BATCH_SIZE='16', MAX_PROMPT_LENGTH='2048',
                  MAX_RESPONSE_LENGTH='4096', PPO_MAX_TOKEN_LEN_PER_GPU='6144',
                  ROLLOUT_TP='1', ROLLOUT_N='5', ROLLOUT_MAX_NUM_BATCHED_TOKENS='8192',
                  ROLLOUT_MAX_NUM_SEQS='64', ROLLOUT_GPU_MEMORY_UTILIZATION='.45',
                  VAL_MAX_SAMPLES='64', VAL_N='1', VAL_BEFORE_TRAIN='True', TEST_FREQ='25',
                  SAVE_FREQ='50', TOTAL_TRAINING_STEPS=str(steps), MAX_CKPTS_TO_KEEP='2',
                  PRM_KL_ESTIMATOR='reverse_k1', PRM_K3_FUTURE_BASELINE='False',
                  PRM_LENGTH_NORMALIZE='False', PRM_CLIP_LOW='inf', PRM_CLIP_HIGH='inf',
                  OFFLOAD='True', N_GPUS='8', CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
                  DATA_ROOT=str(ASSETS), MODEL_PATH=str(ASSETS/'models/Qwen3-1.7B-Base'),
                  TRAIN_FILE=str(ASSETS/'data/dapo_filter.parquet'),
                  VAL_FILE=str(ASSETS/'data/math500/test.parquet'))
    plan = dict(id='frpo-budget-20261125-v1', calibration_experiment=NAME,
                calibration_step_seconds=times, training_slowdown_margin=1.5,
                estimated_training_seconds_with_margin=steps*slowest*1.5,
                target_seconds_per_group=43200, environment=shared,
                evaluation_environment=dict(EVAL_N='8', EVAL_MAX_RESPONSE_LENGTH='4096',
                                            EVAL_MAX_MODEL_LEN='6144', EVAL_DP='8'),
                groups=[dict(regularizer='original', name=f'qwen3-1.7b-frpo-original-old-b64-l4096-s{steps}-seed42-12h-v1'),
                        dict(regularizer='tolerance', name=f'qwen3-1.7b-frpo-tolerance-eps0p2-old-b64-l4096-s{steps}-seed42-12h-v1')])
    path = ASSETS/'frpo-budget-plan.json'
    path.write_text(json.dumps(plan, indent=2))
    status('formal_pipeline_starting', plan=str(path), steps=steps, calibration_step_seconds=times)
    subprocess.run([PYTHON, str(ROOT/'frpo_pipeline.py'), str(path)], check=True, cwd=ROOT)
    status('complete', plan=str(path))

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=str(error))
        raise
