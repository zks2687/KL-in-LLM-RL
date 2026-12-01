"""Wait for throughput search, test plateau/checkpoint integration, launch v2."""
import json
import os
from pathlib import Path
import subprocess
import time
import re
from frpo_execution import frozen_launcher

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK = ASSETS/'optimization-20261125-v2'
PYTHON = '/root/autodl-tmp/conda/envs/kl-rl/bin/python'

def status(stage, **kwargs):
    tmp = WORK/'followup-status.partial'
    tmp.write_text(json.dumps(dict(stage=stage, updated_at=time.time(), **kwargs), indent=2))
    tmp.replace(WORK/'followup-status.json')

def main():
    status('waiting_for_throughput_benchmarks')
    while True:
        current = json.loads((WORK/'status.json').read_text())
        if current['stage'] == 'failed':
            report_path = WORK/'benchmark-report.json'
            if not report_path.exists() or len(json.loads(report_path.read_text())) < 2:
                raise RuntimeError(current)
            break
        if current['stage'] == 'benchmark_complete':
            break
        time.sleep(10)
    report = json.loads((WORK/'benchmark-report.json').read_text())
    # A live shell source update repeated the first completed benchmark. That
    # duplicate was explicitly stopped; recover only the original complete 1/2/3
    # step block, preserving the interruption and raw log as audit evidence.
    for row in report:
        if row['returncode'] and row['tokens']==12288:
            text = (WORK/(row['experiment']+'.log')).read_text()
            blocks = re.findall(r'step:(\d+) - [^\r\n]*?timing_s/step:([\d.]+)', text)
            if [int(x[0]) for x in blocks[:3]] == [1,2,3] and '3/3 [04:20' in text:
                row.update(original_returncode=row['returncode'], returncode=0,
                           recovered_from_first_complete_block=True,
                           step_seconds=[float(x[1]) for x in blocks[:3]],
                           steady_step_seconds=sum(float(x[1]) for x in blocks[1:3])/2)
    (WORK/'audited-benchmark-report.json').write_text(json.dumps(report, indent=2))
    good = [r for r in report if r['returncode']==0 and r['sampled_peak_mib'] <= 36864]
    fastest = min(r['steady_step_seconds'] for r in good)
    winner = min([r for r in good if r['steady_step_seconds'] <= fastest*1.05], key=lambda r:r['sampled_peak_mib'])
    token_budget = winner['tokens']
    env = os.environ.copy()
    env.update(PROFILE='smoke', EXPERIMENT_NAME='frpo-plateau-integration-smoke-v2',
               PROJECT_NAME='frpo-throughput-tuning', REFERENCE_REGULARIZER='tolerance',
               REFERENCE_EPSILON='.2', TRAIN_BATCH_SIZE='8', PPO_MINI_BATCH_SIZE='8',
               MAX_RESPONSE_LENGTH='512', PPO_MAX_TOKEN_LEN_PER_GPU=str(token_budget),
               ROLLOUT_TP='1', ROLLOUT_GPU_MEMORY_UTILIZATION='.55', OFFLOAD='False',
               TOTAL_TRAINING_STEPS='3', TEST_FREQ='1', SAVE_FREQ='-1',
               VAL_BEFORE_TRAIN='True', VAL_MAX_SAMPLES='8', VAL_N='4')
    smoke_extra = [*winner['overrides'], 'trainer.early_stopping.enabled=True',
                   'trainer.early_stopping.min_steps=1', 'trainer.early_stopping.patience=1',
                   'trainer.early_stopping.min_validations=2', 'trainer.early_stopping.min_delta=1.1']
    status('testing_plateau_checkpoint_integration', selected=winner)
    with (WORK/'plateau-integration.log').open('a') as log:
        subprocess.run(['bash', frozen_launcher(), '--foreground', *smoke_extra], env=env,
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    smoke_root = ASSETS/'ckpts/frpo-throughput-tuning/frpo-plateau-integration-smoke-v2'
    stopped = json.loads((smoke_root/'training_stop.json').read_text())
    assert stopped['status']=='complete' and stopped['stop_reason']=='validation_plateau'
    assert stopped['actual_step']==1 and (smoke_root/'global_step_1/actor').is_dir()
    step_seconds = winner['steady_step_seconds']
    # Bound steps using measured throughput; the trainer also checks a nine-hour
    # wall budget at safe boundaries, so response growth cannot extend training indefinitely.
    max_steps = min(600, int((9*3600-1800)/step_seconds)//25*25)
    if max_steps < 250:
        raise RuntimeError('Throughput does not support sufficient plateau observations within budget')
    plan = json.loads((ASSETS/'frpo-budget-plan.json').read_text())
    plan.update(id='frpo-optimized-20261125-v2', throughput_selection=winner,
                expected_target_seconds_per_group=36000, target_seconds_per_group=43200,
                evaluation_checkpoint_policy='best_validation',
                plateau_note='Empirical rule, not proof of global convergence. Math500 is used for selection; other five sets are held out.')
    shared = plan['environment']
    shared.update(PROJECT_NAME='frpo-optimized-10h-v2', TOTAL_TRAINING_STEPS=str(max_steps),
                  PPO_MAX_TOKEN_LEN_PER_GPU=str(token_budget), OFFLOAD='False',
                  ROLLOUT_GPU_MEMORY_UTILIZATION='.55', VAL_MAX_SAMPLES='256', VAL_N='4',
                  TEST_FREQ='25', SAVE_FREQ='25', MAX_CKPTS_TO_KEEP='1')
    plan['training_overrides'] = [*winner['overrides'], 'trainer.max_training_seconds=32400',
       'trainer.early_stopping.enabled=True', 'trainer.early_stopping.min_steps=200',
       'trainer.early_stopping.patience=4', 'trainer.early_stopping.min_validations=9',
       'trainer.early_stopping.min_delta=0.01']
    for group in plan['groups']:
        tag = 'original' if group['regularizer']=='original' else 'tolerance-eps0p2'
        group['name'] = f'qwen3-1.7b-frpo-{tag}-optimized-t{token_budget}-s{max_steps}-seed42-v2'
    path = ASSETS/'frpo-optimized-plan-v2.json'
    path.write_text(json.dumps(plan, indent=2))
    status('formal_pipeline_starting', plan=str(path), selected=winner, max_steps=max_steps)
    subprocess.run([PYTHON, str(ROOT/'frpo_pipeline.py'), str(path)], cwd=ROOT, check=True)
    status('complete', plan=str(path))

if __name__=='__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=str(error))
        raise
