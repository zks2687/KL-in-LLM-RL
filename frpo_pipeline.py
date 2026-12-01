"""Run a frozen budget plan sequentially, retaining stage state and all logs."""
import fcntl
import json
import os
import signal
import shutil
from pathlib import Path
import subprocess
import sys
import time
from frpo_execution import frozen_launcher

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
PYTHON = '/root/autodl-tmp/conda/envs/kl-rl/bin/python'

def main():
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text())
    work = ASSETS/'pipelines'/plan['id']
    work.mkdir(parents=True, exist_ok=True)
    lock = (work/'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Keep the exact orchestration/evaluation sources alongside the result.
    snapshot = work/'scripts'
    snapshot.mkdir(exist_ok=True)
    for filename in ('frpo_pipeline.py', 'eval_frpo_vllm.sh', 'compare_frpo_results.py',
                     'calibrate_and_run_frpo.py', 'launch_frpo.sh', 'finish_optimized_frpo.py'):
        if not (snapshot/filename).exists():
            shutil.copy2(ROOT/filename, snapshot/filename)
    if not (work/'plan.json').exists():
        shutil.copy2(plan_path, work/'plan.json')
    state_path = work/'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'completed': []}

    def save():
        state['updated_at'] = time.time()
        tmp = state_path.with_suffix('.partial')
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(state_path)

    def stage(label, command, env):
        if label in state['completed']:
            return
        state.update(stage=label, status='running', started_at=time.time(), command=command)
        save()
        group = label.split('-')[0]
        spent = state.setdefault('group_wall_seconds', {})
        remaining = float(plan.get('target_seconds_per_group', 43200))-spent.get(group, 0.)
        if remaining <= 0:
            raise RuntimeError(f'{group} exhausted its 12-hour wall-time budget')
        with (work/(label+'.log')).open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            state['stage_pid'] = process.pid
            save()
            try:
                returncode = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                # Only this isolated subprocess group is signaled; never ray stop
                # or broad pkill against other user workloads.
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                returncode = 124
        spent[group] = spent.get(group, 0.)+time.time()-state['started_at']
        if returncode:
            state.update(status='failed', returncode=returncode)
            save()
            raise RuntimeError(f'{label} failed: see {work}/{label}.log')
        state['completed'].append(label)
        state['last_stage_seconds'] = time.time()-state['started_at']
        save()

    for group in plan['groups']:
        env = os.environ.copy()
        env.update({k: str(v) for k, v in plan['environment'].items()})
        env.update(REFERENCE_REGULARIZER=group['regularizer'], EXPERIMENT_NAME=group['name'])
        env['PYTHONPATH'] = str(ROOT/'verl')
        name = group['name']
        env['RUN_DIR'] = str(ASSETS/'runs'/name)
        env['CKPTS_DIR'] = str(ASSETS/'ckpts'/env['PROJECT_NAME']/name)
        env.pop('EVAL_SMOKE_FILE', None)
        stage(group['regularizer']+'-train', ['bash', frozen_launcher(), '--foreground',
                                            *plan.get('training_overrides', [])], env)
        ckpt_root = ASSETS/'ckpts'/env['PROJECT_NAME']/name
        expected_step = int(env['TOTAL_TRAINING_STEPS'])
        checkpoint = ckpt_root/f'global_step_{expected_step}'/'actor'
        evaluation_model = None
        if plan.get('evaluation_checkpoint_policy') == 'best_validation':
            stopping = json.loads((ckpt_root/'training_stop.json').read_text())
            assert stopping['status'] == 'complete', stopping
            state.setdefault('model_selection', {})[group['regularizer']] = stopping
            save()
            if stopping['best_step'] == 0:
                evaluation_model = stopping['initial_model']
            else:
                checkpoint = Path(stopping['selected_actor'])
        if evaluation_model is None and not checkpoint.is_dir():
            raise RuntimeError(f'Selected checkpoint missing: {checkpoint}')
        merged = ASSETS/'merged_models'/name
        if evaluation_model is None:
            stage(group['regularizer']+'-merge', [PYTHON, '-m', 'verl.model_merger', 'merge',
                  '--backend', 'fsdp', '--local_dir', str(checkpoint), '--target_dir', str(merged)], env)
            evaluation_model = str(merged)
        env.update({k: str(v) for k, v in plan['evaluation_environment'].items()})
        stage(group['regularizer']+'-eval', ['bash', str(ROOT/'eval_frpo_vllm.sh'), evaluation_model, name], env)
    stage('comparison', [PYTHON, str(ROOT/'compare_frpo_results.py'), str(plan_path)], env)
    state.update(status='complete', stage='complete')
    save()

if __name__ == '__main__':
    main()
