"""Sequential fixed-step KTG/GRPO suite with server-side health and disk guards."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
from experiment_storage import StorageGuard
from frpo_execution import frozen_launcher
from methods_experiment_document import nested_metrics, render_document

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
SUITE_ID = os.environ.get('SUITE_ID','ktg-grpo-s250-20261125-v1')
RUN_TAG = os.environ.get('RUN_TAG','20261125-v1')
if not all(re.fullmatch(r'[A-Za-z0-9_-]+',value) for value in (SUITE_ID,RUN_TAG)):
    raise ValueError('SUITE_ID and RUN_TAG must be plain filename components')
WORK = ASSETS/'pipelines'/SUITE_ID
PYTHON = '/root/autodl-tmp/conda/envs/kl-rl/bin/python'
PROJECT = 'frpo-ktg-methods-250'
METHODS = tuple(os.environ.get('EXPERIMENT_METHODS','ktg,grpo_no_kl,grpo_kl_loss,grpo_kl_reward').split(','))
if not METHODS or any(method not in ('ktg','grpo_no_kl','grpo_kl_loss','grpo_kl_reward',
        'frpo_local_loss','frpo_local_loss_tolerance') for method in METHODS):
    raise ValueError('Invalid EXPERIMENT_METHODS')


def atomic_json(path,data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data,indent=2))
    temporary.replace(path)


def cache_environment():
    base = '/root/autodl-tmp/huggingface'
    return dict(HF_HOME=base,HF_HUB_CACHE=base+'/hub',HF_DATASETS_CACHE=base+'/datasets',
                TRANSFORMERS_CACHE=base+'/transformers',DIFFUSERS_CACHE=base+'/diffusers')


def inspect_training(name,method):
    path = ASSETS/'runs'/name/'metrics.jsonl'
    if not path.exists():
        return 0
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # Writer may be in the middle of its final append.
    for row in rows:
        if row['step'] == 0:
            continue
        data = row['data']
        for key in ('actor/loss','actor/grad_norm','reward/verifier_accuracy'):
            if key not in data or not math.isfinite(data[key]):
                raise RuntimeError(f'{method} step {row["step"]}: missing/nonfinite {key}')
        if not 0 <= data['reward/verifier_accuracy'] <= 1:
            raise RuntimeError(f'Verifier reward outside [0,1] at step {row["step"]}')
        if method in ('ktg','grpo_kl_loss','frpo_local_loss','frpo_local_loss_tolerance') and not math.isfinite(data['actor/kl_loss']):
            raise RuntimeError(f'Non-finite differentiable KL at step {row["step"]}')
        if method.startswith('frpo_local_loss'):
            if not math.isfinite(data.get('actor/frpo_local_loss',float('nan'))):
                raise RuntimeError('Split-local loss branch is missing or non-finite in actual actor metrics')
        if method == 'ktg':
            for key in ('ktg/old_k3_mean','ktg/normalized_future_mean','ktg/correction_mean'):
                if not math.isfinite(data[key]) or data[key] < 0:
                    raise RuntimeError(f'Invalid {key} at step {row["step"]}')
    return max((row['step'] for row in rows),default=0)


def terminate_stage_session(process):
    """Ray workers own process groups but stay in this owned stage session."""
    def members():
        found=[]
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                pid=int(path.parent.name)
                if os.getsid(pid)==process.pid and path.read_bytes():
                    found.append(pid)
            except (OSError,ProcessLookupError):
                pass
        return found
    for pid in members():
        try: os.kill(pid,signal.SIGTERM)
        except ProcessLookupError: pass
    deadline=time.time()+20
    while members() and time.time()<deadline:
        time.sleep(.5)
    for pid in members():
        try: os.kill(pid,signal.SIGKILL)
        except ProcessLookupError: pass
    process.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--start',action='store_true')
    args = parser.parse_args()
    os.environ.update(cache_environment())
    WORK.mkdir(parents=True,exist_ok=True)
    if args.start:
        with (WORK/'supervisor.log').open('a') as stream:
            process=subprocess.Popen([PYTHON,'-u',str(Path(__file__).resolve())],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(supervisor_pid=process.pid,work=str(WORK))))
        return
    signal.signal(signal.SIGINT,signal.default_int_handler)
    def terminate(_signum,_frame):
        raise KeyboardInterrupt('Suite termination requested')
    signal.signal(signal.SIGTERM,terminate)
    with (WORK/'suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = WORK/'plan.json'
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
        else:
            plan = dict(id=WORK.name,project=PROJECT,model=str(ASSETS/'models/Qwen3-1.7B-Base'),
                training_steps=250,evaluation_checkpoint_policy='final_step_250',
                local_kl_coef=float(os.environ.get('LOCAL_KL_COEF','.01')),
                reward_kl_coef=float(os.environ.get('REWARD_KL_COEF','.01')),
                ktg_beta=float(os.environ.get('KTG_BETA','4.5')),
                groups=[dict(method=method,name=f'qwen3-1.7b-{method}-s250-seed42-{RUN_TAG}',
                    evaluation_tag=f'qwen3-1.7b-{method}-s250-seed42-{RUN_TAG}-eval16') for method in METHODS],
                cache_environment=cache_environment(),health_steps=20,stable_poll_seconds=300,
                disk_floor_gib=80,disk_write_reserve_gib=30,
                ktg_source_sha256=hashlib.sha256((ROOT/'experiment_sources/ktg-paper.pdf').read_bytes()).hexdigest(),
                frpo_source='https://arxiv.org/html/2601.10201')
            if all(method.startswith('frpo_local_loss') for method in METHODS):
                plan.update(algorithm_family='frpo_local_placement',frpo_eta=100,
                    local_kl_coef=.01,training_steps=250,
                    comparison_limit='Historical original FRPO evaluated step275; only the two new groups share fixed250 budget.')
            atomic_json(plan_path,plan)
        state_path = WORK/'state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(status='prepared',completed=[])
        if plan.get('algorithm_family')=='frpo_local_placement':
            from refresh_experiment_catalog import register_suite
            register_suite(WORK)
        def save(**changes):
            state.update(updated_at=time.time(),**changes)
            atomic_json(state_path,state)
            if plan.get('algorithm_family')=='frpo_local_placement':
                from refresh_experiment_catalog import publish
                publish()
                catalog=ASSETS/'pipelines/ktg-grpo-s250-20261125-v1'
                for filename in ('EXPERIMENT_REPORT.html','experiment_report.json','pass_at_1.csv',
                                 'pass_at_8.csv','pass_at_16.csv','REPRODUCE_COMMANDS.sh'):
                    shutil.copy2(catalog/filename,WORK/filename)
            else:
                render_document(ASSETS,WORK,plan,state)
        # Keep the original launched sources immutable; recovery uses a new revision.
        revision=os.environ.get('EXECUTION_REVISION','r3')
        if not re.fullmatch(r'r[0-9]+',revision):raise ValueError('Invalid execution revision')
        snapshot = WORK/('scripts-'+revision)
        snapshot.mkdir(exist_ok=True)
        for filename in ('run_methods_250.py','launch_methods_250.sh','frpo_methods.py',
                         'experiment_storage.py','methods_experiment_document.py',
                         'frpo_execution.py','checkpoint_retention.py','eval_frpo_vllm.sh','check_methods_storage.py'):
            if not (snapshot/filename).exists() or state.get('status') == 'prepared':
                shutil.copy2(ROOT/filename,snapshot/filename)
        if plan.get('algorithm_family')=='frpo_local_placement':
            for filename in ('launch_frpo_local_250.sh','refresh_experiment_catalog.py','render_experiment_report.py'):
                if not (snapshot/filename).exists():
                    shutil.copy2(ROOT/filename,snapshot/filename)
        for relative in ('verl/verl/trainer/ppo/ktg.py','verl/verl/trainer/ppo/ray_trainer.py',
                         'verl/verl/trainer/ppo/core_algos.py','verl/verl/trainer/ppo/budget_stopping.py',
                         'verl/verl/trainer/config/ppo_trainer.yaml','verl/verl/workers/actor/dp_actor.py',
                         'verl/verl/utils/tracking.py','verl/verl/trainer/ppo/frpo_local.py',
                         'verl/verl/workers/config/actor.py','verl/verl/trainer/config/actor/actor.yaml',
                         'verl/tests/trainer/ppo/test_frpo_local.py','verl/verl/workers/utils/losses.py'):
            target = snapshot/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists() or state.get('status') == 'prepared':
                shutil.copy2(ROOT/relative,target)
        launch = snapshot/'launch_methods_250.sh'
        if 'ROOT=$(cd' in launch.read_text():
            launch.write_text(launch.read_text().replace(
                'ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
                'ROOT=/root/KL-in-LLM-RL',1))
        evaluation = snapshot/'eval_frpo_vllm.sh'
        if 'ROOT=$(cd' in evaluation.read_text():
            evaluation.write_text(evaluation.read_text().replace(
                'ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
                'ROOT=/root/KL-in-LLM-RL',1))
        old_plan = json.loads((ASSETS/'frpo-optimized-plan-v2.json').read_text())
        old_runs = [ASSETS/'ckpts'/old_plan['environment']['PROJECT_NAME']/g['name'] for g in old_plan['groups']]
        new_runs = [ASSETS/'ckpts'/PROJECT/g['name'] for g in plan['groups']]
        guard = StorageGuard(ASSETS,old_runs+new_runs,WORK/'storage-cleanup.jsonl')
        def completed_runs():
            return old_runs + [ASSETS/'ckpts'/PROJECT/g['name'] for g in plan['groups']
                               if g['method']+'-train' in state['completed']]
        save()
        if args.prepare_only or state.get('status') in ('complete','stopped_by_user'):
            return
        active_run = None
        def stage(label,command,env,group=None,timeout=4*3600):
            if label in state['completed']:
                return
            protected = active_run if label.endswith('-train') else None
            guard.ensure(completed_runs(),protected,require_reserve=True)
            started = time.time()
            save(status='running',stage=label,started_at=started,command=command,last_checked_step=0,error=None)
            stop_guard = threading.Event()
            errors = []
            def storage_watch():
                while not stop_guard.wait(15):
                    try:
                        guard.ensure(completed_runs(),protected,require_reserve=False)
                    except BaseException as error:
                        errors.append(str(error))
                        return
            thread = threading.Thread(target=storage_watch,daemon=True)
            with (WORK/(label+'.log')).open('a') as log:
                process = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(stage_pid=process.pid)
                thread.start()
                try:
                    while True:
                        if errors:
                            raise RuntimeError(errors[0])
                        if time.time()-started > timeout:
                            raise TimeoutError(f'{label} exceeded {timeout/3600} hours')
                        if group and label.endswith('-train'):
                            step = inspect_training(group['name'],group['method'])
                            state['last_checked_step'] = step
                            if step >= 20 and group['method'] not in state.setdefault('healthy_20_steps',[]):
                                state['healthy_20_steps'].append(group['method'])
                                print(f'{group["method"]}: first 20 training steps healthy; switching to 5-minute checks',flush=True)
                            save()
                            interval = 300 if step >= 20 else 15
                        else:
                            interval = 60
                        try:
                            code = process.wait(timeout=interval)
                            break
                        except subprocess.TimeoutExpired:
                            pass
                    if code:
                        raise RuntimeError(f'{label} exited {code}')
                except BaseException:
                    terminate_stage_session(process)
                    raise
                finally:
                    stop_guard.set()
                    thread.join(timeout=5)
            if label.endswith('-train'):
                assert inspect_training(group['name'],group['method']) == 250
                tracker = ASSETS/'ckpts'/PROJECT/group['name']/'training_stop.json'
                stopping = json.loads(tracker.read_text())
                assert stopping['status']=='complete' and stopping['actual_step']==250
                assert stopping['stop_reason']=='max_steps'
            if label.endswith('-eval'):
                result = nested_metrics(ASSETS/'eval'/group['evaluation_tag'])
                previous = state.get('question_fingerprint')
                assert previous in (None,result['question_fingerprint']), 'Evaluation question/prompt mismatch'
                state['question_fingerprint'] = result['question_fingerprint']
            state['completed'].append(label)
            prior_seconds = sum(attempt['seconds'] for attempt in state.get('interrupted_attempts',[])
                                if attempt['stage']==label)
            state.setdefault('stage_seconds',{})[label] = prior_seconds+time.time()-started
            save()
            if label.endswith('-train') and plan.get('algorithm_family')=='frpo_local_placement':
                from checkpoint_selection_policy import enforce
                with (WORK/'storage-cleanup.lock').open('a') as cleanup_lock:
                    fcntl.flock(cleanup_lock,fcntl.LOCK_EX)
                    enforce(dict(method=group['method'],name=group['name'],
                        run=str(ASSETS/'ckpts'/PROJECT/group['name']),evaluation_step=250,
                        maximum_step=250,active=False),ASSETS/'ckpts',WORK/'checkpoint-policy-cleanup.jsonl')
                save()
        try:
            dependency = ASSETS/'pipelines/frpo-pass16-20261125-v1/state.json'
            save(status='waiting',stage='waiting_for_previous_pass16')
            while True:
                previous = json.loads(dependency.read_text())
                if previous['status'] == 'complete':
                    break
                if previous['status'] == 'failed':
                    raise RuntimeError('Previous pass@16 evaluation failed; resolve it first')
                time.sleep(30)
            for group in plan['groups']:
                method,name = group['method'],group['name']
                active_run = ASSETS/'ckpts'/PROJECT/name
                env = os.environ.copy()
                env.update(cache_environment())
                env.update(EXPERIMENT_NAME=name,PROJECT_NAME=PROJECT,LOCAL_KL_COEF=str(plan['local_kl_coef']),
                    REWARD_KL_COEF=str(plan['reward_kl_coef']),KTG_BETA=str(plan['ktg_beta']),PYTHONPATH=str(ROOT/'verl'),
                    MODEL_PATH=plan['model'],DATA_ROOT=str(ASSETS),
                    TRAIN_FILE=str(ASSETS/'data/dapo_filter.parquet'),VAL_FILE=str(ASSETS/'data/math500/test.parquet'),
                    RUN_DIR=str(ASSETS/'runs'/name),CKPTS_DIR=str(active_run),STORAGE_GUARD_PLAN=str(WORK))
                extra = []
                fresh=state.get('fresh_restarts',{}).get(method)
                if fresh:
                    extra=['trainer.experiment_name='+fresh['swanlab_name']]
                recovery = next((r for r in reversed(state.get('recoveries',[])) if r['method']==method),None)
                if recovery and method+'-train' not in state['completed']:
                    env['FRPO_RESUME'] = '1'
                    extra = ['trainer.resume_mode=auto','trainer.val_before_train=False',
                             'trainer.experiment_name='+recovery['swanlab_continuation_name']]
                if method+'-train' not in state['completed']:
                    env['FRPO_LAUNCHER'] = frozen_launcher()
                stage(method+'-train',['bash',str(launch),method,'--foreground',*extra],env,group,timeout=12*3600)
                checkpoint = active_run/'global_step_250/actor'
                merged = ASSETS/'merged_models'/name
                stage(method+'-merge',[PYTHON,'-m','verl.model_merger','merge','--backend','fsdp',
                    '--local_dir',str(checkpoint),'--target_dir',str(merged)],env,group,timeout=1800)
                env.update(EVAL_N='16',EVAL_DP='8',EVAL_MAX_RESPONSE_LENGTH='4096',EVAL_MAX_MODEL_LEN='6144')
                env.pop('EVAL_SMOKE_FILE',None)
                stage(method+'-eval',['bash',str(evaluation),str(merged),group['evaluation_tag']],env,group)
            active_run = None
            save(status='complete',stage='complete')
        except BaseException as error:
            save(status='failed',error=str(error))
            raise


if __name__ == '__main__':
    main()
