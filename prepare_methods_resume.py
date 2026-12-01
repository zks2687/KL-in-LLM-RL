"""Audit and roll back metrics to the last complete checkpoint after disk-guard stop."""
import fcntl
import json
from pathlib import Path
import shutil
import time
from checkpoint_retention import completed_files

assets = Path('/root/autodl-tmp/KL-in-LLM-RL')
work = assets/'pipelines/ktg-grpo-s250-20261125-v1'
with (work/'suite.lock').open('a') as suite_lock, (assets/'frpo-training.lock').open('a') as gpu_lock:
    fcntl.flock(suite_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(gpu_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads((work/'state.json').read_text())
    assert state['status'] == 'failed' and state['stage'] == 'grpo_kl_loss-train'
    plan = json.loads((work/'plan.json').read_text())
    group = next(g for g in plan['groups'] if g['method']=='grpo_kl_loss')
    run = assets/'runs'/group['name']
    checkpoint_root = assets/'ckpts'/plan['project']/group['name']
    step = int((checkpoint_root/'latest_checkpointed_iteration.txt').read_text())
    assert step == 125
    completed_files(checkpoint_root/f'global_step_{step}')
    revision = len(state.get('recoveries',[]))+2
    backup = run/f'recovery-20261126-r{revision}'
    backup.mkdir()
    for filename in ('metrics.jsonl','console.log','config.yaml','working-tree.patch','exit_code',
                     'launch_frpo.sh','train_frpo_reproduce.sh','budget_stopping.py','check_frpo.py',
                     'packages.txt','commit.txt','gpus.csv'):
        if (run/filename).is_file():
            shutil.copy2(run/filename,backup/filename)
    shutil.copy2(work/'state.json',backup/'pipeline-state-before-resume.json')
    current_rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    source_metrics = run/'metrics.jsonl'
    rows = current_rows
    if not rows or max(row['step'] for row in rows) < step:
        # Legacy FileLogger opened the file in wb during the first failed resume.
        # The pre-recovery audit copy remains the authoritative source.
        sources = list(run.glob('recovery-*/metrics.jsonl'))
        for candidate in sources:
            candidate_rows = [json.loads(line) for line in candidate.read_text().splitlines()]
            if candidate_rows and max(row['step'] for row in candidate_rows) >= step:
                rows,source_metrics = candidate_rows,candidate
                break
    dropped = [row['step'] for row in current_rows if row['step'] > step]
    keep = [row for row in rows if row['step'] <= step]
    assert max(row['step'] for row in keep) == step
    temp = run/'metrics.resume-partial'
    temp.write_text(''.join(json.dumps(row)+'\n' for row in keep))
    temp.replace(run/'metrics.jsonl')
    state.setdefault('interrupted_attempts',[]).append(dict(stage=state['stage'],
        seconds=state['updated_at']-state['started_at'],reason=state['error'],
        stopped_after_step=max((row['step'] for row in current_rows),default=step)))
    recovery = dict(method=group['method'],checkpoint_step=step,dropped_metric_steps=dropped,
        backup=str(backup),prepared_at=time.time(),
        source_metrics=str(source_metrics),
        reason=('Transient reserve below 110 GiB was incorrectly latched as fatal while free space remained above 80 GiB.'
                if revision==2 else 'Resume compatibility fix: accept legacy owned best-snapshot names and append local metric logs.'),
        note='Optimizer, scheduler, worker RNG and dataloader restored. vLLM sampling across restart is not bitwise identical.',
        swanlab_continuation_name=group['name']+'-resume'+str(step)+f'-r{revision}')
    state.setdefault('recoveries',[]).append(recovery)
    state.update(status='prepared_resume',error=None,updated_at=time.time())
    (work/'state.json').write_text(json.dumps(state,indent=2))
    print(json.dumps(recovery,indent=2))
