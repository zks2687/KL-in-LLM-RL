"""Audit and roll back only interrupted tolerance metrics to complete checkpoint50."""
import fcntl,json,shutil,time
from checkpoint_retention import completed_files
from run_qwen3_4b import A,W,PROJECT,name,write

with (W/'suite.lock').open('a') as suite_lock,(A/'frpo-training.lock').open('a') as gpu_lock:
    fcntl.flock(suite_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((W/'state.json').read_text())
    assert state['status']=='failed' and state['stage']=='frpo_tolerance-train'
    assert 'Disk below80GiB' in state['error']
    n=name('frpo_tolerance');run=A/'runs'/n;root=A/'ckpts'/PROJECT/n
    step=int((root/'latest_checkpointed_iteration.txt').read_text());assert step==50
    files=completed_files(root/f'global_step_{step}');assert files
    actor=root/f'global_step_{step}/actor'
    for kind in ('model','optim','extra_state'):
        assert len(list(actor.glob(f'{kind}_world_size_8_rank_*.pt')))==8
    rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(64))
    backup=run/'recovery-disk-r1';backup.mkdir(exist_ok=False)
    for filename in ('metrics.jsonl','console.log','config.yaml','working-tree.patch','exit_code',
                     'launch_frpo.sh','train_frpo_reproduce.sh','budget_stopping.py','check_frpo.py',
                     'packages.txt','commit.txt','gpus.csv'):
        if (run/filename).is_file():shutil.copy2(run/filename,backup/filename)
    shutil.copy2(W/'state.json',backup/'pipeline-state-before-resume.json')
    keep=[r for r in rows if r['step']<=step]
    temp=run/'metrics.resume-partial'
    temp.write_text(''.join(json.dumps(r)+'\n' for r in keep));temp.replace(run/'metrics.jsonl')
    state.setdefault('interrupted_attempts',[]).append(dict(stage=state['stage'],
        seconds=state['updated_at']-state['started_at'],reason=state['error'],logged_step=63))
    recovery=dict(method='frpo_tolerance',checkpoint_step=step,dropped_metric_steps=list(range(51,64)),
        backup=str(backup),prepared_at=time.time(),
        reason='Disk guard sampled below80GiB and latched until a later check; corrected to check live space every15s. Per-directory XFS allocation hints bound speculative checkpoint allocation.',
        note='Restores model, Adam optimizer, scheduler, worker RNG and dataloader at50. Restarted vLLM sampling is not bitwise identical. Original uploaded points51..63 are discarded; raw logs preserved.',
        swanlab_continuation_name=n+'-resume50-disk-r1',runtime_patch=str(W/'runtime-disk-fix-r1/deployment.json'))
    state.setdefault('recoveries',[]).append(recovery)
    state.update(status='prepared_resume',error=None,updated_at=time.time())
    write(W/'state.json',state);print(json.dumps(recovery,indent=2))
