"""Restore the metric history to the last complete optimizer checkpoint after OOM."""
import fcntl,json,shutil,time
from pathlib import Path
from checkpoint_retention import completed_files
from run_qwen3_4b import A,W,PROJECT,name,write

with (W/'suite.lock').open('a') as suite_lock,(A/'frpo-training.lock').open('a') as gpu_lock:
    fcntl.flock(suite_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((W/'state.json').read_text());assert state['status']=='failed' and state['stage']=='grpo_kl_loss-train'
    n=name('grpo_kl_loss');run=A/'runs'/n;root=A/'ckpts'/PROJECT/n
    step=int((root/'latest_checkpointed_iteration.txt').read_text());assert step==225
    completed_files(root/f'global_step_{step}')
    backup=run/'recovery-memory-r2';backup.mkdir(exist_ok=False)
    for filename in ('metrics.jsonl','console.log','config.yaml','working-tree.patch','exit_code',
                     'launch_frpo.sh','train_frpo_reproduce.sh','budget_stopping.py','check_frpo.py',
                     'packages.txt','commit.txt','gpus.csv'):
        if (run/filename).is_file():shutil.copy2(run/filename,backup/filename)
    shutil.copy2(W/'state.json',backup/'pipeline-state-before-resume.json')
    rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(229))
    keep=[r for r in rows if r['step']<=step]
    temp=run/'metrics.resume-partial';temp.write_text(''.join(json.dumps(r)+'\n' for r in keep));temp.replace(run/'metrics.jsonl')
    state.setdefault('interrupted_attempts',[]).append(dict(stage=state['stage'],seconds=state['updated_at']-state['started_at'],
        reason=state['error'],logged_step=228,failed_during_weight_sync_after_next_actor_update=True))
    recovery=dict(method='grpo_kl_loss',checkpoint_step=step,dropped_metric_steps=[226,227,228],
        backup=str(backup),prepared_at=time.time(),
        reason='CUDA OOM in vLLM weight wakeup after training; inactive PyTorch allocation cache is now cleared before wakeup.',
        note='Restored model, Adam optimizer, scheduler, worker RNG and dataloader at225. vLLM sampling after restart is not bitwise identical. Uploaded original SwanLab points226..228 belong to discarded attempt.',
        swanlab_continuation_name=n+'-resume225-r2',runtime_patch=str(W/'runtime-memory-fix-r1/deployment.json'))
    state.setdefault('recoveries',[]).append(recovery);state.update(status='prepared_resume',error=None,updated_at=time.time())
    write(W/'state.json',state);print(json.dumps(recovery,indent=2))
