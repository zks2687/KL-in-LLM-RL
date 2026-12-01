"""Preserve the interrupted11-step attempt and prepare only KTG to restart fresh."""
import fcntl,hashlib,json,time
from pathlib import Path
from run_qwen3_4b import A,W,R,PROJECT,METHODS,name,write,render

with (W/'suite.lock').open('a') as suite,(A/'frpo-training.lock').open('a') as gpu:
    fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((W/'state.json').read_text())
    assert state['status']=='paused' and state['stage']=='ktg-paused-for-reboot'
    pause=json.loads((W/'pause-request.json').read_text())
    assert pause['needs_restart_from_base'] and pause['complete_checkpoint_step'] is None
    assert all(m+'-eval' in state['completed'] for m in METHODS if m!='ktg')
    assert 'ktg-train' not in state['completed']
    n=name('ktg');run=A/'runs'/n;ckpt=A/'ckpts'/PROJECT/n
    assert not (ckpt/'latest_checkpointed_iteration.txt').exists()
    assert not list(ckpt.glob('global_step_*'))
    assert not (A/'eval'/(n+'-eval16')/'results.jsonl').exists()
    rows=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(12))
    audit=W/'restart-ktg-after-reboot-20261201';audit.mkdir(exist_ok=False)
    write(audit/'state-before.json',state);write(audit/'pause-record.json',pause)
    target=A/'runs'/(n+'-interrupted-before-reboot-20261201')
    # Both rename targets are explicitly within this suite's existing data root.
    assert run.resolve()==run and run.parent==A/'runs' and not target.exists()
    assert target.parent.resolve()==(A/'runs').resolve()
    assert ckpt.resolve()==ckpt and ckpt.parent==A/'ckpts'/PROJECT
    metrics_digest=hashlib.sha256((run/'metrics.jsonl').read_bytes()).hexdigest()
    run.rename(target)
    ckpt.rename(audit/'checkpoint-metadata-before-restart')
    record=dict(method='ktg',from_step=0,discarded_logged_steps=list(range(12)),
        reason='Explicit user resume after server reboot; no complete checkpoint existed before pause.',
        previous_run_directory=str(target),previous_metrics_sha256=metrics_digest,
        checkpoint_metadata_backup=str(audit/'checkpoint-metadata-before-restart'),
        prepared_at=time.time(),source_model=str(A/'models/Qwen3-4B-Base'),
        swanlab_experiment_name=n+'-restart0-20261201',
        note='The eleven interrupted updates are retained for audit but excluded from the new0..250 curve. Fresh optimizer, scheduler, RNG and dataloader initialization with seed42.')
    state.setdefault('restarts',[]).append(record)
    state.setdefault('interrupted_attempts',[]).append(dict(stage='ktg-train',
        seconds=pause['paused_at']-pause['state_before']['started_at'],
        reason='User pause before reboot; restart from Base',logged_step=11,all_updates_discarded=True))
    state.update(status='prepared_restart',stage='ktg-restart-prepared',error=None,
        last_checked_step=0,stage_pid=None,updated_at=time.time(),pause_lifted_at=time.time())
    write(W/'state.json',state);write(audit/'restart.json',record);render()
    print(json.dumps(record,indent=2))
