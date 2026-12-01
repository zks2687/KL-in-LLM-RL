"""4B storage policy: latest full state while training; single HF archive after eval."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

A = Path('/root/autodl-tmp/KL-in-LLM-RL')
W = A/'pipelines/qwen3-4b-methods-s250-20261127-v1'
BASE = A/'ckpts/frpo-qwen3-4b-methods-250'
GIB = 1024**3

def weight_info(path):
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(bytes=path.stat().st_size,sha256=digest)

def checked(run):
    run=Path(run).absolute()
    assert run.parent==BASE and run.resolve()==run and not run.is_symlink()
    return run

def journal(**record):
    W.mkdir(parents=True,exist_ok=True)
    with (W/'storage-policy.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),**record))+'\n')

def retire_resume_source(run):
    """Native rotation forgets the loaded checkpoint on restart; retire it once
    a newer full model/optimizer/RNG/dataloader checkpoint has committed.
    Only sources explicitly recorded in this suite's recovery journal qualify.
    """
    run=checked(run)
    state=json.loads((W/'state.json').read_text())
    tracker=run/'latest_checkpointed_iteration.txt'
    if not tracker.exists():return []
    latest=int(tracker.read_text())
    candidates={int(r['checkpoint_step']) for r in state.get('recoveries',[])
        if run.name==f"qwen3-4b-{r['method']}-s250-seed42-20261127-v1"
        and int(r['checkpoint_step'])<latest}
    candidates=[run/f'global_step_{step}' for step in candidates
                if (run/f'global_step_{step}').exists()]
    if not candidates:return []
    from checkpoint_retention import completed_files
    completed_files(run/f'global_step_{latest}')
    removed=[]
    for old in candidates:
        assert old.parent==run and old.resolve()==old and not old.is_symlink()
        assert all(not p.is_symlink() for p in old.rglob('*'))
        assert int(tracker.read_text())>=latest
        shutil.rmtree(old);removed.append(str(old))
        journal(event='retired_superseded_resume_source',path=str(old),replacement_step=latest)
    return removed

def reserve(run):
    run=checked(run)
    with (W/'storage-policy.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        from xfs_checkpoint_policy import configure_run
        attributes=configure_run(run,BASE)
        journal(event='checkpoint_allocation_policy',directories=attributes)
        retire_resume_source(run)
        free=shutil.disk_usage(A).free/GIB
        # A complete 4B FSDP checkpoint is expected <55GiB. No active weights deleted.
        if free<140:
            from experiment_storage import StorageGuard
            guard=StorageGuard(A,[run],W/'storage-cleanup.jsonl',reserve_gib=60)
            # Only at the synchronous save boundary, before writer starts. Preserve
            # previous model/RNG/data; retire optimizer if necessary to write safely.
            guard.compact(run,include_latest=True)
            free=shutil.disk_usage(A).free/GIB
        if free<140:raise RuntimeError(f'4B save needs 140GiB free (80 floor +60 write reserve); have {free:.1f}')
        journal(event='pre_save_reserve',run=str(run),free_gib=free)
        return free

def archive(run,merged,evaluation_tag):
    """Keep the exact BF16 model used for evaluation at the final checkpoint path."""
    run=checked(run); merged=Path(merged)
    assert merged.parent==A/'merged_models' and merged.name==run.name
    assert merged.resolve()==merged and not merged.is_symlink()
    actor=run/'global_step_250/actor'; destination=actor/'huggingface'
    manifest=run/'inference-archive.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('status')=='complete':return
    result=A/'eval'/evaluation_tag/'nested_pass8_pass16.json'
    assert json.loads(result.read_text())['num_questions']==1546
    stop=json.loads((run/'training_stop.json').read_text())
    assert stop['actual_step']==250 and stop['status']=='complete'
    recovering=manifest.exists()
    inference=destination if recovering and not merged.exists() else merged
    weights=sorted(inference.glob('*.safetensors'));assert weights
    index=inference/'model.safetensors.index.json'
    if index.exists():assert set(json.loads(index.read_text())['weight_map'].values())=={p.name for p in weights}
    record=json.loads(manifest.read_text()) if recovering else dict(status='planned',step=250,evaluation_tag=evaluation_tag,source_actor=str(actor),
        checkpoint=str(destination),previous_inference_path=str(merged),
        resume_capability='inference_only_no_optimizer',
        reason='Final and evaluated checkpoint coincide; retain only the evaluated BF16 model to protect 80GiB floor.',
        weights={p.name:weight_info(p) for p in weights})
    sources=list(actor.glob('model_world_size_*_rank_*.pt'))+list(actor.glob('optim_world_size_*_rank_*.pt'))
    if not recovering:
        world=int(json.loads((actor/'fsdp_config.json').read_text())['world_size'])
        assert world>0
        assert {p.name for p in actor.glob('model_world_size_*_rank_*.pt')}=={f'model_world_size_{world}_rank_{rank}.pt' for rank in range(world)}
        record['retired_shards']=[dict(path=str(p),bytes=p.stat().st_size) for p in sources]
    assert {p.name:weight_info(p) for p in weights}==record['weights']
    assert {str(p) for p in sources}.issubset({p['path'] for p in record['retired_shards']})
    assert all(p.resolve()==p and not p.is_symlink() for p in sources)
    manifest.write_text(json.dumps(record,indent=2))
    backup=actor/'huggingface-metadata-before-archive'
    if merged.exists():
        assert not backup.exists()
        destination.rename(backup);merged.rename(destination)
    for p in sources:p.unlink()
    (run/'latest_checkpointed_iteration.txt').unlink(missing_ok=True)
    # Hard-link retention aliases would keep retired tensors alive. Remove only
    # archives for this finished, verified run after the authoritative HF archive exists.
    retained=run/'retained_ckpts'
    if retained.exists():
        assert retained.resolve()==retained
        assert all(not p.is_symlink() for p in retained.rglob('*'))
        shutil.rmtree(retained)
    record.update(status='complete',completed_at=time.time(),free_gib=shutil.disk_usage(A).free/GIB)
    manifest.write_text(json.dumps(record,indent=2));journal(event='archived_evaluated_model',**record)

if __name__=='__main__':print(json.dumps(dict(free_gib=reserve(sys.argv[1]))))
