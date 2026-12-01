"""Remove three rebuildable 1.7B inference copies; retain evaluated native weights."""
import json
from pathlib import Path
import shutil
import time

A=Path('/root/autodl-tmp/KL-in-LLM-RL').resolve(strict=True)
W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1'
names=['qwen3-1.7b-grpo_kl_loss-s250-seed42-20261125-v1',
       'qwen3-1.7b-frpo_local_loss-s250-seed42-20261126-v1',
       'qwen3-1.7b-frpo_local_loss_tolerance-s250-seed42-20261126-v1']
manifest=W/'legacy-derived-model-cleanup.json'
assert not manifest.exists(),'Cleanup is already journaled'
commands=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:commands.append(p.read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    except OSError:pass
records=[]
for name in names:
    target=A/'merged_models'/name;source=A/'ckpts/frpo-ktg-methods-250'/name/'global_step_250/actor'
    assert target.resolve(strict=True)==target and not target.is_symlink()
    assert source.resolve(strict=True)==source
    assert not any(str(target) in cmd for cmd in commands),'Derived copy is active'
    assert all(not p.is_symlink() for p in target.rglob('*'))
    world=json.loads((source/'fsdp_config.json').read_text())['world_size']
    assert len(list(source.glob('model_world_size_*_rank_*.pt')))==world
    assert (source/'huggingface/config.json').is_file()
    metrics=json.loads((A/'eval'/(name+'-eval16')/'nested_pass8_pass16.json').read_text())
    assert metrics['num_questions']==1546
    records.append(dict(path=str(target),source_checkpoint=str(source),status='planned',
        restore_command=['/root/autodl-tmp/conda/envs/kl-rl/bin/python','-m','verl.model_merger','merge',
                         '--backend','fsdp','--local_dir',str(source),'--target_dir',str(target)]))
report=dict(time=time.time(),reason='Reserve space for seven4B experiments; preserve old evaluated weights and predictions',
            free_before=shutil.disk_usage(A).free,records=records)
manifest.write_text(json.dumps(report,indent=2))
for record in records:
    target=Path(record['path']);assert target.parent==A/'merged_models' and target.resolve()==target
    shutil.rmtree(target);record['status']='removed_rebuildable_copy'
    manifest.write_text(json.dumps(report,indent=2))
report['free_after']=shutil.disk_usage(A).free;manifest.write_text(json.dumps(report,indent=2))
print(json.dumps(dict(removed=len(records),reclaimed_gib=(report['free_after']-report['free_before'])/1024**3,
                     free_gib=report['free_after']/1024**3)))
