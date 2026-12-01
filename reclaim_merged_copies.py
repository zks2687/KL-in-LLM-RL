"""Remove only four evaluated, reproducible HF merged copies; retain source weights."""
import json
from pathlib import Path
import shutil
import time

assets = Path('/root/autodl-tmp/KL-in-LLM-RL').resolve(strict=True)
work = assets/'pipelines/ktg-grpo-s250-20261125-v1'
manifest = work/'merged-copy-cleanup-20261126.json'
assert not manifest.exists(), 'Cleanup already journaled'
old = json.loads((assets/'frpo-optimized-plan-v2.json').read_text())
plan = json.loads((work/'plan.json').read_text())
state = json.loads((work/'state.json').read_text())
targets = []
for group in old['groups']:
    source = assets/'ckpts'/old['environment']['PROJECT_NAME']/group['name']/'best_actor'
    targets.append((group['name'],source))
for group in plan['groups']:
    if group['method'] in ('ktg','grpo_no_kl'):
        assert group['method']+'-eval' in state['completed']
        targets.append((group['name'],assets/'ckpts'/plan['project']/group['name']/'global_step_250/actor'))
commands = []
for proc in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        commands.append(proc.read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    except OSError:
        pass
records = []
for name,source in targets:
    target = assets/'merged_models'/name
    assert target.resolve(strict=True) == target and target.parent == assets/'merged_models'
    assert not any(str(target) in command for command in commands), f'Model still used: {target}'
    source = source.resolve(strict=True)
    assert source.is_relative_to(assets/'ckpts')
    world = json.loads((source/'fsdp_config.json').read_text())['world_size']
    assert len(list(source.glob('model_world_size_*_rank_*.pt'))) == world
    assert (source/'huggingface/config.json').is_file()
    assert (target/'config.json').is_file()
    assert list(target.glob('*.safetensors'))
    for path in target.rglob('*'):
        assert not path.is_symlink(), f'Symlinked merged artifact: {path}'
    records.append(dict(path=str(target),source_checkpoint=str(source),status='planned',
        restore_command=['/root/autodl-tmp/conda/envs/kl-rl/bin/python','-m','verl.model_merger','merge',
                         '--backend','fsdp','--local_dir',str(source),'--target_dir',str(target)]))
report = dict(time=time.time(),reason='Free redundant evaluated merged copies while retaining source checkpoints',
              free_before=shutil.disk_usage(assets).free,records=records)
manifest.write_text(json.dumps(report,indent=2))
for record in records:
    target = Path(record['path'])
    assert target.resolve(strict=True) == target and target.parent == assets/'merged_models'
    shutil.rmtree(target)
    record['status'] = 'removed_rebuildable_copy'
    manifest.write_text(json.dumps(report,indent=2))
report['free_after'] = shutil.disk_usage(assets).free
manifest.write_text(json.dumps(report,indent=2))
print(json.dumps(dict(removed=len(records),free_before_gib=report['free_before']/1024**3,
    free_after_gib=report['free_after']/1024**3,manifest=str(manifest)),indent=2))
