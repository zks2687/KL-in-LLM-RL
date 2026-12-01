"""Publish the validated125-step rollback + continuation history for1.7B KL-loss."""
import hashlib,json,os
from pathlib import Path
import yaml
from canonical_training_curve import publish

A=Path('/root/autodl-tmp/KL-in-LLM-RL')
W=A/'pipelines/ktg-grpo-s250-20261125-v1'
plan=json.loads((W/'plan.json').read_text());state=json.loads((W/'state.json').read_text())
group=next(g for g in plan['groups'] if g['method']=='grpo_kl_loss')
assert plan['project']=='frpo-ktg-methods-250' and 'grpo_kl_loss-eval' in state['completed']
R=A/'runs'/group['name'];source=R/'metrics.jsonl'
rows=[json.loads(line) for line in source.read_text().splitlines()]
original=R/'recovery-20261126-r2/metrics.jsonl'
initial=[json.loads(line) for line in original.read_text().splitlines()]
assert [r['step'] for r in initial]==list(range(128))
assert rows[:126]==initial[:126], 'Steps0..125 must match the original checkpoint-aligned attempt'
cfg=yaml.safe_load((R/'config.yaml').read_text())
assert cfg['actor_rollout_ref']['model']['path']==plan['model']
metadata=dict(model='Qwen3-1.7B-Base',method='grpo_kl_loss',training_steps=250,
    training_configuration=dict(model_path=plan['model'],data=cfg['data'],actor=cfg['actor_rollout_ref']['actor'],trainer=cfg['trainer']),
    configuration_sha256=hashlib.sha256((R/'config.yaml').read_bytes()).hexdigest(),
    source_segments=dict(original_steps=[0,125],continuation_steps=[126,250],
        discarded_original_steps=[126,127],original_metrics=str(original),
        original_metrics_sha256=hashlib.sha256(original.read_bytes()).hexdigest()),
    recoveries=[r for r in state['recoveries'] if r['method']=='grpo_kl_loss'],
    original_segment_urls=['https://swanlab.cn/@zks2687/frpo-ktg-methods-250/runs/m7goq1mz',
        'https://swanlab.cn/@zks2687/frpo-ktg-methods-250/runs/e3hfttug',
        'https://swanlab.cn/@zks2687/frpo-ktg-methods-250/runs/xm1knmxw'],
    note='Actual training resumed from checkpoint125. vLLM sampling after restart is not bitwise identical. This run imports the canonical recorded history and does not rerun training.')
record=publish(source,plan['project'],group['name']+'-canonical',
    W/'qwen3-1.7b-grpo-kl-loss-canonical.json',W/'canonical-swanlog/grpo_kl_loss',
    metadata,os.environ['SWANLAB_API_KEY'])
print(json.dumps({k:record[k] for k in ['status','project','name','run_id','url','rows','source_sha256']},indent=2))
