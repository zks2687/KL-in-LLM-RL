"""Copy historical FRPO metric curves into the requested comparison project.

No training or checkpoint changes. New runs are explicitly tagged as imports.
Credentials are read by the launcher from the existing private environment file.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import swanlab
import yaml

ASSETS=Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK=ASSETS/'pipelines/frpo-local-s250-20261126-v1'
PROJECT='frpo-ktg-methods-250'


def save(manifest,data):
    temporary=manifest.with_suffix('.partial')
    temporary.write_text(json.dumps(data,indent=2));temporary.replace(manifest)


def main():
    manifest=WORK/'historical-swanlab-import.json'
    state=json.loads(manifest.read_text()) if manifest.exists() else dict(project=PROJECT,runs={})
    assert state['project']==PROJECT
    assert os.environ.get('SWANLAB_API_KEY'),'Private SwanLab credential was not loaded'
    swanlab.login(api_key=os.environ['SWANLAB_API_KEY'],save=False)
    plan=json.loads((ASSETS/'frpo-optimized-plan-v2.json').read_text())
    selection=json.loads((ASSETS/'pipelines/frpo-optimized-20261125-v2/state.json').read_text())['model_selection']
    for group in plan['groups']:
        method='frpo' if group['regularizer']=='original' else 'frpo_tolerance'
        if state['runs'].get(method,{}).get('status')=='complete':continue
        source=ASSETS/'runs'/group['name']/'metrics.jsonl'
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        rows=[json.loads(line) for line in source.read_text().splitlines()]
        config=yaml.safe_load((source.parent/'config.yaml').read_text())
        info=selection[group['regularizer']]
        name=f'qwen3-1.7b-{method}-historical-import-s{info["actual_step"]}-seed42'
        kwargs={}
        prior=state['runs'].get(method,{})
        if prior.get('run_id'):kwargs=dict(id=prior['run_id'],resume='allow')
        run=swanlab.init(project=PROJECT,name=name,mode='online',on_online_error='raise',reinit=True,
            log_dir=str(WORK/'historical-swanlog'/method),tags=['historical-import','not-a-new-training-run'],
            description='Historical metrics copied unchanged for chart comparison; training budgets and selected steps differ.',
            config=dict(historical_import=True,source_experiment=group['name'],source_metrics=str(source),
                source_metrics_sha256=digest,source_project=config['trainer']['project_name'],
                actual_training_steps=info['actual_step'],evaluation_step=info['best_step'],seed=42,
                model=config['actor_rollout_ref']['model']['path'],learning_rate=1e-6,
                batch_size=64,mini_batch_size=16,group_size=5,frpo_eta=100,
                reference_regularizer=group['regularizer'],reference_epsilon=.2),**kwargs)
        assert run.url and str(run.url).startswith('https://swanlab.cn/'), 'Expected an online comparison run'
        state['runs'][method]=dict(status='uploading',run_id=run.id,url=str(run.url),name=name,
            source_metrics=str(source),source_sha256=digest,rows=len(rows),updated_at=time.time())
        save(manifest,state)
        for row in rows:
            values={key:value for key,value in row['data'].items()
                    if isinstance(value,(int,float)) and math.isfinite(value)}
            run.log(values,step=row['step'])
        run.finish(async_log_timeout=60)
        state['runs'][method].update(status='complete',last_step=rows[-1]['step'],updated_at=time.time())
        save(manifest,state)
    print(json.dumps(state,indent=2))


if __name__=='__main__':main()
