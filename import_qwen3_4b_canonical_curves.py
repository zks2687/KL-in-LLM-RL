"""Publish a clearly labelled complete curve for resumed runs, without training."""
import hashlib,json,math,os,time
import swanlab
from run_qwen3_4b import A,W,PROJECT,name,write

state=json.loads((W/'state.json').read_text())
methods=sorted({x['method'] for x in state.get('recoveries',[]) if x['method']+'-eval' in state['completed']})
manifest=W/'canonical-swanlab-curves.json'
record=json.loads(manifest.read_text()) if manifest.exists() else dict(project=PROJECT,runs={})
assert os.environ.get('SWANLAB_API_KEY'),'Load the existing private credential file first'
if methods:swanlab.login(api_key=os.environ['SWANLAB_API_KEY'],save=False)
for method in methods:
    source=A/'runs'/name(method)/'metrics.jsonl'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    prior=record['runs'].get(method,{})
    if prior.get('status')=='complete':
        assert prior['source_sha256']==digest;continue
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(251))
    recovery=[x for x in state['recoveries'] if x['method']==method]
    kwargs=dict(id=prior['run_id'],resume='allow') if prior.get('run_id') else {}
    run=swanlab.init(project=PROJECT,name=name(method)+'-canonical',mode='online',on_online_error='raise',reinit=True,
        log_dir=str(W/'canonical-swanlog'/method),tags=['canonical-curve','metrics-import','resumed-training'],
        description='Canonical saved metrics after checkpoint rollback: points from discarded updates excluded. This imports recorded metrics and performs no new training.',
        config=dict(method=method,model='Qwen3-4B-Base',training_steps=250,canonical_metrics_import=True,
            source_metrics=str(source),source_sha256=digest,recoveries=recovery,
            selected_profile=json.loads((W/'profile.json').read_text()),
            evaluation_checkpoint=str(A/'ckpts'/PROJECT/name(method)/'global_step_250/actor/huggingface')),**kwargs)
    record['runs'][method]=dict(status='uploading',run_id=run.id,url=str(run.url),name=name(method)+'-canonical',
        source_metrics=str(source),source_sha256=digest,rows=len(rows),updated_at=time.time())
    write(manifest,record)
    for row in rows:
        run.log({k:v for k,v in row['data'].items() if isinstance(v,(int,float)) and math.isfinite(v)},step=row['step'])
    run.finish(async_log_timeout=60)
    record['runs'][method].update(status='complete',updated_at=time.time());write(manifest,record)
print(json.dumps(record,indent=2))
