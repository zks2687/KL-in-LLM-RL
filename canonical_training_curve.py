"""Publish audited local metrics as a separate complete SwanLab record."""
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time


def publish(metrics, project, name, manifest, log_dir, metadata, api_key, last_step=250):
    import swanlab
    metrics,manifest=Path(metrics),Path(manifest)
    rows=[json.loads(line) for line in metrics.read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(last_step+1))
    numeric=[v for r in rows for v in r['data'].values() if isinstance(v,(int,float))]
    assert numeric and all(math.isfinite(v) for v in numeric)
    digest=hashlib.sha256(metrics.read_bytes()).hexdigest()
    with manifest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=json.loads(manifest.read_text()) if manifest.exists() else {}
        if previous.get('status')=='complete':
            assert previous['source_sha256']==digest and previous['project']==project
            return previous
        def save(record):
            tmp=manifest.with_suffix('.partial')
            tmp.write_text(json.dumps(record,indent=2,ensure_ascii=False));tmp.replace(manifest)
        swanlab.login(api_key=api_key,save=False)
        kwargs=dict(id=previous['run_id'],resume='allow') if previous.get('run_id') else {}
        run=swanlab.init(project=project,name=name,mode='online',on_online_error='raise',reinit=True,
            log_dir=str(log_dir),tags=['canonical-curve','metrics-import','resumed-training'],
            description='Complete recorded training curve after checkpoint rollback. Discarded updates are excluded; original segment runs are preserved. Metrics import only; no new training.',
            config=dict(**metadata,canonical_metrics_import=True,source_metrics=str(metrics),
                        source_sha256=digest,canonical_steps=[0,last_step]),**kwargs)
        record=dict(status='uploading',project=project,name=name,run_id=run.id,url=str(run.url),
            source_metrics=str(metrics),source_sha256=digest,rows=len(rows),metadata=metadata,updated_at=time.time())
        save(record)
        for row in rows:
            run.log({k:v for k,v in row['data'].items() if isinstance(v,(int,float))},step=row['step'])
        run.finish(async_log_timeout=60)
        assert hashlib.sha256(metrics.read_bytes()).hexdigest()==digest,'Source metrics changed during upload'
        record.update(status='complete',updated_at=time.time());save(record)
        return record
