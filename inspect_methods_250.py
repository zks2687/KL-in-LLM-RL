"""Read-only status; compact output keeps long-run check-ins small."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

assets = Path('/root/autodl-tmp/KL-in-LLM-RL')
work = assets/'pipelines'/os.environ.get('SUITE_ID','ktg-grpo-s250-20261125-v1')
state = json.loads((work/'state.json').read_text())
plan = json.loads((work/'plan.json').read_text())
stage = state.get('stage','prepared')
result = dict(status=state['status'],stage=stage,completed=state['completed'],
    healthy_20_steps=state.get('healthy_20_steps',[]),
    free_gib=round(shutil.disk_usage(assets).free/1024**3,1),error=state.get('error'))
for group in plan['groups']:
    if not stage.startswith(group['method']+'-'):
        continue
    metrics = assets/'runs'/group['name']/'metrics.jsonl'
    if metrics.exists():
        lines = metrics.read_text().splitlines()
        try:
            row = json.loads(lines[-1])
            result['step'] = row['step']
            result['training_metrics'] = {key:value for key,value in row['data'].items()
                if key in ('actor/loss','actor/grad_norm','actor/entropy','actor/kl_loss',
                           'reward/verifier_accuracy','ktg/correction_mean','ktg/old_k3_mean',
                           'actor/frpo_local_loss','actor/frpo_local_is_kl','reference/future_cost_mean')}
            result['metrics_age_minutes'] = round((time.time()-metrics.stat().st_mtime)/60,1)
        except (IndexError,json.JSONDecodeError):
            pass
    if stage.endswith('-eval'):
        log = work/(stage+'.log')
        if log.exists():
            counts = re.findall(r'\[(\d+)/1546\]',log.read_text(errors='replace')[-400000:])
            result['evaluated_questions'] = max(map(int,counts),default=0)
    retention = assets/'ckpts'/plan['project']/group['name']/'retention_status.json'
    if retention.exists():
        result['retained_steps'] = json.loads(retention.read_text()).get('retained_steps',[])
try:
    output = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'],text=True,timeout=10)
    pairs = [[int(x.strip()) for x in line.split(',')] for line in output.splitlines()]
    result['gpu_mib_range'] = [min(x[0] for x in pairs),max(x[0] for x in pairs)]
    result['gpu_util_range'] = [min(x[1] for x in pairs),max(x[1] for x in pairs)]
except (OSError,ValueError,subprocess.SubprocessError):
    result['gpu_query'] = 'unavailable'
print(json.dumps(result))
