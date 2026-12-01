"""Compact read-only status for the 4B suite."""
import json
from pathlib import Path
import shutil
import subprocess
import time
import sys
import re

A=Path('/root/autodl-tmp/KL-in-LLM-RL');W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1'
result=dict(free_gib=round(shutil.disk_usage(A).free/1024**3,1))
for filename in ('base-state.json','state.json','profile.json','calibration.json'):
    path=W/filename
    if not path.exists():continue
    data=json.loads(path.read_text())
    if filename=='base-state.json':
        data={k:v for k,v in data.items() if k in ('status','error','started_at','completed_at','tag')}
        data['elapsed_minutes']=round((data.get('completed_at',time.time())-data.get('started_at',time.time()))/60,1)
    if filename=='calibration.json':
        data=[{k:v for k,v in t.items() if k in ('index','environment','status','median_step_seconds','median_throughput','peak_observed_gpu_mib','error')} for t in data]
    if filename=='state.json':data={k:v for k,v in data.items() if k not in ('command',)}
    result[filename]=data
stage=result.get('state.json',{}).get('stage','')
if stage.endswith('-eval'):
    method=stage[:-5]
    log=A/'eval'/f'qwen3-4b-{method}-s250-seed42-20261127-v1-eval16'/'eval.log'
    if log.exists():
        matches=re.findall(r'\[(\d+)/1546\]',log.read_text(errors='replace'))
        done=max(map(int,matches),default=0)
        result['evaluation_progress']=dict(questions_verified=done,total=1546,percent=round(100*done/1546,1))
if stage.startswith('calibration-') and stage[len('calibration-'):].isdigit():
    name='qwen3-4b-'+stage+'-20261127-v1'
elif stage.endswith('-train'):name='qwen3-4b-'+stage[:-6]+'-s250-seed42-20261127-v1'
else:name=None
if name:
    path=A/'runs'/name/'metrics.jsonl'
    if path.exists():
        rows=[]
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass
        if rows:
            row=rows[-1];result['latest_metrics']=dict(step=row['step'],data={k:v for k,v in row['data'].items() if k in ('actor/loss','actor/grad_norm','actor/kl_loss','actor/frpo_local_loss','reward/verifier_accuracy','perf/time_per_step','perf/throughput','response_length/mean','response_length/clip_ratio')})
result['gpu']=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True,capture_output=True).stdout.strip()
if '--full' not in sys.argv:
    if 'profile.json' in result:result['profile.json']=result['profile.json']['environment']
    if 'calibration.json' in result:
        del result['calibration.json']
    if 'state.json' in result:
        s=result['state.json']
        result['state.json']={k:v for k,v in s.items() if k in ('status','stage','last_checked_step','error','stage_pid','started_at')}
        result['completed_formal_evaluations']=[x for x in s.get('completed',[]) if x.endswith('-eval')]
    values=[line.split(',') for line in result['gpu'].splitlines() if line.strip()]
    if values:
        memory=[int(v[1].strip().split()[0]) for v in values];util=[int(v[2].strip().split()[0]) for v in values]
        result['gpu']=dict(count=len(values),memory_mib_range=[min(memory),max(memory)],utilization_range=[min(util),max(util)])
print(json.dumps(result,indent=2,ensure_ascii=False))
