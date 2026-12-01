"""Compact read-only base evaluation progress."""
import json
from pathlib import Path
import re
import shutil
import time
from checkpoint_selection_policy import ASSETS,WORK

state=json.loads((WORK/'base-evaluation-state.json').read_text())
log=WORK/'base-eval.log'
tail=log.read_text(errors='replace')[-500000:] if log.exists() else ''
counts=re.findall(r'\[(\d+)/1546\]',tail)
result=dict(status=state['status'],evaluated_questions=max(map(int,counts),default=0),
    elapsed_minutes=round((state.get('completed_at',time.time())-state['started_at'])/60,1),
    free_gib=round(shutil.disk_usage(ASSETS).free/1024**3,1),error=state.get('error'))
if state['status']=='complete':
    result['metrics']=[{key:row[key] for key in ('dataset','questions','pass_at_1','pass_at_8','pass_at_16')}
                       for row in state['metrics']['datasets']]
elif state['status']=='failed':
    result['log_tail']=tail[-2500:]
print(json.dumps(result))
