"""Read-only compact progress for the pass@16 evaluation pipeline."""
import json
from pathlib import Path
import re
import time

work = Path('/root/autodl-tmp/KL-in-LLM-RL/pipelines/frpo-pass16-20261125-v1')
state = json.loads((work/'state.json').read_text())
path = work/(state['stage']+'.log')
text = path.read_text(errors='replace')[-400000:] if path.exists() else ''
counts = re.findall(r'\[(\d+)/1546\]',text)
print(json.dumps(dict(status=state['status'],stage=state['stage'],
    completed=state['completed'], questions=max(map(int,counts),default=0),
    stage_minutes=round((time.time()-state.get('started_at',time.time()))/60,1),
    error=state.get('error'))))
if state['status'] == 'failed':
    print(text[-2000:])
