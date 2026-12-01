import os,time,json,signal
from pathlib import Path
W=Path('/root/autodl-tmp/KL-in-LLM-RL/pipelines/qwen3-4b-methods-s250-20261127-v1');pid=712021
while True:
 p=W/'calibration.json'
 if p.exists() and any(t['index']==0 for t in json.loads(p.read_text())):
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
  assert b'run_qwen3_4b.py' in cmd
  state=json.loads((W/'state.json').read_text());assert 'calibration-0' in state['completed']
  os.kill(pid,signal.SIGTERM)
  print('Stopped queue at completed trial0; preserved measured results. No active stage.',flush=True)
  break
 time.sleep(1)
