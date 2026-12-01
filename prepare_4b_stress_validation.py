import os,time,json,signal
from pathlib import Path
W=Path('/root/autodl-tmp/KL-in-LLM-RL/pipelines/qwen3-4b-methods-s250-20261127-v1');pid=794414
while True:
 p=W/'calibration.json'
 if p.exists() and any(t['index']==3 for t in json.loads(p.read_text())):
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes();assert b'run_qwen3_4b.py' in cmd
  st=json.loads((W/'state.json').read_text());assert 'calibration-3' in st['completed']
  os.kill(pid,signal.SIGTERM);print('Stopped queue after completed trial3; ready to install full-context stress validation.',flush=True);break
 time.sleep(.2)
