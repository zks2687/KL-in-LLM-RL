import os,time,json,signal
from pathlib import Path
W=Path('/root/autodl-tmp/KL-in-LLM-RL/pipelines/qwen3-4b-methods-s250-20261127-v1');pid=967338
while True:
 if (W/'profile.json').exists():
  assert b'run_qwen3_4b.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
  os.kill(pid,signal.SIGTERM)
  print('Stopped at selected-profile boundary for final reduced-rollout-memory comparisons; no formal update expected.',flush=True)
  break
 if not Path(f'/proc/{pid}').exists():
  print('Queue exited before profile selection; inspect failure.',flush=True);break
 time.sleep(.1)
