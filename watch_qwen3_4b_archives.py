"""Retire obsolete completed checkpoint folders after each final-model archive."""
import fcntl,json,subprocess,time
from pathlib import Path
W=Path('/root/autodl-tmp/KL-in-LLM-RL/pipelines/qwen3-4b-methods-s250-20261127-v1')
PY='/root/autodl-tmp/conda/envs/kl-rl/bin/python'
with (W/'archive-cleanup-supervisor.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        subprocess.run([PY,'/root/KL-in-LLM-RL/prune_qwen3_4b_completed.py'],check=True)
        state=json.loads((W/'state.json').read_text())
        if state['status'] in ('complete','stopped_by_user'):break
        time.sleep(120)
