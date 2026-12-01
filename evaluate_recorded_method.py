"""Merge a retained evaluated checkpoint if needed, then evaluate n=16."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from methods_experiment_document import nested_metrics

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK = ASSETS/'pipelines'/os.environ.get('SUITE_ID','ktg-grpo-s250-20261125-v1')
if len(sys.argv) not in (3,4):
    raise SystemExit('Usage: launch_methods_250.sh eval METHOD UNIQUE_OUTPUT_TAG [EXPERIMENT_NAME]')
method,tag = sys.argv[1:3]
requested_name=sys.argv[3] if len(sys.argv)==4 else None
if not re.fullmatch(r'[A-Za-z0-9_-]+',tag):
    raise ValueError('Output tag must be a plain filename component')
report = json.loads((WORK/'experiment_report.json').read_text())
matches=[row for row in report['methods'] if row['method']==method and
         (requested_name is None or row['name']==requested_name)]
assert len(matches)==1,'Specify EXPERIMENT_NAME when multiple repeats exist'
record=matches[0]
assert record['evaluation_checkpoint_dir'],'This stopped method has no selected evaluation checkpoint'
checkpoint = Path(record['evaluation_checkpoint_dir'])
assert checkpoint.is_dir(),f'Target evaluation checkpoint not yet available: {checkpoint}'
with (ASSETS/'frpo-training.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT/'verl')
    env.update(EVAL_N='16',EVAL_DP='8',EVAL_MAX_RESPONSE_LENGTH='4096',EVAL_MAX_MODEL_LEN='6144',
               FRPO_LOCK_FD=str(lock.fileno()))
    model = checkpoint if method=='base' else ASSETS/'merged_models'/record['name']
    if method!='base' and not (model/'config.json').exists():
        subprocess.run([sys.executable,'-m','verl.model_merger','merge','--backend','fsdp',
            '--local_dir',str(checkpoint),'--target_dir',str(model)],cwd=ROOT,env=env,check=True)
    subprocess.run(['bash',str(ROOT/'eval_frpo_vllm.sh'),str(model),tag],cwd=ROOT,env=env,
                   pass_fds=(lock.fileno(),),check=True)
print(json.dumps(nested_metrics(ASSETS/'eval'/tag),indent=2))
