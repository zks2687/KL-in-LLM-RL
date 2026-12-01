"""Durable, matched n=16 base-model evaluation after the stopped training suite."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from checkpoint_selection_policy import ASSETS,WORK
from methods_experiment_document import nested_metrics

ROOT=Path('/root/KL-in-LLM-RL')


def write(path,data):
    temporary=path.with_suffix('.partial')
    temporary.write_text(json.dumps(data,indent=2))
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',action='store_true')
    args=parser.parse_args()
    cache='/root/autodl-tmp/huggingface'
    env=os.environ.copy()
    env.update(HF_HOME=cache,HF_HUB_CACHE=cache+'/hub',HF_DATASETS_CACHE=cache+'/datasets',
        TRANSFORMERS_CACHE=cache+'/transformers',DIFFUSERS_CACHE=cache+'/diffusers',
        EVAL_N='16',EVAL_DP='8',EVAL_MAX_RESPONSE_LENGTH='4096',EVAL_MAX_MODEL_LEN='6144')
    env.pop('EVAL_SMOKE_FILE',None)
    plan_file=WORK/'base-evaluation-plan.json'
    if plan_file.exists():
        plan=json.loads(plan_file.read_text())
    else:
        snapshot=WORK/'base-eval-scripts'
        snapshot.mkdir(exist_ok=True)
        source=(ROOT/'eval_frpo_vllm.sh').read_text()
        source=source.replace('ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
                              'ROOT=/root/KL-in-LLM-RL',1)
        (snapshot/'eval_frpo_vllm.sh').write_text(source)
        shutil.copy2(ROOT/'eval/eval.py',snapshot/'eval.py')
        plan=dict(model=str(ASSETS/'models/Qwen3-1.7B-Base'),
            evaluation_tag='qwen3-1.7b-base-eval16-20261126-v1',
            command=['bash',str(snapshot/'eval_frpo_vllm.sh'),str(ASSETS/'models/Qwen3-1.7B-Base'),
                     'qwen3-1.7b-base-eval16-20261126-v1'],
            samples=16,temperature=1,top_p=1,seed=42,prompt_length=2048,response_length=4096,
            max_model_len=6144,tp=1,dp=8,gpu_memory_utilization=.70,max_num_seqs=32,
            batch_size=8,enforce_eager=True,accuracy_definition='correct_samples/(16*num_questions)')
        write(plan_file,plan)
    state_file=WORK/'base-evaluation-state.json'
    if args.start:
        if state_file.exists():
            state=json.loads(state_file.read_text())
            if state.get('status')=='complete' or (state.get('status')=='running' and
                    Path(f'/proc/{state["supervisor_pid"]}/cmdline').exists()):
                print(json.dumps(state)); return
        with (WORK/'base-evaluation-supervisor.log').open('a') as log:
            process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(supervisor_pid=process.pid,plan=str(plan_file)))); return
    with (WORK/'base-evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert shutil.disk_usage(ASSETS).free/1024**3>=80
        assert json.loads((WORK/'state.json').read_text())['status']=='stopped_by_user'
        state=dict(status='running',started_at=time.time(),supervisor_pid=os.getpid(),plan=plan)
        write(state_file,state)
        try:
            with (WORK/'base-eval.log').open('a') as log:
                process=subprocess.Popen(plan['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                state['stage_pid']=process.pid;write(state_file,state)
                code=process.wait(timeout=4*3600)
                if code: raise RuntimeError(f'Base evaluation exited {code}')
            metrics=nested_metrics(ASSETS/'eval'/plan['evaluation_tag'])
            expected=json.loads((WORK/'state.json').read_text())['question_fingerprint']
            assert metrics['question_fingerprint']==expected,'Evaluation questions/prompts differ from trained runs'
            state.update(status='complete',completed_at=time.time(),metrics=metrics)
            write(state_file,state)
            from render_experiment_report import render
            render()
        except BaseException as error:
            if 'process' in locals() and process.poll() is None:
                import signal
                os.killpg(process.pid,signal.SIGTERM)
            state.update(status='failed',error=str(error),updated_at=time.time())
            write(state_file,state)
            raise


if __name__=='__main__': main()
