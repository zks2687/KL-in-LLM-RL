"""Interrupt only the superseded run, then benchmark matched learning settings."""
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK = ASSETS/'optimization-20261125-v2'
WORK.mkdir(exist_ok=True)

def write(name, data):
    tmp = WORK/(name+'.partial')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(WORK/name)

def safe_stop():
    oldstate = ASSETS/'pipelines/frpo-budget-20261125-v1/state.json'
    for pid, marker in ((80893, 'calibrate_and_run_frpo.py'), (97968, 'frpo_pipeline.py')):
        proc = Path(f'/proc/{pid}/cmdline')
        if proc.exists() and marker in proc.read_bytes().decode().replace('\x00', ' '):
            os.kill(pid, signal.SIGTERM)
    pid = 97969
    proc = Path(f'/proc/{pid}/cmdline')
    if proc.exists() and 'launch_frpo.sh' in proc.read_bytes().decode().replace('\x00', ' '):
        assert os.getpgid(pid) == pid
        os.killpg(pid, signal.SIGTERM)
    state = json.loads(oldstate.read_text())
    state.update(status='superseded_for_throughput_tuning', updated_at=time.time(),
                 note='User requested higher utilization and ~10h plateau-aware experiments. Logs retained; no checkpoint yet.')
    oldstate.write_text(json.dumps(state, indent=2))
    for _ in range(60):
        raw = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True)
        if max(map(int, raw.split())) < 500:
            return
        time.sleep(2)
    raise RuntimeError('Old GPU processes remain; inspect before continuing')

def main():
    write('status.json', dict(stage='stopping_superseded_run', timestamp=time.time()))
    safe_stop()
    report = []
    for tokens in (12288, 16384):
        tag = f'frpo-bench-graphs-nooffload-t{tokens}-20261125-v2'
        env = os.environ.copy()
        env.update(PROFILE='smoke', EXPERIMENT_NAME=tag, REFERENCE_REGULARIZER='original',
                   TRAIN_BATCH_SIZE='64', PPO_MINI_BATCH_SIZE='16', MAX_RESPONSE_LENGTH='4096',
                   PPO_MAX_TOKEN_LEN_PER_GPU=str(tokens), ROLLOUT_TP='1',
                   ROLLOUT_GPU_MEMORY_UTILIZATION='.55', ROLLOUT_MAX_NUM_SEQS='64',
                   ROLLOUT_MAX_NUM_BATCHED_TOKENS='8192', OFFLOAD='False',
                   TOTAL_TRAINING_STEPS='3', SAVE_FREQ='-1', TEST_FREQ='-1', VAL_BEFORE_TRAIN='False',
                   PROJECT_NAME='frpo-throughput-tuning')
        extra = [f'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={tokens}',
                 f'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={tokens}',
                 'actor_rollout_ref.rollout.enforce_eager=False']
        write('status.json', dict(stage='benchmark', experiment=tag, tokens=tokens, timestamp=time.time()))
        samples = []
        stop = threading.Event()
        def sample():
            while not stop.wait(1):
                try:
                    raw = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True)
                    samples.append(max(map(int, raw.split())))
                except Exception:
                    pass
        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()
        with (WORK/(tag+'.log')).open('w') as log:
            result = subprocess.run(['bash', str(ROOT/'launch_frpo.sh'), '--foreground', *extra],
                                    env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        stop.set()
        monitor.join(timeout=3)
        item = dict(experiment=tag, tokens=tokens, returncode=result.returncode,
                    sampled_peak_mib=max(samples, default=0), overrides=extra)
        metrics = ASSETS/'runs'/tag/'metrics.jsonl'
        if result.returncode == 0 and metrics.exists():
            rows = [json.loads(x)['data'] for x in metrics.read_text().splitlines()]
            times = [r['timing_s/step'] for r in rows if 'timing_s/step' in r]
            item['step_seconds'] = times
            item['steady_step_seconds'] = statistics.mean(times[1:])
        report.append(item)
        write('benchmark-report.json', report)
    passed = [x for x in report if x['returncode']==0 and x['sampled_peak_mib'] <= 36864]
    if not passed:
        raise RuntimeError('No candidate passed the runtime/headroom checks')
    winner = min(passed, key=lambda x: x['steady_step_seconds'])
    write('selected-throughput.json', winner)
    write('status.json', dict(stage='benchmark_complete', selected=winner, timestamp=time.time()))

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write('status.json', dict(stage='failed', error=str(error), timestamp=time.time()))
        raise
