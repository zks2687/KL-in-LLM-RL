"""Evaluate the two selected FRPO models at n=16; preserve the n=8 outputs."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import numpy as np

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK = ASSETS/'pipelines/frpo-pass16-20261125-v1'
EXPECTED = dict(math500=500, aime24=30, aime25=30, amc23=40,
                olympiadbench=674, minerva_math=272)


def atomic_json(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def validated(name):
    folder = ASSETS/'eval'/name
    summary = json.loads((folder/'summary.json').read_text())
    assert summary['n'] == 16 and summary['num_questions'] == 1546
    assert summary['temperature'] == 1 and summary['top_p'] == 1
    assert summary['max_response_length'] == 4096
    rows = {}
    for line in (folder/'results.jsonl').open():
        row = json.loads(line)
        key = (row['dataset'], row['row_index'])
        assert key not in rows
        assert row['num_rollouts'] == len(row['rollouts']) == 16
        assert sum(int(r['correct']) for r in row['rollouts']) == row['correct_count']
        assert row['pass@16'] == (row['correct_count'] > 0)
        rows[key] = row
    assert {d:sum(k[0] == d for k in rows) for d in EXPECTED} == EXPECTED
    assert len(rows) == 1546
    assert sum(r['correct_count'] for r in rows.values()) == summary['total_correct']
    assert abs(sum(r['correct_count'] > 0 for r in rows.values())/1546-summary['pass@16']) < 1e-12
    return summary, rows


def comparison(groups):
    (sa, a), (sb, b) = [validated(g['evaluation_tag']) for g in groups]
    assert a.keys() == b.keys()
    for key in a:
        for field in ('ground_truth', 'formatted_prompt'):
            assert a[key][field] == b[key][field], (key, field)
    rng = np.random.default_rng(42)
    rows = []
    for dataset in EXPECTED:
        keys = sorted(k for k in a if k[0] == dataset)
        av = np.array([a[k]['correct_count'] > 0 for k in keys], dtype=float)
        bv = np.array([b[k]['correct_count'] > 0 for k in keys], dtype=float)
        delta = bv-av
        boot = [delta[rng.integers(0,len(keys),len(keys))].mean() for _ in range(5000)]
        lo, hi = np.quantile(boot, [.025,.975])
        rows.append(dict(dataset=dataset, questions=len(keys), original_pass_at_16=float(av.mean()),
            tolerance_pass_at_16=float(bv.mean()), delta=float(delta.mean()),
            paired_delta_ci95_low=float(lo), paired_delta_ci95_high=float(hi),
            original_mean_accuracy=float(np.mean([a[k]['correct_count']/16 for k in keys])),
            tolerance_mean_accuracy=float(np.mean([b[k]['correct_count']/16 for k in keys]))))
    aggregate = []
    for label, excluded in [('all_six',set()), ('heldout_five',{'math500'})]:
        keys = sorted(k for k in a if k[0] not in excluded)
        av = np.array([a[k]['correct_count'] > 0 for k in keys], dtype=float)
        bv = np.array([b[k]['correct_count'] > 0 for k in keys], dtype=float)
        delta = bv-av
        boot = [delta[rng.integers(0,len(keys),len(keys))].mean() for _ in range(5000)]
        aggregate.append(dict(scope=label, questions=len(keys), original_pass_at_16=float(av.mean()),
            tolerance_pass_at_16=float(bv.mean()), delta=float(delta.mean()),
            paired_delta_ci95=np.quantile(boot,[.025,.975]).tolist()))
    report = dict(n=16, groups=groups, datasets=rows, aggregate=aggregate,
        macro_original_pass_at_16=float(np.mean([r['original_pass_at_16'] for r in rows])),
        macro_tolerance_pass_at_16=float(np.mean([r['tolerance_pass_at_16'] for r in rows])),
        original_summary=sa, tolerance_summary=sb,
        notes=['Fresh 16-sample evaluation on the same two best checkpoints and six datasets; previous n=8 outputs are preserved.',
               'pass@16 is the fraction of questions with at least one correct answer among 16 samples, not mean sample accuracy.',
               'Single training seed; paired question bootstrap is not training-seed uncertainty and is not adjusted for multiple comparisons.',
               'Math500 overlaps checkpoint selection; the other five benchmarks were held out.',
               'A new n=16 sample draw is not a guaranteed superset of the previous n=8 draw.',
               'Estimator difference remains; epsilon=0 control is needed to isolate the tolerance interval.'])
    atomic_json(WORK/'comparison.json', report)
    with (WORK/'comparison.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = WORK/'state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(completed=[])
        if state.get('status') == 'complete':
            return
        def save(**changes):
            state.update(updated_at=time.time(), **changes)
            atomic_json(state_path,state)
        snapshot = WORK/'scripts'
        snapshot.mkdir(exist_ok=True)
        script = snapshot/'eval_frpo_vllm.sh'
        if not script.exists():
            text = (ROOT/'eval_frpo_vllm.sh').read_text()
            text = text.replace('ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
                                'ROOT=/root/KL-in-LLM-RL',1)
            script.write_text(text)
            shutil.copy2(__file__,snapshot/Path(__file__).name)
            shutil.copy2(ROOT/'eval/eval.py',snapshot/'eval.py')
        old_plan = json.loads((ASSETS/'frpo-optimized-plan-v2.json').read_text())
        groups = [dict(g, evaluation_tag=g['name']+'-pass16-20261125-v1') for g in old_plan['groups']]
        atomic_json(WORK/'plan.json', dict(n=16,temperature=1,top_p=1,seed=42,
            max_response_length=4096, max_model_len=6144,dp=8,tp=1,groups=groups,
            eval_script_sha256=hashlib.sha256(script.read_bytes()).hexdigest()))
        try:
            for group in groups:
                stage = group['regularizer']+'-eval'
                if stage in state['completed']:
                    validated(group['evaluation_tag'])
                    continue
                output = ASSETS/'eval'/group['evaluation_tag']
                assert not (output/'results.jsonl').exists(), f'Existing untracked output: {output}'
                env = os.environ.copy()
                env.update(EVAL_N='16',EVAL_DP='8',EVAL_MAX_RESPONSE_LENGTH='4096',EVAL_MAX_MODEL_LEN='6144')
                env.pop('EVAL_SMOKE_FILE',None)
                command = ['bash',str(script),str(ASSETS/'merged_models'/group['name']),group['evaluation_tag']]
                save(status='running',stage=stage,started_at=time.time(),command=command)
                with (WORK/(stage+'.log')).open('a') as log:
                    proc = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    save(stage_pid=proc.pid)
                    try:
                        code = proc.wait(timeout=4*3600)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:
                            proc.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL)
                            proc.wait()
                        raise RuntimeError(f'{stage} exceeded 4 hours')
                assert code == 0, f'{stage} failed with exit code {code}'
                validated(group['evaluation_tag'])
                state['completed'].append(stage)
                state.setdefault('stage_seconds',{})[stage] = time.time()-state['started_at']
                save()
            result = comparison(groups)
            save(status='complete',stage='complete',aggregate=result['aggregate'])
            print(json.dumps(result,indent=2),flush=True)
        except BaseException as error:
            save(status='failed',error=str(error))
            raise


if __name__ == '__main__':
    main()
