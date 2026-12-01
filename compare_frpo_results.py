"""Matched question-level comparison with a paired bootstrap over questions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

plan = json.loads(Path(sys.argv[1]).read_text())
assets = Path('/root/autodl-tmp/KL-in-LLM-RL')
def read(name):
    rows = {}
    with (assets/'eval'/name/'results.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            key = (row['dataset'], row['row_index'])
            assert key not in rows
            rows[key] = row
    return rows
a, b = [read(g['name']) for g in plan['groups']]
assert a.keys() == b.keys(), 'Question sets do not match'
expected_counts = dict(math500=500, aime24=30, aime25=30, amc23=40,
                       olympiadbench=674, minerva_math=272)
assert {name: sum(k[0] == name for k in a) for name in {k[0] for k in a}} == expected_counts
assert all(row['num_rollouts'] == int(plan['evaluation_environment']['EVAL_N']) for row in a.values())
rng = np.random.default_rng(42)
results = []
for dataset in sorted({k[0] for k in a}):
    keys = sorted(k for k in a if k[0] == dataset)
    for k in keys:
        assert a[k]['ground_truth'] == b[k]['ground_truth']
        assert a[k]['num_rollouts'] == b[k]['num_rollouts']
    av = np.array([a[k]['correct_count']/a[k]['num_rollouts'] for k in keys])
    bv = np.array([b[k]['correct_count']/b[k]['num_rollouts'] for k in keys])
    delta = bv-av
    boot = np.array([delta[rng.integers(0, len(keys), len(keys))].mean() for _ in range(2000)])
    low, high = np.quantile(boot, [.025, .975])
    results.append(dict(dataset=dataset, questions=len(keys), original_accuracy=float(av.mean()),
                        tolerance_accuracy=float(bv.mean()), delta=float(delta.mean()),
                        delta_ci95_low=float(low), delta_ci95_high=float(high),
                        original_pass_at_n=float(np.mean([a[k]['correct_count']>0 for k in keys])),
                        tolerance_pass_at_n=float(np.mean([b[k]['correct_count']>0 for k in keys]))))
out = assets/'pipelines'/plan['id']
out.mkdir(parents=True, exist_ok=True)
(out/'comparison.json').write_text(json.dumps({'datasets': results,
    'macro_original_accuracy': float(np.mean([r['original_accuracy'] for r in results])),
    'macro_tolerance_accuracy': float(np.mean([r['tolerance_accuracy'] for r in results])),
    'macro_delta': float(np.mean([r['delta'] for r in results])), 'note':
    'Single training seed; paired bootstrap measures question sampling uncertainty, not training-seed uncertainty. '
    'The two groups differ in estimator as well as tolerance; interval-only causality requires epsilon=0 control.'}, indent=2))
with (out/'comparison.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
for row in results:
    print(row)
