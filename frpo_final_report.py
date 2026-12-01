"""Audit completed runs and export a compact standalone experiment report."""
import html
import json
import math
from pathlib import Path
import numpy as np

ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK = ASSETS/'pipelines/frpo-optimized-20261125-v2'
PLAN = json.loads((WORK/'plan.json').read_text())
STATE = json.loads((WORK/'state.json').read_text())
assert STATE['status'] == 'complete'
COMPARISON = json.loads((WORK/'comparison.json').read_text())


def read(group):
    name = group['name']
    rows = {}
    for line in (ASSETS/'eval'/name/'results.jsonl').open():
        row = json.loads(line)
        key = (row['dataset'], row['row_index'])
        assert key not in rows and row['num_rollouts'] == 8
        assert len(row['scores']) == 8 if 'scores' in row else True
        assert 0 <= row['correct_count'] <= 8
        rows[key] = row
    summary = json.loads((ASSETS/'eval'/name/'summary.json').read_text())
    assert len(rows) == 1546
    assert sum(r['correct_count'] for r in rows.values()) == summary['total_correct']
    metrics = [json.loads(line) for line in (ASSETS/'runs'/name/'metrics.jsonl').open()]
    steps = [r['step'] for r in metrics]
    assert steps == sorted(set(steps))
    for metric in metrics:
        for key in ('actor/loss', 'actor/grad_norm', 'reward/verifier_accuracy'):
            if key in metric['data']:
                assert math.isfinite(metric['data'][key]), (name, metric['step'], key)
    regular = [r['data']['timing_s/step'] for r in metrics
               if r['step'] > 3 and r['step'] % 25 and 'timing_s/step' in r['data']]
    return rows, summary, dict(name=name, regularizer=group['regularizer'],
        completed_step=max(steps), mean_regular_step_seconds=float(np.mean(regular)),
        median_regular_step_seconds=float(np.median(regular)),
        wall_seconds_training_merge_eval=STATE['group_wall_seconds'][group['regularizer']],
        model_selection=STATE['model_selection'][group['regularizer']])


a, sa, ma = read(PLAN['groups'][0])
b, sb, mb = read(PLAN['groups'][1])
assert a.keys() == b.keys()
for key in a:
    assert a[key]['ground_truth'] == b[key]['ground_truth']
rng = np.random.default_rng(20261125)
aggregates = []
for label, excluded in [('all_six', set()), ('heldout_five', {'math500'})]:
    keys = sorted(k for k in a if k[0] not in excluded)
    av = np.array([a[k]['correct_count']/8 for k in keys])
    bv = np.array([b[k]['correct_count']/8 for k in keys])
    datasets = sorted({k[0] for k in keys})
    accuracy_boot, pass_boot, macro_boot = [], [], []
    for _ in range(5000):
        # Stratify by benchmark and preserve the benchmark's original size.
        accuracy_parts, pass_parts, means = [], [], []
        for dataset in datasets:
            idx = np.array([i for i, k in enumerate(keys) if k[0] == dataset])
            sampled = rng.choice(idx, size=len(idx), replace=True)
            difference = bv[sampled]-av[sampled]
            accuracy_parts.extend(difference)
            pass_parts.extend((bv[sampled] > 0).astype(float)-(av[sampled] > 0).astype(float))
            means.append(difference.mean())
        accuracy_boot.append(np.mean(accuracy_parts))
        pass_boot.append(np.mean(pass_parts))
        macro_boot.append(np.mean(means))
    aggregates.append(dict(scope=label, questions=len(keys),
        original_accuracy=float(av.mean()), tolerance_accuracy=float(bv.mean()),
        accuracy_delta=float((bv-av).mean()),
        accuracy_delta_ci95=np.quantile(accuracy_boot, [.025, .975]).tolist(),
        original_pass_at_8=float(np.mean(av > 0)), tolerance_pass_at_8=float(np.mean(bv > 0)),
        pass_delta_ci95=np.quantile(pass_boot, [.025, .975]).tolist(),
        macro_accuracy_delta_ci95=np.quantile(macro_boot, [.025, .975]).tolist()))

notes = [
    'One training seed. Bootstrap intervals describe question uncertainty conditional on these trained models, not training-seed uncertainty; per-dataset intervals are unadjusted for multiple comparisons.',
    'The first 256 Math500 questions were used for checkpoint selection. Full Math500 is not an independent held-out test; the other five benchmarks were not used for selection.',
    'Original uses the repository reverse_k1 boundary; tolerance uses a different nonnegative cost estimator. An epsilon=0 control with the same estimator is required to isolate the tolerance-band effect.',
    'The same adaptive stopping policy selected different steps and compute budgets. This compares practical early-stopped recipes, not equal-step performance.',
    'The empirical plateau rule detected less than one percentage point accumulated improvement over four validation observations. It does not prove global convergence or that every future training step is unhelpful.',
    'This is a budget-limited reproduction on Qwen3-1.7B-Base, not an exact reproduction of every paper setting. No numeric target accuracy was specified, so target attainment and globally optimal hyperparameters cannot be asserted.',
    'Step-0 sampled validation differs (29.30% vs 31.54%) despite the same initial model and nominal seed. Sampling/runtime nondeterminism remains; these are not identical sampled trajectories.',
]
report = dict(status='complete', question_count_per_group=1546, samples_per_question=8,
    methods=[ma, mb], datasets=COMPARISON['datasets'], aggregates=aggregates,
    macro_original_accuracy=COMPARISON['macro_original_accuracy'],
    macro_tolerance_accuracy=COMPARISON['macro_tolerance_accuracy'],
    swanlab={'original':'https://swanlab.cn/@zks2687/frpo-optimized-10h-v2/runs/vmnyylv9',
             'tolerance':'https://swanlab.cn/@zks2687/frpo-optimized-10h-v2/runs/0no9abmi'},
    notes=notes, checkpoint_retention='Latest three full checkpoints per run plus separate best actor; original earlier checkpoints were already deleted before the new retention request.',
    remote_result_root=str(WORK), remote_raw_predictions=str(ASSETS/'eval'),
    remote_training_logs=str(ASSETS/'runs'))
(WORK/'final_report.json').write_text(json.dumps(report, indent=2))


def pct(value):
    return f'{100*value:.2f}'


rows = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in (
    r['dataset'], pct(r['original_accuracy']), pct(r['tolerance_accuracy']),
    f"{100*r['delta']:+.2f}",
    f"[{100*r['delta_ci95_low']:+.2f}, {100*r['delta_ci95_high']:+.2f}]",
    pct(r['original_pass_at_n']), pct(r['tolerance_pass_at_n']))) + '</tr>'
    for r in COMPARISON['datasets'])
polylines = []
for meta, color in [(ma, '#2563eb'), (mb, '#ea580c')]:
    history = meta['model_selection']['history']
    points = ' '.join(f"{55+entry['step']*2:.1f},{240-entry['value']*300:.1f}" for entry in history)
    polylines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
chart = '<svg viewBox="0 0 680 280" role="img" aria-label="Validation accuracy against training step">'
for value in [.3, .4, .5, .6]:
    y = 240-value*300
    chart += f'<path d="M55 {y}H640" stroke="#ddd"/><text x="8" y="{y+5}">{value:.0%}</text>'
for step in [0, 50, 100, 150, 200, 250, 275]:
    chart += f'<text x="{55+step*2}" y="255" text-anchor="middle">{step}</text>'
chart += ''.join(polylines) + '<text x="270" y="277">Training step</text></svg>'
aggregated = ''.join(f'<li>{r["scope"]}: accuracy {pct(r["original_accuracy"])}% → {pct(r["tolerance_accuracy"])}%, '
    f'Δ {100*r["accuracy_delta"]:+.2f} pp (95% CI '
    f'[{100*r["accuracy_delta_ci95"][0]:+.2f}, {100*r["accuracy_delta_ci95"][1]:+.2f}]); '
    f'pass@8 {pct(r["original_pass_at_8"])}% → {pct(r["tolerance_pass_at_8"])}%.</li>' for r in aggregates)
text = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>FRPO experiment results</title>
<style>body{{font:16px/1.55 system-ui;max-width:1080px;margin:35px auto;padding:0 22px;color:#172033}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ddd;padding:9px;text-align:right}}td:first-child,th:first-child{{text-align:left}}svg{{max-width:680px;width:100%}}code{{overflow-wrap:anywhere}}li{{margin:8px 0}}</style>
<h1>FRPO vs tolerance band (ε=0.2)</h1><p>Completed 25 November 2026. Each method: 1546 questions × 8 samples; temperature=1, top_p=1, maximum response=4096 tokens.</p>
<p>The tolerance recipe showed a modest improvement in this run. The result does not isolate the causal effect of the tolerance interval.</p>
<h2>Evaluation (%)</h2><table><tr><th>Dataset</th><th>Original accuracy</th><th>Tolerance accuracy</th><th>Δ pp</th><th>Paired 95% CI (pp)</th><th>Original pass@8</th><th>Tolerance pass@8</th></tr>{rows}</table>
<p>Accuracy = mean correctness across 8 samples per question; pass@8 = fraction with at least one correct sample.</p>
<ul>{aggregated}</ul><p>Unweighted six-dataset average accuracy: {pct(report['macro_original_accuracy'])}% → {pct(report['macro_tolerance_accuracy'])}%.</p>
<h2>Runtime and validation plateau</h2><p>Original: 275 steps, best step 275; train/merge/eval {ma['wall_seconds_training_merge_eval']/3600:.2f} h. Tolerance: 225 steps, best step 200; train/merge/eval {mb['wall_seconds_training_merge_eval']/3600:.2f} h. Both stopped by the predeclared validation plateau policy.</p>
<p>Validation: blue = original; orange = tolerance. Fixed 256 Math500 questions, n=4.</p>{chart}
<p>Non-validation/checkpoint step mean: original {ma['mean_regular_step_seconds']:.1f}s, tolerance {mb['mean_regular_step_seconds']:.1f}s. The 12288-token throughput trial sampled a 31412 MiB peak; this is not a full-run peak measurement.</p>
<h2>Common settings</h2><p>8 × A100 40GB, Qwen3-1.7B-Base, batch 64, mini-batch 16, group size 5, prompt/response limits 2048/4096, lr 1e-6, η=100, seed 42, actor offload disabled, CUDA Graphs enabled, rollout TP=1 and memory utilization=0.55.</p>
<h2>Interpretation limits</h2><ul>{''.join('<li>'+html.escape(note)+'</li>' for note in notes)}</ul>
<h2>Artifacts</h2><p><a href="{report['swanlab']['original']}">Original SwanLab run</a> · <a href="{report['swanlab']['tolerance']}">Tolerance SwanLab run</a></p>
<p>Comparison and audit: <code>{WORK}</code><br>Raw predictions and scores: <code>{ASSETS/'eval'}/&lt;experiment-name&gt;/results.jsonl</code><br>Training logs: <code>{ASSETS/'runs'}/&lt;experiment-name&gt;/metrics.jsonl</code><br>Checkpoints: <code>{ASSETS/'ckpts/frpo-optimized-10h-v2'}</code></p></html>'''
(WORK/'final_report.html').write_text(text)
print(json.dumps(dict(aggregates=aggregates, methods=[{k:v for k,v in m.items() if k!='model_selection'} for m in [ma,mb]]), indent=2))
