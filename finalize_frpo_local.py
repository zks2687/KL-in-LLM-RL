"""Audit the completed pair and compare paired question outcomes, without training."""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import yaml
from checkpoint_selection_policy import ASSETS,WORK as CATALOG,specs,enforce,actor_complete
from methods_experiment_document import nested_metrics,EXPECTED

WORK=ASSETS/'pipelines/frpo-local-s250-20261126-v1'
ROOT=Path('/root/KL-in-LLM-RL')


def outcome_vectors(folder):
    result={}
    with (folder/'results.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            correct=np.asarray([int(r['correct']) for r in row['rollouts']],dtype=np.int64)
            assert correct.shape==(16,)
            key=(row['dataset'],row['row_index'])
            assert key not in result
            result[key]=(int(correct.sum()),int(correct[:8].any()),int(correct.any()))
    return result


def main():
    state=json.loads((WORK/'state.json').read_text());assert state['status']=='complete',state['status']
    plan=json.loads((WORK/'plan.json').read_text())
    groups=plan['groups'];assert len(groups)==2 and len(state['completed'])==6
    audit=[];metrics=[];vectors=[]
    for group in groups:
        run=ASSETS/'runs'/group['name'];config=yaml.safe_load((run/'config.yaml').read_text())
        assert config['trainer']['project_name']=='frpo-ktg-methods-250'
        assert config['trainer']['total_training_steps']==250 and not config['trainer']['early_stopping']['enabled']
        assert config['prm']['eta']==100 and config['prm']['local_placement']=='loss'
        assert not config['prm']['length_normalize'] and config['prm']['kl_estimator']=='reverse_k1'
        assert not config['ktg']['enabled'] and not config['algorithm']['use_kl_in_reward']
        assert not config['actor_rollout_ref']['actor']['use_kl_loss']
        assert config['trainer']['use_legacy_worker_impl']=='disable'
        rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(251))
        assert all(math.isfinite(v) for r in rows for v in r['data'].values() if isinstance(v,(int,float)))
        for row in rows[1:]:
            data=row['data'];assert 'actor/frpo_local_loss' in data
            assert abs(data['actor/kl_coef']-.01)<1e-10
            assert abs(data['actor/frpo_local_loss']-.01*data['actor/frpo_local_is_kl'])<2e-8
        assert (run/'exit_code').read_text().strip()=='0'
        checkpoint=ASSETS/'ckpts'/plan['project']/group['name']/'global_step_250/actor'
        assert actor_complete(checkpoint)
        stop=json.loads((checkpoint.parent.parent/'training_stop.json').read_text())
        assert stop['status']=='complete' and stop['actual_step']==250 and stop['stop_reason']=='max_steps'
        folder=ASSETS/'eval'/group['evaluation_tag'];metric=nested_metrics(folder)
        assert metric['num_questions']==1546 and metric['samples_per_question']==16
        metrics.append(metric);vectors.append(outcome_vectors(folder))
        tail=[r for r in rows if 231<=r['step']<=250]
        keys=('actor/entropy','reward/verifier_accuracy','actor/frpo_local_is_kl','reference/future_cost_mean','actor/grad_norm')
        means={key:sum(r['data'][key] for r in tail)/20 for key in keys}
        validation=[dict(step=r['step'],mean_at_4=r['data']['val-core/math500/acc/mean@4'])
                    for r in rows if 'val-core/math500/acc/mean@4' in r['data']]
        audit.append(dict(method=group['method'],name=group['name'],swanlab_name=config['trainer']['experiment_name'],
            steps=250,unique_steps=True,nonfinite_count=0,checkpoint=str(checkpoint),
            last_20_step_means=means,validation=validation))
    assert metrics[0]['question_fingerprint']==metrics[1]['question_fingerprint']
    base=json.loads((CATALOG/'base-evaluation-state.json').read_text())['metrics']
    assert base['question_fingerprint']==metrics[0]['question_fingerprint']
    source_hashes={}
    for relative in ('verl/verl/trainer/ppo/frpo_local.py','verl/verl/trainer/ppo/ray_trainer.py',
            'verl/verl/workers/utils/losses.py','verl/verl/workers/actor/dp_actor.py',
            'verl/verl/trainer/ppo/core_algos.py','verl/verl/workers/config/actor.py',
            'verl/verl/trainer/config/actor/actor.yaml','verl/verl/trainer/config/ppo_trainer.yaml'):
        digest=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        assert digest==hashlib.sha256((WORK/'scripts-r4'/relative).read_bytes()).hexdigest(),relative
        source_hashes[relative]=digest
    keys=sorted(vectors[0]);assert keys==sorted(vectors[1])
    rng=np.random.default_rng(42);replicates=20000;comparisons=[]
    for column,(metric,denominator) in enumerate((('pass_at_1',16),('pass_at_8',1),('pass_at_16',1))):
        bootstrap=np.zeros(replicates,dtype=np.int64)
        for dataset,count in EXPECTED.items():
            selected=[key for key in keys if key[0]==dataset];assert len(selected)==count
            differences=np.asarray([vectors[1][key][column]-vectors[0][key][column] for key in selected])
            levels,frequencies=np.unique(differences,return_counts=True)
            draws=rng.multinomial(count,frequencies/count,size=replicates)
            bootstrap+=draws@levels
        lower,upper=np.quantile(bootstrap/(1546*denominator),[.025,.975])
        comparisons.append(dict(metric=metric,first=metrics[0][metric],tolerance=metrics[1][metric],
            difference=metrics[1][metric]-metrics[0][metric],ci95=[float(lower),float(upper)]))
    # All jobs are complete: now remove native stubs and hard-link backup aliases.
    retained=[enforce(spec,ASSETS/'ckpts',WORK/'final-checkpoint-cleanup.jsonl') for spec in specs()]
    output=dict(updated_at=time.time(),training_audit=audit,source_sha256=source_hashes,
        comparisons=comparisons,bootstrap=dict(replicates=replicates,seed=42,
            scheme='paired question bootstrap, stratified within each benchmark; fixed trained models',
            caveat='Does not measure variation across training seeds; exploratory intervals, no multiplicity correction.'),
        stage_seconds=state['stage_seconds'],historical_baseline_caveat='Original FRPO used selected step275; this is not an equal-budget local-placement comparison.',
        question_fingerprint=metrics[0]['question_fingerprint'],retained={r['method']:r['retained_steps'] for r in retained})
    (WORK/'final-analysis.json').write_text(json.dumps(output,indent=2))
    from refresh_experiment_catalog import publish
    publish()
    import shutil
    for filename in ('EXPERIMENT_REPORT.html','experiment_report.json','REPRODUCE_COMMANDS.sh',
                     'pass_at_1.csv','pass_at_8.csv','pass_at_16.csv'):
        shutil.copy2(CATALOG/filename,WORK/filename)
    print(json.dumps(dict(comparisons=comparisons,stage_seconds=state['stage_seconds'],retained=output['retained']),indent=2))


if __name__=='__main__':main()
