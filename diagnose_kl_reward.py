"""Read-only training diagnosis; numerical health and learning progress are separate."""
import json
import math
from pathlib import Path
import time
import yaml
from checkpoint_selection_policy import ASSETS,WORK


def diagnose():
    plan = json.loads((WORK/'plan.json').read_text())
    methods = {}
    for group in plan['groups']:
        rows = [json.loads(line) for line in (ASSETS/'runs'/group['name']/'metrics.jsonl').read_text().splitlines()]
        last = rows[-1]['step']
        tail = [row for row in rows if max(1,last-19)<=row['step']<=last]
        keys = ['reward/verifier_accuracy','actor/entropy','actor/grad_norm','actor/pg_clipfrac',
                'actor/reward_kl_penalty','actor/reward_kl_penalty_coeff','actor/kl_loss',
                'critic/score/mean','critic/rewards/mean','response_length/mean','response_length/clip_ratio']
        means = {key:sum(row['data'][key] for row in tail if key in row['data'])/
                        sum(key in row['data'] for row in tail)
                 for key in keys if any(key in row['data'] for row in tail)}
        validation = [dict(step=row['step'],mean_at_4=row['data']['val-core/math500/acc/mean@4'])
                      for row in rows if 'val-core/math500/acc/mean@4' in row['data']]
        nonfinite = [dict(step=row['step'],key=key,value=str(value)) for row in rows
                     for key,value in row['data'].items()
                     if isinstance(value,(float,int)) and not math.isfinite(value)]
        methods[group['method']] = dict(last_step=last,validation=validation,
            tail_step_range=[tail[0]['step'],tail[-1]['step']],tail_means=means,
            nonfinite_count=len(nonfinite),nonfinite_examples=nonfinite[:5])
        if group['method']=='grpo_kl_reward':
            config = yaml.safe_load((ASSETS/'runs'/group['name']/'config.yaml').read_text())
            methods[group['method']]['effective_switches'] = dict(
                advantage=config['algorithm']['adv_estimator'],
                normalize_by_group_std=config['algorithm']['norm_adv_by_std_in_grpo'],
                kl_reward=config['algorithm']['use_kl_in_reward'],
                kl_estimator=config['algorithm']['kl_penalty'],
                controller=config['algorithm']['kl_ctrl'],
                kl_loss=config['actor_rollout_ref']['actor']['use_kl_loss'],
                ktg=config['ktg']['enabled'],frpo_eta=config['prm']['eta'])
    result = dict(updated_at=time.time(),methods=methods,
        interpretation='KL-reward learning stagnation; do not equate finite training with successful learning or claim complete collapse from these logs alone.',
        metric_definition='Validation mean@4 on fixed first 256 MATH500 questions, not final pass@8 or pass@16.',
        paper='https://arxiv.org/html/2601.10201#S6',
        mechanism_hypothesis='KL shaping before group normalization changes group reward statistics. For groups with equal verifier reward and nonzero KL variance, normalization can leave an O(1) KL-driven advantage even for a small positive beta. Per-group dominance was not instrumented in this run.')
    temporary=WORK/'kl-reward-diagnostic.partial'
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(WORK/'kl-reward-diagnostic.json')
    print(json.dumps({method:dict(step=row['last_step'],latest_validation=row['validation'][-1],
          nonfinite_count=row['nonfinite_count']) for method,row in methods.items()},indent=2))
    return result


if __name__=='__main__':
    diagnose()
