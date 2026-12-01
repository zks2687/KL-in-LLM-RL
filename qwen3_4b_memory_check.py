"""Validate maximum packed token batches, as well as longest individual sequences."""
import json
import math
from pathlib import Path

R=Path('/root/KL-in-LLM-RL');A=Path('/root/autodl-tmp/KL-in-LLM-RL')
W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1'

def verify(runner,env_factory,retune):
    from run_qwen3_4b import write,remove_trial
    path=W/'profile.json';profile=json.loads(path.read_text())
    if profile.get('packed_memory_validation',{}).get('status')=='passed':return
    index=profile['selected_trial']['index'];env_config=profile['environment']
    caps=[int(env_config['PPO_MAX_TOKEN_LEN_PER_GPU']),int(env_config.get('INFERENCE_MAX_TOKEN_LEN_PER_GPU',env_config['PPO_MAX_TOKEN_LEN_PER_GPU']))]
    # Full6144 can pack to only12288 under a16384 cap. Three5461-token
    # sequences instead fill16383, exposing a different and larger memory peak.
    responses=sorted({cap//math.ceil(cap/6144)-2048 for cap in caps}-{4096})
    assert all(0<n<=4096 for n in responses)
    records=json.loads((W/'packed-memory-tests.json').read_text()) if (W/'packed-memory-tests.json').exists() else []
    for response in responses:
        old=next((x for x in reversed(records) if x['index']==index and x['response_tokens']==response and x.get('status') in ('passed','failed')),None)
        if old and old['status']=='passed':continue
        if old and old['status']=='failed':raise RuntimeError('Selected profile previously failed packed-memory test')
        base=f'qwen3-4b-calibration-packed-{index}-{response}-20261127-v1';n=base;attempt=1
        while (A/'runs'/n/'console.log').exists():attempt+=1;n=base+f'-r{attempt}'
        yaml=W/'scripts'/f'packed-agent-{response}.yaml'
        yaml.write_text(f'- name: full_context_probe\n  _target_: qwen3_4b_stress_agent.FullContextProbe\n  probe_response_tokens: {response}\n')
        env=env_factory(n,env_config);env.update(TOTAL_TRAINING_STEPS='2',SAVE_FREQ='2',TEST_FREQ='2',
            VAL_MAX_SAMPLES='8',VAL_N='4',VAL_BEFORE_TRAIN='False',PYTHONPATH=str(R/'verl')+':'+str(R))
        label=f'packed-{index}-{response}-r{attempt}'
        record=dict(index=index,response_tokens=response,prompt_tokens=2048,name=n,token_caps=caps)
        try:
            runner.stage(label,['bash',str(W/'scripts/launch_qwen3_4b.sh'),'frpo_local_loss_tolerance',
                'actor_rollout_ref.rollout.agent.default_agent_loop=full_context_probe',
                'actor_rollout_ref.rollout.agent.agent_loop_config_path='+str(yaml)],env,
                dict(name=n,method='frpo_local_loss_tolerance'),interval=1200,timeout=2*3600)
            rows=[json.loads(x) for x in (A/'runs'/n/'metrics.jsonl').read_text().splitlines()]
            assert max(x['step'] for x in rows)==2
            for row in rows:
                if row['step']>0:
                    assert row['data']['response_length/mean']==response
                    assert row['data']['prompt_length/mean']==2048
            record['status']='passed'
        except Exception as err:
            record.update(status='infrastructure_error',error=str(err))
            log=(W/(label+'.log')).read_text(errors='replace')
            oom=any(x in log.lower() for x in ('out of memory','outofmemory','memory profiling','no available memory','kv cache'))
            if oom:record['status']='failed'
            records.append(record);write(W/'packed-memory-tests.json',records)
            if not oom:raise
            remove_trial(n)
            path.rename(W/f'profile-rejected-packed-{index}.json')
            # Cached twenty-step results remain valid; exclude this profile in
            # the final selection and validate the next measured candidate.
            return retune(runner)
        records.append(record);write(W/'packed-memory-tests.json',records);remove_trial(n)
    profile['packed_memory_validation']=dict(status='passed',token_caps=caps,
        prompt_tokens=2048,response_tokens_tested=[4096,*responses],
        evidence='stress-tests.json + packed-memory-tests.json; discarded probe weights, n4 validation and checkpoint save')
    write(path,profile)
