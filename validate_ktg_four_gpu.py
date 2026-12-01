"""One discarded full2048+4096 update validates4-GPU memory, synchronization and save."""
import fcntl,json,time
from pathlib import Path
from run_qwen3_4b import A,W,PY,Runner,env_for,write,remove_trial

with (W/'suite.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runner=Runner();profile=runner.state['method_profiles']['ktg']
    assert profile['environment']['CUDA_VISIBLE_DEVICES']=='0,1,2,3' and profile['environment']['N_GPUS']=='4'
    n='qwen3-4b-calibration-4gpu-ktg-20261201'
    env=env_for(n,profile['environment']);env.update(TOTAL_TRAINING_STEPS='1',SAVE_FREQ='1',TEST_FREQ='1',
        VAL_MAX_SAMPLES='8',VAL_N='4',VAL_BEFORE_TRAIN='False',
        PYTHONPATH='/root/KL-in-LLM-RL/verl:/root/KL-in-LLM-RL')
    command=['bash',profile['launcher'],'ktg',
        'actor_rollout_ref.rollout.agent.default_agent_loop=full_context_probe',
        'actor_rollout_ref.rollout.agent.agent_loop_config_path=/root/KL-in-LLM-RL/qwen3_4b_stress_agent.yaml']
    try:
        runner.stage('ktg-4gpu-max-context-check',command,env,dict(name=n,method='ktg'),interval=1200,timeout=3*3600)
        rows=[json.loads(l) for l in (A/'runs'/n/'metrics.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==[1]
        d=rows[-1]['data'];assert d['response_length/mean']==4096 and d['prompt_length/mean']==2048
        root=A/'ckpts/frpo-qwen3-4b-methods-250'/n
        from checkpoint_retention import completed_files
        completed_files(root/'global_step_1')
        world=json.loads((root/'global_step_1/actor/fsdp_config.json').read_text())['world_size'];assert world==4
        profile['validation']=dict(status='passed',time=time.time(),probe_name=n,
            protocol='One full2048+4096 update with KTG, n4 validation, weight wakeup and complete4-rank save; probe weights discarded',
            metrics=str(A/'runs'/n/'metrics.jsonl'),checkpoint_world_size=world,
            step_seconds=d['perf/time_per_step'])
        write(W/'ktg-four-gpu-transition-20261201/validation.json',profile['validation'])
        write(W/'ktg-four-gpu-transition-20261201/profile.json',profile)
        runner.save(status='validated_four_gpu',stage='ktg-four-gpu-ready')
        remove_trial(n)
        print(json.dumps(profile['validation'],indent=2))
    except BaseException as exc:
        profile['validation']=dict(status='failed',time=time.time(),error=str(exc),probe_name=n)
        runner.save(status='failed',error=str(exc));raise
