"""Archive the interrupted8-GPU attempt and register a4-GPU-only hardware profile."""
import fcntl,hashlib,json,shutil,time
from run_qwen3_4b import A,W,R,PROJECT,name,write,render

with (W/'suite.lock').open('a') as suite,(A/'frpo-training.lock').open('a') as gpu:
    fcntl.flock(suite,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((W/'state.json').read_text())
    assert state['status']=='prepared_four_gpu_transition' and 'ktg-train' not in state['completed']
    audit=W/'ktg-four-gpu-transition-20261201'
    stopped=json.loads((audit/'stopped.json').read_text());before=json.loads((audit/'state-before.json').read_text())
    assert stopped['checkpoint_step'] is None
    n=name('ktg');run=A/'runs'/n;ckpt=A/'ckpts'/PROJECT/n
    assert not list(ckpt.glob('global_step_*')) and not (ckpt/'latest_checkpointed_iteration.txt').exists()
    target=A/'runs'/(n+'-8gpu-before-switch-20261201')
    assert run.parent==target.parent==A/'runs' and run.resolve()==run and not target.exists()
    assert target.parent.resolve()==target.parent and ckpt.resolve()==ckpt and ckpt.parent==A/'ckpts'/PROJECT
    sha=hashlib.sha256((run/'metrics.jsonl').read_bytes()).hexdigest()
    run.rename(target);ckpt.rename(audit/'old-checkpoint-metadata')
    launcher=W/'scripts/train_qwen3_4b_ktg_4gpu_r1.sh'
    assert not launcher.exists();shutil.copy2(R/'train_qwen3_4b_ktg_4gpu.sh',launcher)
    environment=dict(N_GPUS='4',CUDA_VISIBLE_DEVICES='0,1,2,3',EVAL_DP='4',
        PPO_MAX_TOKEN_LEN_PER_GPU='8192',INFERENCE_MAX_TOKEN_LEN_PER_GPU='8192',
        ROLLOUT_TP='1',ROLLOUT_GPU_MEMORY_UTILIZATION='.50')
    profile=dict(environment=environment,launcher=str(launcher),
        physical_training_gpus=[0,1,2,3],physical_reserved_gpus=[4,5,6,7],
        validation={'status':'pending'},
        unchanged_learning_settings=dict(batch=64,mini_batch=16,rollouts_per_prompt=5,
            learning_rate=1e-6,seed=42,steps=250,prompt_tokens=2048,response_tokens=4096,
            local_kl_coef=.01,ktg_beta=4.5),
        comparison_note='Earlier six methods used8 GPUs. KTG now uses4 and a smaller per-GPU token microbatch cap; global learning settings remain unchanged. Floating-point and sampling order can differ.')
    state.setdefault('method_profiles',{})['ktg']=profile
    restart=dict(method='ktg',from_step=0,discarded_logged_steps=list(range(stopped['last_logged_step']+1)),
        previous_run_directory=str(target),previous_metrics_sha256=sha,prepared_at=time.time(),
        reason='User requested4 GPUs and no complete checkpoint exists.',
        swanlab_experiment_name=n+'-4gpu-restart0-20261201')
    state.setdefault('restarts',[]).append(restart)
    state.setdefault('interrupted_attempts',[]).append(dict(stage='ktg-train',
        seconds=stopped['stopped_at']-before['started_at'],reason=restart['reason'],
        logged_step=stopped['last_logged_step'],all_updates_discarded=True))
    state.update(status='prepared_four_gpu',stage='ktg-four-gpu-prepared',last_checked_step=0,
        stage_pid=None,error=None,updated_at=time.time())
    write(W/'state.json',state);write(audit/'profile.json',profile);write(audit/'restart.json',restart)
    render();print(json.dumps(dict(profile=profile,restart=restart),indent=2))
