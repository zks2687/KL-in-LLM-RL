"""Independent Qwen3-4B suite: base -> measured calibration -> seven train/eval runs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import threading
import time
from frpo_execution import frozen_launcher
from frpo_methods import method_overrides
from methods_experiment_document import nested_metrics
from run_methods_250 import inspect_training, terminate_stage_session, cache_environment
from qwen3_4b_storage import archive

R=Path('/root/KL-in-LLM-RL'); A=Path('/root/autodl-tmp/KL-in-LLM-RL')
W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1'
PY='/root/autodl-tmp/conda/envs/kl-rl/bin/python'
PROJECT='frpo-qwen3-4b-methods-250'
METHODS=('grpo_no_kl','grpo_kl_loss','frpo','frpo_tolerance','frpo_local_loss','frpo_local_loss_tolerance','ktg')
MODEL=A/'models/Qwen3-4B-Base'
FP='b459e1017f04927df6cb2fb4754d657f165f4d352e763a349c396e3a9a87bc6f'
LABELS={'base':'Qwen3-4B-Base','grpo_no_kl':'GRPO 无 KL','grpo_kl_loss':'GRPO KL-loss',
 'frpo':'FRPO 原始','frpo_tolerance':'FRPO 容忍区间 ε=0.2','frpo_local_loss':'FRPO-local-loss',
 'frpo_local_loss_tolerance':'FRPO-local-loss＋容忍区间 ε=0.2','ktg':'KTG'}

def write(path,data):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)

def name(method):return f'qwen3-4b-{method}-s250-seed42-20261127-v1'

def render():
    import csv,html,re
    plan=json.loads((W/'plan.json').read_text()) if (W/'plan.json').exists() else {}
    state=json.loads((W/'state.json').read_text()) if (W/'state.json').exists() else {}
    records=[];commands=['#!/usr/bin/env bash','set -euo pipefail','cd /root/KL-in-LLM-RL',
        'export LOCAL_KL_COEF=.01 KTG_BETA=4.5 REWARD_KL_COEF=.01',
        '# Complete ordered suite (resumes completed stages, never overwrites evaluation):',
        'case "${1:-all}" in',
        '  all) exec bash launch_qwen3_4b.sh all --start ;;',
        '  report) exec bash launch_qwen3_4b.sh report ;;',
        'esac','',
        '# Individual commands below require the selected profile from profile.json.']
    profile=json.loads((W/'profile.json').read_text()) if (W/'profile.json').exists() else None
    if profile:
        commands.extend('export '+k+'='+str(v) for k,v in profile['environment'].items())
    commands.append('case "$1" in')
    for method in ('base',)+METHODS:
        n='qwen3-4b-base' if method=='base' else name(method)
        tag='qwen3-4b-base-eval16-20261127-v1' if method=='base' else n+'-eval16'
        ckpt=MODEL if method=='base' else A/'ckpts'/PROJECT/n/'global_step_250/actor/huggingface'
        rec=dict(method=method,label=LABELS[method],name=n,steps=0 if method=='base' else 250,
            project=None if method=='base' else PROJECT,checkpoint=str(ckpt),evaluation_tag=tag,
            setting=[] if method=='base' else method_overrides(method),status='pending',
            config=str(A/'runs'/n/'config.yaml'),metrics=str(A/'runs'/n/'metrics.jsonl'),
            training_log=str(A/'runs'/n/'console.log'),evaluation_log=str(A/'eval'/tag/'eval.log'))
        hardware=state.get('method_profiles',{}).get(method,{})
        if hardware:rec['hardware_profile_override']=hardware
        summary=A/'eval'/tag/'nested_pass8_pass16.json'
        if summary.exists():rec.update(status='complete',evaluation=json.loads(summary.read_text()))
        elif state.get('stage','').startswith(method+'-'):rec['status']=state.get('status')
        elif method+'-train' in state.get('completed',[]):rec['status']='training complete; evaluation pending'
        console=A/'runs'/n/'console.log'
        if console.exists():
            links=re.findall(r'https://swanlab\.cn/[^\s\x1b]+/runs/[a-z0-9]+',console.read_text(errors='replace'))
            rec['swanlab_urls']=list(dict.fromkeys(links))
        recovery=[x for x in state.get('recoveries',[]) if x['method']==method]
        if recovery:
            rec['training_recoveries']=recovery
            rec['swanlab_experiment_name']=recovery[-1]['swanlab_continuation_name']
        restarts=[x for x in state.get('restarts',[]) if x['method']==method]
        if restarts:
            rec['training_restarts']=restarts
            rec['swanlab_experiment_name']=restarts[-1]['swanlab_experiment_name']
        commands+=['',f'# {LABELS[method]}; checkpoint: {ckpt}']
        if method=='base':cmd=f'bash eval_frpo_vllm.sh {ckpt} {tag}'
        else:
            launcher=hardware.get('launcher','launch_qwen3_4b.sh')
            cmd=f'EXPERIMENT_NAME={n} CKPTS_DIR={A}/ckpts/{PROJECT}/{n} bash {launcher} {method}'
            rec['training_command']=cmd
            commands.append(f'  {method}) exec env EXPERIMENT_NAME={n} CKPTS_DIR={A}/ckpts/{PROJECT}/{n} bash {launcher} {method} ;;')
            cmd=f'bash eval_frpo_vllm.sh {ckpt} {tag}'
        if hardware:
            cmd='env CUDA_VISIBLE_DEVICES='+hardware['environment']['CUDA_VISIBLE_DEVICES']+' EVAL_DP='+hardware['environment']['EVAL_DP']+' '+cmd
        option='base' if method=='base' else 'eval-'+method
        commands.append(f'  {option}) exec {cmd} ;;');rec['evaluation_command']=cmd;records.append(rec)
    write(W/'experiment_report.json',dict(plan=plan,profile=profile,state=state,experiments=records))
    e=lambda x:html.escape(str(x)); tables=[]
    for metric in ('pass_at_1','pass_at_8','pass_at_16'):
        datasets=('math500','aime24','aime25','amc23','olympiadbench','minerva_math')
        with (W/(metric+'.csv')).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['method',*datasets]);rows=[]
            for rec in records:
                values={d['dataset']:d[metric] for d in rec.get('evaluation',{}).get('datasets',[])}
                writer.writerow([rec['method'],*[values.get(d,'') for d in datasets]])
                rows.append('<tr><th>'+e(rec['label'])+'</th>'+''.join('<td>'+('—' if d not in values else f'{100*values[d]:.2f}%')+'</td>' for d in datasets)+'</tr>')
        tables.append('<h2>'+e(metric.replace('pass_at_','pass@'))+'</h2><table><tr><th>方法</th>'+''.join('<th>'+d+'</th>' for d in datasets)+'</tr>'+''.join(rows)+'</table>')
    details=''.join('<details><summary>'+e(rec['label'])+' · '+e(rec['status'])+'</summary><pre>'+e(json.dumps(rec,indent=2,ensure_ascii=False))+'</pre></details>' for rec in records)
    document='<!doctype html><meta charset="utf-8"><title>Qwen3-4B · 250-step experiments</title><style>body{font:16px system-ui;margin:32px;max-width:1350px}table{border-collapse:collapse;width:100%;margin-bottom:30px}td,th{border:1px solid #ccc;padding:9px;text-align:right}th:first-child{text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:18px 0}</style><h1>Qwen3-4B-Base · 250步实验</h1><p>独立模型项目：'+PROJECT+'</p><p>六个评测集共1546题；每题16次采样，temperature=1、top_p=1、seed=42；accuracy/pass@1为全部采样的平均正确率；pass@8为同一批16次中的前8次至少一次正确，pass@16为16次至少一次正确。所有正式训练从同一个Base重新初始化，固定250步，评测最终250步。</p><p>训练中保留最新checkpoint；评测后仅归档实际推理的BF16/HF最终权重，移除重复FSDP和优化器，因此已归档实验不能完整恢复优化器训练。旧1.7B文档独立保留。</p>'+''.join(tables)+'<h2>共同配置与校准</h2><pre>'+e(json.dumps(dict(plan=plan,profile=profile,state=state),indent=2,ensure_ascii=False))+'</pre><h2>逐方法setting、参数、命令、日志与checkpoint</h2>'+details
    (W/'EXPERIMENT_REPORT.html').write_text(document)
    commands+=['  *) echo "Choose all, report, base, METHOD or eval-METHOD" >&2; exit 2 ;;','esac']
    (W/'REPRODUCE_COMMANDS.sh').write_text('\n'.join(commands)+'\n')

class Runner:
    def __init__(self):
        self.state=json.loads((W/'state.json').read_text()) if (W/'state.json').exists() else dict(status='prepared',completed=[])
    def save(self,**kw):
        self.state.update(updated_at=time.time(),**kw);write(W/'state.json',self.state);render()
    def stage(self,label,cmd,env,group=None,interval=3600,timeout=24*3600):
        if label in self.state['completed']:return
        self.save(status='running',stage=label,command=cmd,started_at=time.time(),error=None)
        start=time.time();stop=threading.Event()
        def watch():
            with (W/(label+'-gpu.jsonl')).open('a') as log:
                while not stop.is_set():
                    free=shutil.disk_usage(A).free/1024**3
                    out=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                    log.write(json.dumps(dict(time=time.time(),free_gib=free,disk_below_floor=free<80,gpu=out.stdout.strip()))+'\n');log.flush()
                    stop.wait(15)
        thread=threading.Thread(target=watch,daemon=True)
        with (W/(label+'.log')).open('a') as log:
            proc=subprocess.Popen(cmd,cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.save(stage_pid=proc.pid);thread.start()
            try:
                next_health=0
                while True:
                    # Recheck live disk state every15s. A historical sample must
                    # never trigger a delayed abort after space has recovered.
                    require_disk_floor()
                    if time.time()-start>timeout:raise TimeoutError(label+' timed out')
                    if time.monotonic()>=next_health:
                        step=inspect_training(group['name'],group['method']) if group else 0
                        self.save(last_checked_step=step)
                        poll=interval if step>=20 or not group else min(interval,120)
                        next_health=time.monotonic()+poll
                    try:
                        code=proc.wait(timeout=min(15,max(.1,next_health-time.monotonic())));break
                    except subprocess.TimeoutExpired:pass
                if code:raise RuntimeError(f'{label} exited {code}; see {W/(label+".log")}')
                if group:self.save(last_checked_step=inspect_training(group['name'],group['method']))
            except BaseException:
                terminate_stage_session(proc);raise
            finally:stop.set();thread.join(timeout=20)
        self.state['completed'].append(label)
        prior=sum(x['seconds'] for x in self.state.get('interrupted_attempts',[]) if x['stage']==label)
        self.state.setdefault('seconds',{})[label]=prior+time.time()-start;self.save()

def require_disk_floor():
    free=shutil.disk_usage(A).free/1024**3
    if free<80:raise RuntimeError(f'Disk below80GiB: currently {free:.2f}GiB')
    return free

def env_for(n,profile):
    env=os.environ.copy();env.update(cache_environment());env.update(profile)
    env['INFERENCE_MAX_TOKEN_LEN_PER_GPU']=profile.get('INFERENCE_MAX_TOKEN_LEN_PER_GPU',profile['PPO_MAX_TOKEN_LEN_PER_GPU'])
    env.update(PYTHONPATH=str(R/'verl'),EXPERIMENT_NAME=n,PROJECT_NAME=PROJECT,
        MODEL_PATH=str(MODEL),RUN_DIR=str(A/'runs'/n),CKPTS_DIR=str(A/'ckpts'/PROJECT/n),
        FRPO_LAUNCHER=frozen_launcher())
    return env

def remove_trial(n):
    # Trial checkpoints are never used for formal experiments; logs and config remain.
    run=A/'ckpts'/PROJECT/n
    assert n.startswith('qwen3-4b-calibration-') and run.resolve()==run and run.parent==A/'ckpts'/PROJECT
    # Wait for the retention watcher to release its own run lock.
    for _ in range(30):
        with (run/'retention.lock').open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:time.sleep(1);continue
            for p in run.glob('global_step_*'):
                assert p.resolve()==p and not p.is_symlink();shutil.rmtree(p)
            retained=run/'retained_ckpts'
            if retained.exists():shutil.rmtree(retained)
            (run/'latest_checkpointed_iteration.txt').unlink(missing_ok=True)
            return
    raise RuntimeError('Trial retention watcher did not release lock')

def tune(runner):
    if (W/'profile.json').exists():
        from qwen3_4b_memory_check import verify
        verify(runner,env_for,tune)
        return
    trials=json.loads((W/'calibration.json').read_text()) if (W/'calibration.json').exists() else []
    request=json.loads((W/'selection-request.json').read_text()) if (W/'selection-request.json').exists() else None
    candidates=[dict(PPO_MAX_TOKEN_LEN_PER_GPU='8192',ROLLOUT_GPU_MEMORY_UTILIZATION='.50',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='12288',ROLLOUT_GPU_MEMORY_UTILIZATION='.50',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='12288',ROLLOUT_GPU_MEMORY_UTILIZATION='.55',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='8192',ROLLOUT_GPU_MEMORY_UTILIZATION='.55',ROLLOUT_TP='2'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='16384',ROLLOUT_GPU_MEMORY_UTILIZATION='.55',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='24576',ROLLOUT_GPU_MEMORY_UTILIZATION='.55',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='16384',INFERENCE_MAX_TOKEN_LEN_PER_GPU='32768',ROLLOUT_GPU_MEMORY_UTILIZATION='.55',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='16384',INFERENCE_MAX_TOKEN_LEN_PER_GPU='24576',ROLLOUT_GPU_MEMORY_UTILIZATION='.55',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='16384',ROLLOUT_GPU_MEMORY_UTILIZATION='.45',ROLLOUT_TP='1'),
                dict(PPO_MAX_TOKEN_LEN_PER_GPU='16384',INFERENCE_MAX_TOKEN_LEN_PER_GPU='32768',ROLLOUT_GPU_MEMORY_UTILIZATION='.45',ROLLOUT_TP='1')]
    for i,candidate in enumerate(candidates):
        if request is not None:break # User selected a measured configuration; no further search.
        if any(t['index']==i for t in trials):continue
        if i==7 and any(t['index']==6 and t['status']=='passed' for t in trials):continue
        n=f'qwen3-4b-calibration-{i}-20261127-v1';g=dict(name=n,method='frpo_local_loss_tolerance')
        env=env_for(n,candidate);env.update(TOTAL_TRAINING_STEPS='20',SAVE_FREQ='20',TEST_FREQ='20',VAL_MAX_SAMPLES='32')
        trial=dict(index=i,name=n,environment=candidate,status='running',monitor_interval_seconds=1200)
        try:
            runner.stage('calibration-'+str(i),['bash',str(W/'scripts/launch_qwen3_4b.sh'),g['method']],env,g,interval=1200,timeout=3*3600)
            rows=[json.loads(x) for x in (A/'runs'/n/'metrics.jsonl').read_text().splitlines()]
            assert max(x['step'] for x in rows)==20
            updates=[x['data']['perf/time_per_step'] for x in rows if 3<=x['step']<20]
            trial.update(status='passed',median_step_seconds=statistics.median(updates),
                estimated_250_update_hours=statistics.median(updates)*250/3600,
                median_throughput=statistics.median(x['data']['perf/throughput'] for x in rows if 3<=x['step']<20),
                median_response_length=statistics.median(x['data']['response_length/mean'] for x in rows if 3<=x['step']<20),
                metrics=str(A/'runs'/n/'metrics.jsonl'),configuration=str(A/'runs'/n/'config.yaml'))
            gpu=[json.loads(x) for x in (W/f'calibration-{i}-gpu.jsonl').read_text().splitlines()]
            used=[int(line.split(',')[1]) for row in gpu for line in row['gpu'].splitlines() if line.strip()]
            trial['peak_observed_gpu_mib']=max(used,default=0)
            # Actual allocator reservation may approach device capacity; use OOM-free
            # full-length rollouts, repeated real updates and save completion as primary tests.
        except Exception as error:
            trial.update(status='failed',error=str(error))
            # Never continue over an unexplained learning/backend/data failure.
            log=(W/f'calibration-{i}.log').read_text(errors='replace')
            if not any(x in log.lower() for x in ('out of memory','outofmemory','memory profiling','no available memory','kv cache')):
                trials.append(trial);write(W/'calibration.json',trials);raise
        trials.append(trial);write(W/'calibration.json',trials)
        remove_trial(n)
    packed=json.loads((W/'packed-memory-tests.json').read_text()) if (W/'packed-memory-tests.json').exists() else []
    rejected={x['index'] for x in packed if x.get('status')=='failed'}
    good=[t for t in trials if t['status']=='passed' and t['index'] not in rejected
          and (request is None or t['index']==request['index'])]
    if not good:raise RuntimeError('No safe measured 4B configuration')
    # Early training can contain mostly short answers. Confirm the chosen cap
    # against maximum prompt + response lengths before committing seven long runs.
    stress=json.loads((W/'stress-tests.json').read_text()) if (W/'stress-tests.json').exists() else []
    winner=None
    for candidate in sorted(good,key=lambda t:t['median_step_seconds']):
        previous=next((x for x in reversed(stress) if x['index']==candidate['index'] and x['status'] in ('passed','failed')),None)
        if previous:
            if previous['status']=='passed':winner=candidate;break
            continue
        n=f'qwen3-4b-calibration-stress-{candidate["index"]}-20261127-v1'
        if (A/'runs'/n/'console.log').exists():n+='-r2'
        env=env_for(n,candidate['environment']);env.update(TOTAL_TRAINING_STEPS='2',SAVE_FREQ='2',
            TEST_FREQ='2',VAL_MAX_SAMPLES='8',VAL_N='4',VAL_BEFORE_TRAIN='False',
            PYTHONPATH=str(R/'verl')+':'+str(R))
        entry=dict(index=candidate['index'],name=n,protocol='All320 rollouts:2048 visible prompt tokens+4096 response tokens;2 discarded updates')
        cmd=['bash',str(W/'scripts/launch_qwen3_4b.sh'),'frpo_local_loss_tolerance',
            'actor_rollout_ref.rollout.agent.default_agent_loop=full_context_probe',
            'actor_rollout_ref.rollout.agent.agent_loop_config_path='+str(R/'qwen3_4b_stress_agent.yaml')]
        try:
            runner.stage('stress-'+str(candidate['index']),cmd,env,dict(name=n,method='frpo_local_loss_tolerance'),interval=1200,timeout=2*3600)
            rows=[json.loads(x) for x in (A/'runs'/n/'metrics.jsonl').read_text().splitlines()]
            assert max(x['step'] for x in rows)==2
            for row in rows:
                if row['step']>0:
                    assert row['data']['response_length/mean']==4096
                    assert row['data']['prompt_length/mean']==2048
            entry['status']='passed';winner=candidate
        except Exception as err:
            entry.update(status='failed',error=str(err))
            log=(W/('stress-'+str(candidate['index'])+'.log')).read_text(errors='replace')
            if not any(x in log.lower() for x in ('out of memory','outofmemory','memory profiling','no available memory','kv cache')):
                stress.append(entry);write(W/'stress-tests.json',stress);raise
        stress.append(entry);write(W/'stress-tests.json',stress);remove_trial(n)
        if winner:break
    if winner is None:raise RuntimeError('No measured profile passed full-context stress validation')
    selected_environment=dict(winner['environment'])
    selected_environment.setdefault('INFERENCE_MAX_TOKEN_LEN_PER_GPU',selected_environment['PPO_MAX_TOKEN_LEN_PER_GPU'])
    write(W/'profile.json',dict(environment=selected_environment,selected_trial=winner,
        user_selection=request,
        selection='Fastest median update time among tested OOM-free profiles, followed by full-context2048+4096 training/validation/save stress validation. Not a global optimum.',
        fixed_training=dict(batch=64,mini_batch=16,rollouts_per_prompt=5,learning_rate=1e-6,
            prompt_tokens=2048,response_tokens=4096,steps=250,seed=42,validation_questions=256,
            validation_samples=4,validation_frequency=25,checkpoint_frequency=50)))
    from qwen3_4b_memory_check import verify
    verify(runner,env_for,tune)
    render()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['all','tune','report']);parser.add_argument('--start',action='store_true');args=parser.parse_args()
    W.mkdir(parents=True,exist_ok=True);os.environ.update(cache_environment())
    if args.action=='report':render();return
    if args.start:
        with (W/'supervisor.log').open('a') as f:
            p=subprocess.Popen([PY,'-u',str(Path(__file__).resolve()),args.action],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=R)
        print(json.dumps(dict(pid=p.pid,work=str(W))));return
    def term(*_):raise KeyboardInterrupt('User terminated suite')
    signal.signal(signal.SIGTERM,term);signal.signal(signal.SIGINT,signal.default_int_handler)
    with (W/'suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=dict(model=str(MODEL),project=PROJECT,steps=250,methods=list(METHODS),seed=42,
            benchmark_counts=dict(math500=500,aime24=30,aime25=30,amc23=40,olympiadbench=674,minerva_math=272),
            evaluation=dict(n=16,temperature=1,top_p=1,response_tokens=4096,context_tokens=6144,seed=42),
            calibration_monitor_seconds=1200,stable_training_monitor_seconds=3600,
            local_kl_coef=.01,frpo_eta=100,ktg_future_beta=4.5,tolerance_epsilon=.2,
            retention='Evaluated checkpoint equals final250; archive single evaluated BF16/HF model after each run; no optimizer resume after archive.')
        if not (W/'plan.json').exists():write(W/'plan.json',plan)
        snapshot=W/'scripts';snapshot.mkdir(exist_ok=True)
        for fn in ('launch_qwen3_4b.sh','eval_frpo_vllm.sh','frpo_methods.py','qwen3_4b_storage.py','run_qwen3_4b.py','qwen3_4b_stress_agent.py','qwen3_4b_stress_agent.yaml','qwen3_4b_memory_check.py'):
            if not (snapshot/fn).exists():shutil.copy2(R/fn,snapshot/fn)
        ev=snapshot/'eval_frpo_vllm.sh';ev.write_text(ev.read_text().replace('ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)','ROOT=/root/KL-in-LLM-RL'))
        sources=['verl/verl/trainer/ppo/'+f for f in ('ray_trainer.py','core_algos.py','frpo_local.py','ktg.py')]+['verl/verl/workers/utils/losses.py','verl/verl/workers/config/actor.py','verl/verl/trainer/config/actor/actor.yaml','verl/verl/trainer/config/ppo_trainer.yaml']
        hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in sources}
        manifest=W/'learning-source-sha256.json'
        if manifest.exists():assert hashes==json.loads(manifest.read_text()),'Learning sources changed since suite initialization'
        else:
            write(manifest,hashes)
            for f in sources:
                dest=snapshot/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(R/f,dest)
        runner=Runner()
        try:
            runner.save(status='waiting',stage='base-evaluation',error=None)
            while True:
                bs=W/'base-state.json'
                if bs.exists():
                    base=json.loads(bs.read_text())
                    if base['status']=='complete':break
                    if base['status']=='failed':raise RuntimeError('Base evaluation failed: '+base.get('error',''))
                time.sleep(60)
            render();tune(runner)
            if args.action=='tune':runner.save(status='calibrated',stage='calibration-complete');return
            profile=json.loads((W/'profile.json').read_text())['environment']
            for method in METHODS:
                assert hashes=={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in sources}
                n=name(method);run=A/'ckpts'/PROJECT/n;g=dict(name=n,method=method)
                hardware=runner.state.get('method_profiles',{}).get(method,{})
                effective_profile=dict(profile);effective_profile.update(hardware.get('environment',{}))
                if hardware:assert hardware.get('validation',{}).get('status')=='passed','Hardware profile requires a maximum-context validation'
                env=env_for(n,effective_profile)
                extra=[]
                recovery=next((x for x in reversed(runner.state.get('recoveries',[])) if x['method']==method),None)
                if recovery and method+'-train' not in runner.state['completed']:
                    env.update(FRPO_RESUME='1',VERL_ROLLOUT_MEMORY_TRACE='1')
                    extra=['trainer.resume_mode=auto','trainer.val_before_train=False',
                           'trainer.experiment_name='+recovery['swanlab_continuation_name']]
                elif method+'-train' not in runner.state['completed']:
                    restart=next((x for x in reversed(runner.state.get('restarts',[])) if x['method']==method),None)
                    if restart:
                        assert restart['from_step']==0
                        env['FRPO_RESUME']='0'
                        extra=['trainer.experiment_name='+restart['swanlab_experiment_name']]
                launcher=hardware.get('launcher',str(snapshot/'launch_qwen3_4b.sh'))
                runner.stage(method+'-train',['bash',launcher,method,*extra],env,g,
                    timeout=hardware.get('training_timeout_seconds',24*3600))
                assert inspect_training(n,method)==250
                stopping=json.loads((run/'training_stop.json').read_text());assert stopping['actual_step']==250 and stopping['stop_reason']=='max_steps'
                merged=A/'merged_models'/n
                archived=run/'inference-archive.json'
                if not archived.exists() or json.loads(archived.read_text()).get('status')!='complete':
                    runner.stage(method+'-merge',[PY,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',str(run/'global_step_250/actor'),'--target_dir',str(merged)],env,timeout=1800)
                    env.update(EVAL_N='16',EVAL_DP=effective_profile.get('EVAL_DP','8'),EVAL_MAX_RESPONSE_LENGTH='4096',EVAL_MAX_MODEL_LEN='6144');env.pop('EVAL_SMOKE_FILE',None)
                    runner.stage(method+'-eval',['bash',str(ev),str(merged),n+'-eval16'],env,timeout=6*3600)
                    result=nested_metrics(A/'eval'/(n+'-eval16'));assert result['question_fingerprint']==FP
                    # The watcher terminates within10s after GPU lock release.
                    for _ in range(30):
                        with (run/'retention.lock').open('a') as f:
                            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            except BlockingIOError:time.sleep(1);continue
                            archive(run,merged,n+'-eval16');break
                    else:raise RuntimeError('Checkpoint watcher still owns finished archive')
                runner.save()
            runner.save(status='complete',stage='complete')
        except BaseException as error:runner.save(status='failed',error=str(error));raise

if __name__=='__main__':main()
