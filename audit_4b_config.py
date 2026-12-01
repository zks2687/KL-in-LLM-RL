import os,subprocess,json
from pathlib import Path
from omegaconf import OmegaConf
R=Path('/root/KL-in-LLM-RL');A=Path('/root/autodl-tmp/KL-in-LLM-RL');W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1'
from frpo_methods import METHODS
out=[]
for m in ['grpo_no_kl','grpo_kl_loss','frpo','frpo_tolerance','frpo_local_loss','frpo_local_loss_tolerance','ktg']:
 e=os.environ.copy();e.update(json.loads((W/'profile.json').read_text())['environment']);e.update(EXPERIMENT_NAME='qwen3-4b-config-check-'+m,CKPTS_DIR=str(A/'ckpts/frpo-qwen3-4b-methods-250'/('qwen3-4b-config-check-'+m)))
 p=subprocess.run(['bash',str(R/'launch_qwen3_4b.sh'),m,'--config'],cwd=R,env=e,text=True,capture_output=True,check=True)
 c=OmegaConf.create(p.stdout);OmegaConf.resolve(c)
 assert c.actor_rollout_ref.model.path==str(A/'models/Qwen3-4B-Base') and c.trainer.total_training_steps==250
 assert c.trainer.project_name=='frpo-qwen3-4b-methods-250'
 assert c.actor_rollout_ref.actor.policy_loss.frpo_local_placement==('loss' if m.startswith('frpo_local_loss') else 'advantage')
 assert c.actor_rollout_ref.actor.use_kl_loss==(m in ('grpo_kl_loss','ktg'))
 assert not c.algorithm.use_kl_in_reward
 assert c.actor_rollout_ref.actor.ppo_max_token_len_per_gpu==12288
 assert c.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu==12288
 assert c.actor_rollout_ref.ref.log_prob_max_token_len_per_gpu==12288
 assert c.actor_rollout_ref.rollout.tensor_model_parallel_size==1
 assert c.actor_rollout_ref.rollout.gpu_memory_utilization==0.50
 out.append(dict(method=m,model=c.actor_rollout_ref.model.path,steps=c.trainer.total_training_steps,adv=c.algorithm.adv_estimator,eta=c.prm.eta,regularizer=c.prm.reference_regularizer,local=c.prm.local_placement,native_kl=c.actor_rollout_ref.actor.use_kl_loss,ktg=c.ktg.enabled))
 (W/('resolved-'+m+'.yaml')).write_text(OmegaConf.to_yaml(c))
(W/'configuration-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
