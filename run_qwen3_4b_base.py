import json,os,subprocess,time
from pathlib import Path
A=Path('/root/autodl-tmp/KL-in-LLM-RL');W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1';R=Path('/root/KL-in-LLM-RL')
assert (W/'download-state.json').is_file()
e=os.environ.copy();b='/root/autodl-tmp/huggingface';e.update(HF_HOME=b,HF_HUB_CACHE=b+'/hub',HF_DATASETS_CACHE=b+'/datasets',TRANSFORMERS_CACHE=b+'/transformers',DIFFUSERS_CACHE=b+'/diffusers',EVAL_N='16',EVAL_DP='8',EVAL_MAX_RESPONSE_LENGTH='4096',EVAL_MAX_MODEL_LEN='6144')
tag='qwen3-4b-base-eval16-20261127-v1';cmd=['bash',str(R/'eval_frpo_vllm.sh'),str(A/'models/Qwen3-4B-Base'),tag]
s={'status':'running','tag':tag,'command':cmd,'started_at':time.time()};p=W/'base-state.json';p.write_text(json.dumps(s,indent=2))
try:
 subprocess.run(cmd,env=e,cwd=R,check=True)
 from methods_experiment_document import nested_metrics
 result=nested_metrics(A/'eval'/tag);assert result['question_fingerprint']=='b459e1017f04927df6cb2fb4754d657f165f4d352e763a349c396e3a9a87bc6f'
 s.update(status='complete',completed_at=time.time(),evaluation=result)
except BaseException as err:
 s.update(status='failed',error=str(err));raise
finally:p.write_text(json.dumps(s,indent=2))
