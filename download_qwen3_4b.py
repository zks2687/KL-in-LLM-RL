import os,json,time,hashlib
from pathlib import Path
A=Path('/root/autodl-tmp/KL-in-LLM-RL'); W=A/'pipelines/qwen3-4b-methods-s250-20261127-v1';W.mkdir(parents=True,exist_ok=True)
base='/root/autodl-tmp/huggingface'
os.environ.update(HF_HOME=base,HF_HUB_CACHE=base+'/hub',HF_DATASETS_CACHE=base+'/datasets',TRANSFORMERS_CACHE=base+'/transformers',DIFFUSERS_CACHE=base+'/diffusers',MODELSCOPE_CACHE=str(A/'cache/modelscope'))
from modelscope import snapshot_download
from modelscope.hub.api import HubApi
info=HubApi().get_model('Qwen/Qwen3-4B-Base')
(W/'modelscope-metadata.json').write_text(json.dumps(info,indent=2,default=str))
print('Verified ModelScope Qwen/Qwen3-4B-Base',flush=True)
model=Path(snapshot_download('Qwen/Qwen3-4B-Base',local_dir=str(A/'models/Qwen3-4B-Base')))
idx=json.loads((model/'model.safetensors.index.json').read_text()); files=sorted(set(idx['weight_map'].values()))
assert all((model/f).stat().st_size>0 for f in files)
manifest={'status':'complete','source':'https://modelscope.cn/models/Qwen/Qwen3-4B-Base','model':str(model),'completed_at':time.time(),'files':{f:{'bytes':(model/f).stat().st_size,'sha256':hashlib.file_digest((model/f).open('rb'),'sha256').hexdigest()} for f in files},'config':json.loads((model/'config.json').read_text())}
(W/'download-state.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
