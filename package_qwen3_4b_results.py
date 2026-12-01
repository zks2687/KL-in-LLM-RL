"""Create one small, auditable result bundle for transfer over the shared SSH entry."""
import hashlib,json,zipfile,time
from pathlib import Path
from run_qwen3_4b import A,W,PROJECT,METHODS,name

state=json.loads((W/'state.json').read_text());files={}
for filename in ('EXPERIMENT_REPORT.html','experiment_report.json','pass_at_1.csv','pass_at_8.csv',
                 'pass_at_16.csv','REPRODUCE_COMMANDS.sh','profile.json','plan.json',
                 'canonical-swanlab-curves.json','configuration-audit.json','download-state.json',
                 'learning-source-sha256.json','selection-request.json'):
    path=W/filename
    if path.is_file():files[filename]=path.read_bytes()
for filename in ('deployment.json','verification.json'):
    path=W/'runtime-memory-fix-r1'/filename
    if path.is_file():files['runtime-memory-fix/'+filename]=path.read_bytes()
for filename in ('deployment.json','filesystem-validation.json','xfs_checkpoint_policy.py',
                 'test_qwen3_4b_disk_monitor.py','prepare_qwen3_4b_disk_resume.py'):
    path=W/'runtime-disk-fix-r1'/filename
    if path.is_file():files['runtime-disk-fix/'+filename]=path.read_bytes()
for filename in ('deployment.json','configuration-comparison.json'):
    path=W/'runtime-reboot-restart-r1'/filename
    if path.is_file():files['runtime-reboot-restart/'+filename]=path.read_bytes()
path=W/'restart-ktg-after-reboot-20261201/restart.json'
if path.is_file():files['runtime-reboot-restart/restart.json']=path.read_bytes()
for filename in ('profile.json','validation.json','restart.json','deployment.json'):
    path=W/'ktg-four-gpu-transition-20261201'/filename
    if path.is_file():files['ktg-four-gpu/'+filename]=path.read_bytes()
for filename in ('train_qwen3_4b_ktg_4gpu.sh','resume_qwen3_4b_ktg_4gpu.sh'):
    path=Path('/root/KL-in-LLM-RL')/filename
    if path.is_file():files['ktg-four-gpu/'+filename]=path.read_bytes()
for filename in ('summary.json','nested_pass8_pass16.json'):
    files['base/'+filename]=(A/'eval/qwen3-4b-base-eval16-20261127-v1'/filename).read_bytes()
for method in METHODS:
    if method+'-eval' not in state['completed']:continue
    n=name(method);root=A/'ckpts'/PROJECT/n;marker=root/'inference-archive.json'
    if not marker.exists() or json.loads(marker.read_text())['status']!='complete':continue
    for filename in ('summary.json','nested_pass8_pass16.json'):
        files[method+'/'+filename]=(A/'eval'/(n+'-eval16')/filename).read_bytes()
    for filename in ('metrics.jsonl','config.yaml'):
        files[method+'/'+filename]=(A/'runs'/n/filename).read_bytes()
    for filename in ('inference-archive.json','training_stop.json'):
        files[method+'/'+filename]=(root/filename).read_bytes()
manifest=dict(time=time.time(),project=PROJECT,stage=state['stage'],
    files={k:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in files.items()})
temporary=W/'results-bundle.partial.zip';target=W/'Qwen3-4B-experiments-results.zip'
with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for filename,data in files.items():archive.writestr(filename,data)
    archive.writestr('_sync_manifest.json',json.dumps(manifest,indent=2))
temporary.replace(target)
print(json.dumps(dict(bundle=str(target),bytes=target.stat().st_size,files=len(files),
    sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
