"""Prune obsolete checkpoint folders only after final250 HF archive is committed."""
import json
from pathlib import Path
import re
import shutil
import time
from run_qwen3_4b import A,W,PROJECT,METHODS,name

state=json.loads((W/'state.json').read_text())
for method in METHODS:
    if method+'-eval' not in state.get('completed',[]):continue
    if state.get('stage') in (method+'-train',method+'-eval',method+'-merge') and state['status']!='complete':continue
    run=A/'ckpts'/PROJECT/name(method)
    assert run.resolve()==run and run.parent==A/'ckpts'/PROJECT
    marker=run/'inference-archive.json'
    if not marker.exists():continue
    archive=json.loads(marker.read_text())
    assert archive['status']=='complete' and archive['step']==250
    hf=run/'global_step_250/actor/huggingface'
    assert str(hf)==archive['checkpoint'] and hf.resolve()==hf
    assert (hf/'config.json').is_file()
    for filename,info in archive['weights'].items():assert (hf/filename).stat().st_size==info['bytes']
    for path in run.glob('global_step_*'):
        match=re.fullmatch(r'global_step_(\d+)',path.name);assert match
        step=int(match[1]);assert step<=250
        if step==250:continue
        assert path.resolve()==path and path.parent==run
        assert all(not p.is_symlink() for p in path.rglob('*'))
        with (W/'obsolete-checkpoint-folders.jsonl').open('a') as log:
            log.write(json.dumps(dict(time=time.time(),path=str(path),retained=str(hf),reason='evaluated and maximum checkpoints both final250'))+'\n')
        shutil.rmtree(path)
    print(method+': only global_step_250 retained')
