"""Verify retained actors, report shape and rebuilding metadata after cleanup."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from checkpoint_selection_policy import ASSETS,WORK,actor_complete

report = json.loads((WORK/'experiment_report.json').read_text())
selection = json.loads((WORK/'checkpoint-selection.json').read_text())
assert len(report['methods']) == len(selection['runs'])+1
text = (WORK/'EXPERIMENT_REPORT.html').read_text()
tables = re.findall(r'<table>.*?</table>',text,re.S)
assert len(tables)==3
for table in tables:
    rows = re.findall(r'<tr>(.*?)</tr>',table,re.S)
    assert len(rows)==len(report['methods'])+1
    assert all(len(re.findall(r'<t[hd]>',row))==7 for row in rows)
fingerprints = set()
for record in report['methods']:
    if record['evaluation']:
        fingerprints.add(record['evaluation']['question_fingerprint'])
        if record['method']!='base':
            assert actor_complete(record['evaluation_checkpoint_dir'])
            assert (Path(record['evaluation_checkpoint_dir'])/'huggingface/config.json').is_file()
        else:
            assert (Path(record['evaluation_checkpoint_dir'])/'config.json').is_file()
        assert record['evaluation']['pass_at_1']==record['evaluation']['mean_at_16']
    for actor in record.get('retained_actor_paths',{}).values():
        assert actor_complete(actor)
assert len(fingerprints)==1
manifest = WORK/'merged-copy-cleanup-20261126.json'
data = json.loads(manifest.read_text())
for entry in data['records']:
    record = next(row for row in report['methods'] if row['name']==Path(entry['path']).name)
    old = entry['source_checkpoint']
    entry.setdefault('source_before_checkpoint_policy',old)
    entry['source_checkpoint'] = record['evaluation_checkpoint_dir']
    index = entry['restore_command'].index('--local_dir')+1
    entry['restore_command'][index] = record['evaluation_checkpoint_dir']
    entry['restore_environment'] = dict(PYTHONPATH='/root/KL-in-LLM-RL/verl',
        HF_HOME='/root/autodl-tmp/huggingface',HF_HUB_CACHE='/root/autodl-tmp/huggingface/hub',
        HF_DATASETS_CACHE='/root/autodl-tmp/huggingface/datasets',
        TRANSFORMERS_CACHE='/root/autodl-tmp/huggingface/transformers',
        DIFFUSERS_CACHE='/root/autodl-tmp/huggingface/diffusers')
manifest.write_text(json.dumps(data,indent=2))
for script in ('launch_methods_250.sh','launch_frpo.sh','eval_frpo_vllm.sh'):
    subprocess.run(['bash','-n',str(Path('/root/KL-in-LLM-RL')/script)],check=True)
subprocess.run(['bash','-n',str(WORK/'REPRODUCE_COMMANDS.sh')],check=True)
summary = dict(time=time.time(),tables=3,methods=len(report['methods']),benchmark_columns=6,
    evaluated_methods=sum(bool(row['evaluation']) for row in report['methods']),
    matched_question_fingerprints=len(fingerprints),free_gib=shutil.disk_usage(ASSETS).free/1024**3,
    retained={row['method']:row['retained_steps'] for row in selection['runs']})
(WORK/'checkpoint-report-audit.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
