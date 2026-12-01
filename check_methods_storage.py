"""Synchronous pre-save disk reservation; called before any checkpoint write."""
import json
from pathlib import Path
import sys
from experiment_storage import StorageGuard

work = Path(sys.argv[1]).resolve(strict=True)
active = Path(sys.argv[2]).absolute()
assets = Path('/root/autodl-tmp/KL-in-LLM-RL')
assert work.is_relative_to(assets/'pipelines')
plan = json.loads((work/'plan.json').read_text())
state = json.loads((work/'state.json').read_text())
old = json.loads((assets/'frpo-optimized-plan-v2.json').read_text())
old_runs = [assets/'ckpts'/old['environment']['PROJECT_NAME']/g['name'] for g in old['groups']]
new_runs = [assets/'ckpts'/plan['project']/g['name'] for g in plan['groups']]
assert active in new_runs
completed = old_runs+[assets/'ckpts'/plan['project']/g['name'] for g in plan['groups']
                      if g['method']+'-train' in state['completed']]
guard = StorageGuard(assets,old_runs+new_runs,work/'storage-cleanup.jsonl')
free = guard.ensure(completed,active,require_reserve=True)
print(json.dumps(dict(checkpoint_write_reserve_ok=True,free_gib=round(free,2))),flush=True)
