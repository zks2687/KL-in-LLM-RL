"""Read-only publication of registered experiment status and existing model paths."""
import json
import importlib
import fcntl
from pathlib import Path
import time
from checkpoint_selection_policy import ASSETS,WORK,actor_complete,specs


def register_suite(work):
    work=Path(work).resolve(strict=True)
    if work.parent!=ASSETS/'pipelines':
        raise ValueError('Only explicit pipeline directories may be registered')
    registry=ASSETS/'experiment-suites.json'
    with (ASSETS/'experiment-suites.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        values=json.loads(registry.read_text()) if registry.exists() else []
        if str(work) not in values:
            values.append(str(work));temporary=registry.with_suffix('.partial')
            temporary.write_text(json.dumps(values,indent=2));temporary.replace(registry)


def publish():
    rows=[]
    for spec in specs():
        run=Path(spec['run']);policy_file=run/'checkpoint_policy.json'
        policy=json.loads(policy_file.read_text()) if policy_file.exists() else {}
        row=dict(policy,**spec)
        maximum=spec['maximum_step']
        tracker=run/'latest_checkpointed_iteration.txt'
        if maximum is None and tracker.exists():
            try: maximum=int(tracker.read_text().strip())
            except ValueError: pass
        desired={step for step in (maximum,spec['evaluation_step']) if step is not None}
        available={}
        for step in desired:
            for candidate in (run/f'global_step_{step}/actor',run/f'retained_ckpts/global_step_{step}/actor'):
                if actor_complete(candidate):available[str(step)]=str(candidate);break
        row.update(maximum_step=maximum,retained_steps=sorted(map(int,available)),retained_actor_paths=available)
        rows.append(row)
    temporary=WORK/'checkpoint-selection.partial'
    temporary.write_text(json.dumps(dict(updated_at=time.time(),runs=rows),indent=2))
    temporary.replace(WORK/'checkpoint-selection.json')
    import render_experiment_report
    return importlib.reload(render_experiment_report).render()


if __name__=='__main__':publish()
