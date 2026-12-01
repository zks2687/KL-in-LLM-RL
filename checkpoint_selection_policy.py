"""Keep only evaluated and latest committed checkpoint states for registered runs."""
import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from checkpoint_retention import maintain

ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')
WORK = ASSETS/'pipelines/ktg-grpo-s250-20261125-v1'


def actor_complete(path):
    path = Path(path)
    if not path.is_dir():
        return False
    try:
        world = int(json.loads((path/'fsdp_config.json').read_text())['world_size'])
        return world > 0 and all((path/f'model_world_size_{world}_rank_{rank}.pt').is_file()
                   and (path/f'model_world_size_{world}_rank_{rank}.pt').stat().st_size > 0
                   for rank in range(world))
    except (OSError,ValueError,KeyError):
        return False


def specs(assets=ASSETS,work=WORK):
    old_plan = json.loads((assets/'frpo-optimized-plan-v2.json').read_text())
    old_state = json.loads((assets/'pipelines/frpo-optimized-20261125-v2/state.json').read_text())
    plan = json.loads((work/'plan.json').read_text())
    state = json.loads((work/'state.json').read_text())
    result = []
    for group in old_plan['groups']:
        selection = old_state['model_selection'][group['regularizer']]
        result.append(dict(method='frpo' if group['regularizer']=='original' else 'frpo_tolerance',
            name=group['name'],run=str(assets/'ckpts'/old_plan['environment']['PROJECT_NAME']/group['name']),
            evaluation_step=selection['best_step'],maximum_step=selection['actual_step'],active=False))
    for group in plan['groups']:
        stopped = state.get('stopped_methods',{}).get(group['method'])
        result.append(dict(method=group['method'],name=group['name'],
            run=str(assets/'ckpts'/plan['project']/group['name']),evaluation_step=None if stopped else 250,
            maximum_step=stopped['maximum_checkpoint_step'] if stopped else (250 if group['method']+'-train' in state['completed'] else None),
            stopped=stopped,
            active=state.get('status')=='running' and state.get('stage')==group['method']+'-train'))
    registry=assets/'experiment-suites.json'
    for value in json.loads(registry.read_text()) if registry.exists() else []:
        extra=Path(value).resolve()
        if not extra.is_relative_to(assets/'pipelines') or extra.parent!=assets/'pipelines':
            raise ValueError(f'Invalid registered experiment suite: {extra}')
        if extra==work or not (extra/'plan.json').exists() or not (extra/'state.json').exists():
            continue
        extra_plan=json.loads((extra/'plan.json').read_text())
        extra_state=json.loads((extra/'state.json').read_text())
        for group in extra_plan['groups']:
            stopped=extra_state.get('stopped_methods',{}).get(group['method'])
            result.append(dict(method=group['method'],name=group['name'],source_suite=str(extra),
                run=str(assets/'ckpts'/extra_plan['project']/group['name']),
                evaluation_step=None if stopped else 250,
                maximum_step=stopped['maximum_checkpoint_step'] if stopped else
                    (250 if group['method']+'-train' in extra_state['completed'] else None),
                stopped=stopped,
                active=extra_state.get('status')=='running' and extra_state.get('stage')==group['method']+'-train'))
    return result


def enforce(spec,base,journal):
    base = Path(base).resolve(strict=True)
    run = Path(spec['run']).absolute()
    if run.resolve() != run or not run.is_relative_to(base) or len(run.relative_to(base).parts)!=2:
        raise ValueError(f'Unsafe checkpoint run: {run}')
    if not run.exists():
        return dict(spec,retained_steps=[],retained_actor_paths={})
    def event(kind,**data):
        with Path(journal).open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(),event=kind,run=str(run),**data))+'\n')
    def remove(path):
        if path.is_symlink() or path.resolve() != path or not path.is_relative_to(run):
            raise ValueError(f'Unsafe removal: {path}')
        if path.parent not in (run,run/'retained_ckpts'):
            raise ValueError(f'Unexpected checkpoint layout: {path}')
        event('remove_checkpoint_directory',path=str(path))
        shutil.rmtree(path)
    tracker = run/'latest_checkpointed_iteration.txt'
    latest = spec.get('maximum_step')
    if spec['active']:
        if not tracker.exists():
            return dict(spec,retained_steps=[],retained_actor_paths={})
        try:
            latest = int(tracker.read_text().strip())
        except ValueError:
            return dict(spec,retained_steps=[],retained_actor_paths={})
        # Capture the committed latest checkpoint with hard links before native
        # FSDP rotation can unlink it. The backup consumes no duplicate blocks.
        maintain(run,keep=1)
        metrics = base.parent/'runs'/spec['name']/'metrics.jsonl'
        try:
            logged = json.loads(metrics.read_text().splitlines()[-1])['step']
        except (OSError,IndexError,json.JSONDecodeError):
            logged = -1
        if logged != latest:
            # Validation and best-snapshot publication are still in progress.
            return dict(spec,maximum_step=latest,retained_steps=[latest],
                        retained_actor_paths={str(latest):str(run/f'global_step_{latest}/actor')},
                        deferred_until_step_logged=True)
    if latest is None:
        return dict(spec,retained_steps=[],retained_actor_paths={})
    desired = {int(latest)}
    if spec['evaluation_step'] is not None:
        desired.add(int(spec['evaluation_step']))
    available = {}
    for step in sorted(desired):
        destination = run/f'global_step_{step}'/'actor'
        if not actor_complete(destination):
            candidates = [run/'retained_ckpts'/f'global_step_{step}'/'actor']
            candidates += list(run.glob(f'best_actor_step_{step}'))+list(run.glob(f'best_actor_step_{step}_*'))
            source = next((p for p in candidates if actor_complete(p)),None)
            if source is None:
                if step == latest:
                    raise FileNotFoundError(f'Missing latest committed actor: {destination}')
                continue  # Planned evaluation checkpoint has not been reached yet.
            if spec['active'] and step == latest:
                # Native rotation may just have unlinked this actor. Its hard-link
                # backup is sufficient; never recreate a directory a writer owns.
                available[step] = str(source)
                continue
            destination.parent.mkdir(exist_ok=True)
            shutil.copytree(source,destination,copy_function=os.link,dirs_exist_ok=True)
            (destination.parent/'checkpoint_origin.json').write_text(json.dumps(
                dict(step=step,source=str(source),materialized_as_hardlinks=True),indent=2))
            event('canonical_actor_materialized',step=step,path=str(destination),source=str(source))
        available[step] = str(destination)
    # Only directories with exact owned checkpoint names are candidates.
    for path in list(run.glob('global_step_*')):
        match = re.fullmatch(r'global_step_(\d+)',path.name)
        if not match or not path.is_dir() or int(match[1]) in available:
            continue
        if spec['active'] and int(match[1]) > latest:
            continue  # A new checkpoint may currently be in flight.
        remove(path)
    archive = run/'retained_ckpts'
    if archive.exists():
        for path in list(archive.glob('global_step_*')):
            match = re.fullmatch(r'global_step_(\d+)',path.name)
            if not match:
                continue
            if spec['active'] and int(match[1]) == latest:
                continue  # Hard-link backup protects atomic rotation while training.
            if spec['active'] and int(match[1]) > latest:
                continue
            remove(path)
    pointer = run/'best_actor'
    current_best = pointer.resolve() if pointer.is_symlink() else None
    keep_best_alias = None
    for path in list(run.glob('best_actor_step_*')):
        match = re.fullmatch(r'best_actor_step_(\d+)(?:_[0-9a-f]{8})?',path.name)
        if not match or not (path/'.frpo-owned-snapshot').is_file():
            continue
        step = int(match[1])
        if spec['active'] and step == latest:
            continue  # Same model state; preserve native best-snapshot bookkeeping.
        if current_best == path.resolve() and step in available:
            keep_best_alias = available[step]
        if current_best == path.resolve() and pointer.is_symlink():
            pointer.unlink()
        remove(path)
    if keep_best_alias and not spec['active']:
        temporary = run/'best_actor.policy-pending'
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(Path(keep_best_alias).relative_to(run),target_is_directory=True)
        temporary.replace(pointer)
    result = dict(spec,mode='evaluated_and_latest',maximum_step=latest,
                  retained_steps=sorted(available),
                  retained_actor_paths={str(k):v for k,v in available.items()},updated_at=time.time())
    temp = run/'checkpoint_policy.partial'
    temp.write_text(json.dumps(result,indent=2))
    temp.replace(run/'checkpoint_policy.json')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--start',action='store_true')
    args = parser.parse_args()
    if args.start:
        with (WORK/'checkpoint-policy.log').open('a') as stream:
            process = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--watch'],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True,close_fds=True)
        print(json.dumps(dict(pid=process.pid,log=str(WORK/'checkpoint-policy.log'))))
        return
    with (WORK/'checkpoint-policy.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Replace only this suite's old retention sidecar, never a trainer/worker.
        active_runs = {spec['run'] for spec in specs() if spec['active']}
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                argv = [part.decode() for part in proc.read_bytes().split(b'\0') if part]
                if (len(argv)>2 and Path(argv[1]).name=='checkpoint_retention.py'
                        and '--watch' in argv and any(run in argv for run in active_runs)):
                    import signal
                    os.kill(int(proc.parent.name),signal.SIGTERM)
            except (OSError,UnicodeDecodeError):
                pass
        time.sleep(.5)
        while True:
            try:
                with (WORK/'storage-cleanup.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    rows = [enforce(spec,ASSETS/'ckpts',WORK/'checkpoint-policy-cleanup.jsonl') for spec in specs()]
                summary = WORK/'checkpoint-selection.partial'
                summary.write_text(json.dumps(dict(updated_at=time.time(),runs=rows),indent=2))
                summary.replace(WORK/'checkpoint-selection.json')
                import render_experiment_report
                importlib.reload(render_experiment_report).render()
            except (OSError,ValueError,RuntimeError) as error:
                with (WORK/'checkpoint-policy-errors.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(time=time.time(),error=str(error)))+'\n')
                if not args.watch:
                    raise
            if not args.watch:
                break
            if json.loads((WORK/'state.json').read_text())['status'] in ('complete','stopped_by_user'):
                break
            time.sleep(15)


if __name__=='__main__':
    main()
