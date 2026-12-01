"""Retain three completed FSDP checkpoints without restarting a live trainer.

Snapshots use hard links on the checkpoint filesystem. Native trainer rotation
may unlink its copies; retained model, optimizer, RNG and dataloader files survive.
The trainer's separate best_actor snapshot is never touched.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

BASE = Path('/root/autodl-tmp/KL-in-LLM-RL/ckpts')
MARKER = '.frpo-retained-checkpoint.json'


def run_path(value, base=BASE):
    path = Path(value).absolute()
    base = base.resolve(strict=True)
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f'Symlinked checkpoint path: {path}')
    if not path.is_relative_to(base) or len(path.relative_to(base).parts) != 2:
        raise ValueError(f'Expected ckpts/project/run: {path}')
    return path


def emit(run, event, **data):
    record = dict(time=time.time(), event=event, **data)
    with (run/'retention.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def remove_owned(path, parent):
    if path.is_symlink() or path.parent != parent or path.resolve().parent != parent.resolve():
        raise ValueError(f'Unsafe removal: {path}')
    if not (path/MARKER).is_file():
        raise ValueError(f'Unowned retained directory: {path}')
    shutil.rmtree(path)


def completed_files(source):
    if source.is_symlink() or not (source/'data.pt').is_file():
        raise ValueError(f'Incomplete checkpoint: {source}')
    actor = source/'actor'
    config = json.loads((actor/'fsdp_config.json').read_text())
    world = int(config['world_size'])
    for kind in ('model', 'optim', 'extra_state'):
        for rank in range(world):
            path = actor/f'{kind}_world_size_{world}_rank_{rank}.pt'
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing/empty checkpoint shard: {path}')
    files = []
    for folder, dirs, names in os.walk(source, followlinks=False):
        for name in dirs + names:
            path = Path(folder)/name
            if path.is_symlink():
                raise ValueError(f'Symlink inside checkpoint: {path}')
        files.extend(Path(folder)/name for name in names)
    return files


def maintain(run, keep=3):
    if keep < 1:
        raise ValueError('keep must be positive')
    tracker = run/'latest_checkpointed_iteration.txt'
    if not tracker.exists():
        return
    try:
        latest = int(tracker.read_text().strip())
    except ValueError:
        return  # Native trainer writes this tiny completion marker non-atomically.
    archive = run/'retained_ckpts'
    if archive.is_symlink():
        raise ValueError(f'Symlinked retention directory: {archive}')
    archive.mkdir(exist_ok=True)
    destination = archive/f'global_step_{latest}'
    if not destination.exists():
        source = run/f'global_step_{latest}'
        files = completed_files(source)
        before = {p: (p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in files}
        temporary = archive/f'.pending_{latest}_{uuid.uuid4().hex}'
        temporary.mkdir()
        (temporary/MARKER).write_text(json.dumps(dict(step=latest, source=str(source))))
        try:
            for path in files:
                target = temporary/path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(path, target)
            if tracker.read_text().strip() != str(latest):
                raise RuntimeError('Checkpoint changed during capture')
            for path, identity in before.items():
                stat = path.stat()
                if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != identity:
                    raise RuntimeError(f'Checkpoint file changed during capture: {path}')
            temporary.rename(destination)
        except BaseException:
            remove_owned(temporary, archive)
            raise
        emit(run, 'retained', step=latest, path=str(destination))
    # Require ownership on every candidate before deleting any of them.
    snapshots = []
    for path in archive.iterdir():
        match = re.fullmatch(r'global_step_(\d+)', path.name)
        if match:
            if path.is_symlink() or not (path/MARKER).is_file():
                raise ValueError(f'Unowned retained checkpoint: {path}')
            snapshots.append((int(match[1]), path))
    for step, path in sorted(snapshots, reverse=True)[keep:]:
        remove_owned(path, archive)
        emit(run, 'pruned_retained', step=step, path=str(path))
    # Native FSDP rotation removes actor/ but leaves data.pt stubs behind.
    # Do not touch the latest step, any newer/in-progress step, or unknown files.
    for path in run.glob('global_step_*'):
        match = re.fullmatch(r'global_step_(\d+)', path.name)
        if not match or int(match[1]) >= latest or path.is_symlink() or not path.is_dir():
            continue
        children = list(path.iterdir())
        if all(p.name == 'data.pt' and p.is_file() and not p.is_symlink() for p in children):
            for child in children:
                child.unlink()
            path.rmdir()
            emit(run, 'pruned_empty_stub', path=str(path))
    state = dict(updated_at=time.time(), keep=keep, latest=latest,
                 retained_steps=sorted(s for s, _ in snapshots)[-keep:],
                 best_actor=str((run/'best_actor').resolve()) if (run/'best_actor').exists() else None)
    temp = run/'retention_status.partial'
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(run/'retention_status.json')


def training_locked(path):
    with Path(path).open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--keep', type=int, default=3)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--training-lock', default=str(BASE.parent/'frpo-training.lock'))
    args = parser.parse_args()
    run = run_path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    if args.start:
        with (run/'retention.log').open('a') as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(run),
                '--watch', '--keep', str(args.keep), '--training-lock', args.training_lock],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        print(f'Retention watcher requested: pid={process.pid}, run={run}')
        return
    with (run/'retention.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Retention watcher already active')
            return
        emit(run, 'started', pid=os.getpid(), keep=args.keep)
        while True:
            try:
                maintain(run, args.keep)
            except (OSError, ValueError, RuntimeError) as error:
                emit(run, 'error', detail=str(error))
                if not args.watch:
                    raise
            if not args.watch or not training_locked(args.training_lock):
                break
            time.sleep(10)
        emit(run, 'stopped')


if __name__ == '__main__':
    main()
