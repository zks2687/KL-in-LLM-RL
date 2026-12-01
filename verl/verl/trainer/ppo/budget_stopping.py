"""Opt-in validation plateau tracking and a model-only best-checkpoint snapshot."""
import json
import math
import re
import os
from pathlib import Path
import shutil


class ValidationPlateau:
    def __init__(self, min_steps=100, patience=4, min_delta=.01, min_validations=6):
        self.min_steps = min_steps
        self.patience = patience
        self.min_delta = min_delta
        self.min_validations = min_validations
        self.history = []
        self.best = -math.inf
        self.anchor = -math.inf
        self.bad_count = 0
        self.best_step = 0

    def update(self, step, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('Validation metric is non-finite')
        if self.history and step <= self.history[-1]['step']:
            raise ValueError('Validation steps must strictly increase')
        improved = value > self.best
        if improved:
            self.best, self.best_step = value, step
        if value >= self.anchor + self.min_delta:
            self.anchor, self.bad_count = value, 0
        else:
            self.bad_count += 1
        self.history.append(dict(step=step, value=value))
        stop = (step >= self.min_steps and len(self.history) >= self.min_validations
                and self.bad_count >= self.patience)
        return improved, stop

    def save(self, path, **metadata):
        data = dict(history=self.history, best=self.best, best_step=self.best_step,
                    anchor=self.anchor, bad_count=self.bad_count, **metadata)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.partial')
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(path)

    def restore(self, path, resume_step):
        path = Path(path)
        if path.exists():
            # Reconstruct from observations no later than the restored checkpoint.
            history = json.loads(path.read_text())['history']
            for entry in history:
                if entry['step'] <= resume_step:
                    self.update(entry['step'], entry['value'])


def validate_best_actor_snapshot(checkpoint_root, selected_actor, step):
    """Accept both legacy step names and owned snapshots with unique suffixes."""
    root = Path(checkpoint_root).resolve(strict=True)
    location = Path(selected_actor).resolve(strict=True)
    match = re.fullmatch(r"best_actor_step_(\d+)(?:_[0-9a-f]{8})?", location.name)
    if (location.parent != root or not match or int(match[1]) != int(step)
            or not (location/'.frpo-owned-snapshot').is_file()
            or not list(location.glob('model_world_size_*.pt'))):
        raise RuntimeError('Archived best model and stopping history disagree')
    return str(location)


def restore_best_actor_reference(checkpoint_root, selected_actor, step):
    """Historical best scores can outlive weights under evaluated/latest policy."""
    root = Path(checkpoint_root).resolve(strict=True)
    policy_file = root/'checkpoint_policy.json'
    if policy_file.exists():
        policy = json.loads(policy_file.read_text())
        if policy.get('mode') == 'evaluated_and_latest':
            retained = policy.get('retained_actor_paths',{}).get(str(step))
            if retained is None:
                return None
            target = Path(retained).resolve(strict=True)
            if not target.is_relative_to(root) or not list(target.glob('model_world_size_*_rank_*.pt')):
                raise RuntimeError('Invalid retained best actor reference')
            return str(target)
    validate_best_actor_snapshot(root,selected_actor,step)
    return selected_actor


def snapshot_best_actor(checkpoint_root, step):
    root = Path(checkpoint_root).resolve()
    source = root/f'global_step_{step}'/'actor'
    destination = root/f'best_actor_step_{step}'
    pointer = root/'best_actor'
    previous = pointer.resolve() if pointer.is_symlink() else None
    if pointer.exists() and not pointer.is_symlink():
        raise FileExistsError(f'Refusing to replace existing non-symlink {pointer}')
    destination.mkdir(exist_ok=True)
    (destination/'.frpo-owned-snapshot').touch()
    models = list(source.glob('model_world_size_*.pt'))
    if not models:
        raise FileNotFoundError(f'No actor model shards at {source}')
    for src in models + list(source.glob('*.json')):
        target = destination/src.name
        if not target.exists():
            os.link(src, target)
    shutil.copytree(source/'huggingface', destination/'huggingface', dirs_exist_ok=True)
    temp_pointer = root/'best_actor.pending'
    if temp_pointer.is_symlink():
        temp_pointer.unlink()
    temp_pointer.symlink_to(destination.name, target_is_directory=True)
    os.replace(temp_pointer, pointer)
    # Only remove our previous model-only snapshot after the new pointer is live.
    if previous and previous != destination:
        # Retention can repoint best_actor to a canonical checkpoint. It must
        # survive a later best-model update, as it may be the evaluated model.
        if (previous.parent == root and previous.name.startswith('best_actor_step_')
                and (previous/'.frpo-owned-snapshot').is_file()):
            shutil.rmtree(previous)
    return str(pointer)
