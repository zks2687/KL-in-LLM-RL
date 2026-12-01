"""Bounded disk-pressure cleanup for explicitly registered, finished experiments.

Never deletes model shards, datasets, predictions, logs or the active latest
checkpoint. At low space, retire older committed optimizer shards, keeping models.
Both native and hard-link retention names are unlinked so space is really freed.
"""
import json
import fcntl
import os
from pathlib import Path
import re
import shutil
import time

GIB = 1024**3


class StorageGuard:
    def __init__(self, assets, runs, journal, minimum_gib=80, reserve_gib=30):
        self.assets = Path(assets).resolve(strict=True)
        self.base = (self.assets/'ckpts').resolve(strict=True)
        self.runs = runs
        self.journal = Path(journal)
        self.minimum = minimum_gib*GIB
        self.trigger = (minimum_gib+reserve_gib)*GIB

    def checked_run(self, value):
        run = Path(value).absolute()
        if run.resolve() != run or run.is_symlink() or not run.is_relative_to(self.base):
            raise ValueError(f'Unsafe checkpoint run: {run}')
        if len(run.relative_to(self.base).parts) != 2:
            raise ValueError(f'Expected ckpts/project/run: {run}')
        return run

    def log(self, **record):
        self.journal.parent.mkdir(parents=True,exist_ok=True)
        with self.journal.open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(),**record))+'\n')

    def compact(self, run, include_latest=False, archives_only=False):
        run = self.checked_run(run)
        pointer = run/'latest_checkpointed_iteration.txt'
        if not pointer.is_file():
            return 0
        latest = int(pointer.read_text().strip())
        candidates = []
        for path in run.rglob('optim_world_size_*_rank_*.pt'):
            relative = path.relative_to(run)
            # Accept only known native/retention optimizer shard layouts.
            parts = relative.parts
            if archives_only and parts[0] != 'retained_ckpts':
                continue
            if parts[0] == 'retained_ckpts':
                if archives_only and not (run/parts[0]/parts[1]/'.frpo-retained-checkpoint.json').is_file():
                    continue
                parts = parts[1:]
            if len(parts) != 3 or parts[1] != 'actor':
                continue
            step_match = re.fullmatch(r'global_step_(\d+)',parts[0])
            if not step_match or not re.fullmatch(r'optim_world_size_\d+_rank_\d+\.pt',parts[2]):
                continue
            step = int(step_match[1])
            if step > latest or (step == latest and not include_latest):
                continue
            if path.is_symlink() or path.resolve() != path:
                raise ValueError(f'Unsafe optimizer shard: {path}')
            if not path.is_file():
                continue  # Retention may have just removed an older archive.
            candidates.append((step,path))
        if not candidates:
            return 0
        before = shutil.disk_usage(self.assets).free
        self.log(event='compact_planned',run=str(run),include_latest=include_latest,
                 paths=[str(path) for _,path in candidates],free_bytes_before=before)
        changed_steps = sorted({step for step,_ in candidates})
        metadata = run/'storage_policy.json'
        old = json.loads(metadata.read_text()) if metadata.exists() else {}
        old.update(updated_at=time.time(),
            model_only_steps=sorted(set(old.get('model_only_steps',[])) | set(changed_steps)),
            note='Optimizer retired after training to protect disk capacity; model, RNG and dataloader retained.')
        metadata.write_text(json.dumps(old,indent=2))
        for step,path in candidates:
            path.unlink(missing_ok=True)
            marker = path.parent.parent/'.frpo-retained-checkpoint.json'
            if marker.is_file():
                try:
                    data = json.loads(marker.read_text())
                    data['resume_capability'] = 'model_only_no_optimizer'
                    marker.write_text(json.dumps(data,indent=2))
                except FileNotFoundError:
                    pass  # An obsolete archive was concurrently rotated away.
        if latest in changed_steps:
            # Never leave an auto-resume pointer claiming the optimizer is present.
            pointer.unlink()
            old['latest_model_only_step'] = latest
            metadata.write_text(json.dumps(old,indent=2))
        after = shutil.disk_usage(self.assets).free
        self.log(event='compact_completed',run=str(run),steps=changed_steps,
                 free_bytes_after=after,reclaimed_bytes=max(0,after-before))
        return max(0,after-before)

    def ensure(self, completed_runs, active_run=None, require_reserve=True):
        # The trainer pre-save hook and background watcher share this lock.
        self.journal.parent.mkdir(parents=True,exist_ok=True)
        with self.journal.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return self._ensure(completed_runs,active_run,require_reserve)

    def _ensure(self, completed_runs, active_run=None, require_reserve=True):
        free = shutil.disk_usage(self.assets).free
        if free >= self.trigger:
            return free/GIB
        registered = {str(self.checked_run(run)) for run in self.runs}
        active = str(self.checked_run(active_run)) if active_run else None
        completed = [self.checked_run(run) for run in completed_runs]
        if any(str(run) not in registered for run in completed):
            raise ValueError('Unregistered cleanup target')
        for run in completed:
            if str(run) != active:
                self.compact(run,include_latest=False)
                free = shutil.disk_usage(self.assets).free
                if free >= self.trigger:
                    return free/GIB
        if active:
            # These archives are older than the completion pointer. They are
            # immutable and never the checkpoint being written or resumed.
            self.compact(Path(active),include_latest=False,archives_only=True)
            free = shutil.disk_usage(self.assets).free
            if free >= self.trigger:
                return free/GIB
        # Do not retire the last optimizer or abort a healthy running job merely
        # because a temporary fourth checkpoint is awaiting retention rotation.
        if require_reserve or free < self.minimum:
            for run in completed:
                if str(run) != active:
                    self.compact(run,include_latest=True)
                    free = shutil.disk_usage(self.assets).free
                    if free >= self.trigger:
                        return free/GIB
        free = shutil.disk_usage(self.assets).free
        threshold = self.trigger if require_reserve else self.minimum
        if free < threshold:
            raise RuntimeError(f'Disk reserve insufficient: {free/GIB:.1f} GiB; '
                               f'require {threshold/GIB:.0f} GiB before continuing (80 GiB floor)')
        if free < self.trigger and time.time()-getattr(self,'_last_reserve_note',0) >= 300:
            self.log(event='temporary_reserve_low',free_gib=free/GIB,
                     note='Above hard floor; strict 110 GiB check runs before checkpoint writes')
            self._last_reserve_note = time.time()
        return free/GIB
