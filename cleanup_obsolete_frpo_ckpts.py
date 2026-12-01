"""One-time, explicit cleanup of the three superseded trial checkpoints."""
import json
import os
from pathlib import Path
import shutil
import time

BASE = Path('/root/autodl-tmp/KL-in-LLM-RL/ckpts').resolve(strict=True)
RELATIVE = (
    'frpo-reproduction/frpo-debug-original-20261124-01/global_step_2',
    'frpo-reproduction/frpo-calibrate-tolerance-b64-l4096-tp1-20261125-01/global_step_3',
    'frpo-throughput-tuning/frpo-plateau-integration-smoke-v2/global_step_1',
)
JOURNAL = BASE.parent/'checkpoint-cleanup-20261125.json'


def main():
    if JOURNAL.exists():
        raise FileExistsError(f'Cleanup already journaled: {JOURNAL}')
    processes = []
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            processes.append(proc.read_bytes().replace(b'\0', b' ').decode(errors='replace'))
        except OSError:
            pass
    records = []
    for relative in RELATIVE:
        target = BASE/relative
        assert target.resolve(strict=True) == target and target.is_relative_to(BASE)
        assert len(target.relative_to(BASE).parts) == 3
        assert not any(target.parent.name in command for command in processes), target
        # This allowlist contains only retired trials, never either formal run.
        assert not (target.parent/'best_actor').exists(), target
        size = 0
        for folder, dirs, names in os.walk(target, followlinks=False):
            for name in dirs + names:
                assert not (Path(folder)/name).is_symlink()
            size += sum((Path(folder)/name).stat().st_blocks*512 for name in names)
        records.append(dict(path=str(target), allocated_bytes=size, status='planned'))
    report = dict(time=time.time(), reason='User requested removal of unused trial checkpoints', records=records)
    JOURNAL.write_text(json.dumps(report, indent=2))
    for record in records:
        target = Path(record['path'])
        assert target.resolve(strict=True) == target and target.is_relative_to(BASE)
        shutil.rmtree(target)
        record['status'] = 'deleted'
        # Preserve trial metrics/configs and best/stop metadata; invalidate its resume pointer.
        pointer = target.parent/'latest_checkpointed_iteration.txt'
        if pointer.is_file() and pointer.read_text().strip() == target.name.removeprefix('global_step_'):
            pointer.unlink()
        JOURNAL.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
