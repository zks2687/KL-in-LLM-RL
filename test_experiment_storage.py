import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiment_storage import StorageGuard


class StorageTests(unittest.TestCase):
    def test_compaction_removes_optimizer_aliases_and_keeps_latest_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            run = assets/'ckpts/project/run'
            for step in (25,50):
                actor = run/f'global_step_{step}/actor'
                actor.mkdir(parents=True)
                (actor/'optim_world_size_1_rank_0.pt').write_text('optimizer')
                (actor/'model_world_size_1_rank_0.pt').write_text('weights')
                archive = run/f'retained_ckpts/global_step_{step}/actor'
                archive.mkdir(parents=True)
                os.link(actor/'optim_world_size_1_rank_0.pt',archive/'optim_world_size_1_rank_0.pt')
                (archive.parent/'.frpo-retained-checkpoint.json').write_text('{}')
            (run/'latest_checkpointed_iteration.txt').write_text('50')
            guard = StorageGuard(assets,[run],assets/'cleanup.jsonl')
            guard.compact(run)
            self.assertFalse((run/'global_step_25/actor/optim_world_size_1_rank_0.pt').exists())
            self.assertFalse((run/'retained_ckpts/global_step_25/actor/optim_world_size_1_rank_0.pt').exists())
            self.assertTrue((run/'global_step_50/actor/optim_world_size_1_rank_0.pt').exists())
            self.assertTrue((run/'global_step_25/actor/model_world_size_1_rank_0.pt').exists())
            guard.compact(run,include_latest=True)
            self.assertFalse((run/'latest_checkpointed_iteration.txt').exists())
            self.assertEqual(json.loads((run/'storage_policy.json').read_text())['model_only_steps'],[25,50])

    def test_active_run_and_external_path_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            run = assets/'ckpts/project/run'
            run.mkdir(parents=True)
            guard = StorageGuard(assets,[run],assets/'cleanup.jsonl')
            with self.assertRaises(ValueError):
                guard.checked_run(assets.parent/'elsewhere')
            with patch('experiment_storage.shutil.disk_usage') as disk, patch.object(guard,'compact') as compact:
                disk.return_value.free = 90*1024**3
                with self.assertRaises(RuntimeError):
                    guard.ensure([run],active_run=run)
                # Only older owned archives may be compacted in an active run.
                compact.assert_called_once_with(run,include_latest=False,archives_only=True)

    def test_transient_reserve_low_is_not_a_running_job_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            (assets/'ckpts').mkdir()
            guard = StorageGuard(assets,[],assets/'cleanup.jsonl')
            with patch('experiment_storage.shutil.disk_usage') as disk:
                disk.return_value.free = 100*1024**3
                self.assertEqual(guard.ensure([],require_reserve=False),100)
                with self.assertRaises(RuntimeError):
                    guard.ensure([],require_reserve=True)
                disk.return_value.free = 79*1024**3
                with self.assertRaises(RuntimeError):
                    guard.ensure([],require_reserve=False)

    def test_active_old_archive_optimizer_can_retire_but_latest_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            run = assets/'ckpts/project/run'
            old_actor = run/'retained_ckpts/global_step_25/actor'
            old_actor.mkdir(parents=True)
            (old_actor.parent/'.frpo-retained-checkpoint.json').write_text('{}')
            (old_actor/'optim_world_size_1_rank_0.pt').write_text('old optimizer')
            (old_actor/'model_world_size_1_rank_0.pt').write_text('weights')
            latest = run/'global_step_50/actor'
            latest.mkdir(parents=True)
            (latest/'optim_world_size_1_rank_0.pt').write_text('latest optimizer')
            (run/'latest_checkpointed_iteration.txt').write_text('50')
            guard = StorageGuard(assets,[run],assets/'cleanup.jsonl')
            with patch('experiment_storage.shutil.disk_usage') as disk:
                disk.return_value.free = 100*1024**3
                guard.ensure([],active_run=run,require_reserve=False)
            self.assertFalse((old_actor/'optim_world_size_1_rank_0.pt').exists())
            self.assertTrue((old_actor/'model_world_size_1_rank_0.pt').exists())
            self.assertTrue((latest/'optim_world_size_1_rank_0.pt').exists())
            self.assertEqual((run/'latest_checkpointed_iteration.txt').read_text(),'50')


if __name__ == '__main__':
    unittest.main()
