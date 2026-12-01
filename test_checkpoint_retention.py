import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from checkpoint_retention import maintain, run_path


class RetentionTests(unittest.TestCase):
    def checkpoint(self, run, step):
        source = run/f'global_step_{step}'
        actor = source/'actor'
        actor.mkdir(parents=True)
        (source/'data.pt').write_text('dataloader')
        (actor/'fsdp_config.json').write_text(json.dumps({'world_size': 1}))
        for kind in ('model', 'optim', 'extra_state'):
            (actor/f'{kind}_world_size_1_rank_0.pt').write_text(str(step))
        (run/'latest_checkpointed_iteration.txt').write_text(str(step))
        return source

    def test_keep_latest_three_survive_native_rotation_and_preserve_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            best = run/'best_actor_step_1'
            best.mkdir()
            (best/'model.pt').write_text('best')
            (run/'best_actor').symlink_to(best, target_is_directory=True)
            for step in range(1, 6):
                source = self.checkpoint(run, step)
                maintain(run)
                shard = 'actor/model_world_size_1_rank_0.pt'
                self.assertEqual((source/shard).stat().st_ino,
                    (run/'retained_ckpts'/source.name/shard).stat().st_ino)
                shutil.rmtree(source/'actor')
            self.assertEqual(sorted(p.name for p in (run/'retained_ckpts').iterdir()),
                             ['global_step_3', 'global_step_4', 'global_step_5'])
            self.assertEqual((run/'retained_ckpts/global_step_3/actor/optim_world_size_1_rank_0.pt').read_text(), '3')
            self.assertEqual((run/'best_actor/model.pt').read_text(), 'best')

    def test_incomplete_and_newer_checkpoint_not_pruned(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            source = self.checkpoint(run, 25)
            (run/'global_step_50/actor').mkdir(parents=True)
            (source/'actor/optim_world_size_1_rank_0.pt').unlink()
            with self.assertRaises(ValueError):
                maintain(run)
            self.assertTrue((run/'global_step_50/actor').exists())
            self.assertFalse((run/'retained_ckpts/global_step_25').exists())

    def test_reject_external_paths_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)/'ckpts'
            (base/'project/run').mkdir(parents=True)
            self.assertEqual(run_path(base/'project/run', base), base/'project/run')
            for path in (base, base/'project', Path(tmp)/'outside/run'):
                with self.assertRaises(ValueError):
                    run_path(path, base)
            (base/'project/link').symlink_to(base/'project/run', target_is_directory=True)
            with self.assertRaises(ValueError):
                run_path(base/'project/link', base)

    def test_unknown_archive_never_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.checkpoint(run, 25)
            unknown = run/'retained_ckpts/global_step_1'
            unknown.mkdir(parents=True)
            with self.assertRaises(ValueError):
                maintain(run)
            self.assertTrue(unknown.exists())


if __name__ == '__main__':
    unittest.main()
