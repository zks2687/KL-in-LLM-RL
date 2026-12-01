import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from verl.trainer.ppo.budget_stopping import validate_best_actor_snapshot, restore_best_actor_reference, snapshot_best_actor
from verl.utils.tracking import FileLogger


class ResumeTests(unittest.TestCase):
    def test_new_best_after_canonical_alias_keeps_evaluated_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (250,275):
                actor = root/f'global_step_{step}/actor'
                (actor/'huggingface').mkdir(parents=True)
                (actor/'model_world_size_1_rank_0.pt').write_bytes(b'weights')
            (root/'best_actor').symlink_to('global_step_250/actor')
            snapshot_best_actor(root,275)
            self.assertTrue((root/'global_step_250/actor/model_world_size_1_rank_0.pt').exists())
            self.assertEqual((root/'best_actor').resolve(),root/'best_actor_step_275')

    def test_explicit_weight_retirement_preserves_best_score_without_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'checkpoint_policy.json').write_text(json.dumps(dict(
                mode='evaluated_and_latest',retained_actor_paths={'250':str(root/'global_step_250/actor')})))
            self.assertIsNone(restore_best_actor_reference(root,root/'best_actor',175))

    def test_retained_best_reference_uses_canonical_evaluation_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actor = root/'global_step_250/actor'
            actor.mkdir(parents=True)
            (actor/'model_world_size_1_rank_0.pt').write_bytes(b'weights')
            (root/'checkpoint_policy.json').write_text(json.dumps(dict(
                mode='evaluated_and_latest',retained_actor_paths={'250':str(actor)})))
            self.assertEqual(restore_best_actor_reference(root,root/'best_actor',250),str(actor))

    def make_snapshot(self,root,name):
        directory = root/name
        directory.mkdir()
        (directory/'.frpo-owned-snapshot').touch()
        (directory/'model_world_size_1_rank_0.pt').write_text('weights')
        return directory

    def test_owned_legacy_and_unique_best_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('best_actor_step_100','best_actor_step_100_1234abcd'):
                directory = self.make_snapshot(root,name)
                self.assertEqual(validate_best_actor_snapshot(root,directory,100),str(directory))

    def test_wrong_step_and_external_snapshot_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = self.make_snapshot(root,'best_actor_step_100')
            with self.assertRaises(RuntimeError):
                validate_best_actor_snapshot(root,directory,101)
            other = root/'elsewhere'
            other.mkdir()
            external = self.make_snapshot(other,'best_actor_step_100')
            with self.assertRaises(RuntimeError):
                validate_best_actor_snapshot(root,external,100)

    def test_resumed_file_logger_preserves_completed_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'metrics.jsonl'
            with patch.dict(os.environ,{'VERL_FILE_LOGGER_PATH':str(path),'VERL_FILE_LOGGER_APPEND':'0'}):
                logger = FileLogger('project','run')
                logger.log({'value':1},125)
                logger.finish()
            with patch.dict(os.environ,{'VERL_FILE_LOGGER_PATH':str(path),'VERL_FILE_LOGGER_APPEND':'1'}):
                logger = FileLogger('project','run')
                logger.log({'value':2},126)
                logger.finish()
            self.assertEqual([json.loads(line)['step'] for line in path.read_text().splitlines()],[125,126])

    def test_fresh_file_logger_keeps_original_truncate_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'metrics.jsonl'
            path.write_text('stale data\n')
            with patch.dict(os.environ,{'VERL_FILE_LOGGER_PATH':str(path),'VERL_FILE_LOGGER_APPEND':'0'}):
                logger = FileLogger('project','run')
                logger.log({'value':1},0)
                logger.finish()
            self.assertEqual(len(path.read_text().splitlines()),1)
