import json
from pathlib import Path
import tempfile
import unittest
from verl.trainer.ppo.budget_stopping import ValidationPlateau, snapshot_best_actor


class TestStopping(unittest.TestCase):
    def test_minimum_observation_and_patience(self):
        tracker = ValidationPlateau(min_steps=100, patience=4, min_delta=.01, min_validations=6)
        for step in (0, 25, 50, 75, 100):
            _, stop = tracker.update(step, .3)
            self.assertFalse(stop)
        self.assertTrue(tracker.update(125, .3)[1])

    def test_improvement_resets_patience(self):
        tracker = ValidationPlateau(min_steps=0, patience=2, min_delta=.01, min_validations=2)
        tracker.update(0, .3)
        self.assertFalse(tracker.update(25, .305)[1])
        self.assertFalse(tracker.update(50, .32)[1])
        self.assertEqual(tracker.bad_count, 0)
        self.assertFalse(tracker.update(75, .321)[1])
        self.assertTrue(tracker.update(100, .32)[1])
        self.assertEqual(tracker.best_step, 75)

    def test_restore_ignores_observations_after_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.json'
            tracker = ValidationPlateau()
            tracker.update(0, .3)
            tracker.update(25, .4)
            tracker.update(50, .5)
            tracker.save(path)
            restored = ValidationPlateau()
            restored.restore(path, 25)
            self.assertEqual(restored.best, .4)
            self.assertEqual(len(restored.history), 2)
        with self.assertRaises(ValueError):
            tracker.update(75, float('nan'))

    def test_model_only_snapshot_survives_checkpoint_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (25, 50):
                actor = root/f'global_step_{step}'/'actor'
                (actor/'huggingface').mkdir(parents=True)
                (actor/'huggingface/config.json').write_text('{}')
                (actor/'model_world_size_1_rank_0.pt').write_text(f'weights{step}')
                (actor/'optim_world_size_1_rank_0.pt').write_text('optimizer')
                snapshot_best_actor(root, step)
                (actor/'model_world_size_1_rank_0.pt').unlink()
                self.assertEqual((root/'best_actor/model_world_size_1_rank_0.pt').read_text(), f'weights{step}')
                self.assertFalse((root/'best_actor/optim_world_size_1_rank_0.pt').exists())
            self.assertEqual(len(list(root.glob('best_actor_step_*'))), 1)


if __name__ == '__main__':
    unittest.main()
