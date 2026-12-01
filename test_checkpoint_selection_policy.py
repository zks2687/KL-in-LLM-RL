import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from checkpoint_selection_policy import enforce


class SelectionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.assets = Path(self.tmp.name)
        self.base = self.assets/'ckpts'
        self.run = self.base/'project'/'run'
        self.run.mkdir(parents=True)
        self.journal = self.assets/'cleanup.jsonl'

    def actor(self,relative):
        path = self.run/relative
        path.mkdir(parents=True)
        (path/'fsdp_config.json').write_text(json.dumps({'world_size':1}))
        (path/'model_world_size_1_rank_0.pt').write_bytes(b'weights')
        return path

    def spec(self,evaluation=250,latest=250,active=False):
        return dict(method='test',name='run',run=str(self.run),evaluation_step=evaluation,
                    maximum_step=latest,active=active)

    def test_same_selected_and_maximum_keeps_one_state(self):
        selected = self.actor('global_step_250/actor')
        self.actor('global_step_125/actor')
        self.actor('retained_ckpts/global_step_225/actor')
        best = self.actor('best_actor_step_175')
        (best/'.frpo-owned-snapshot').touch()
        (self.run/'best_actor').symlink_to(best.name)
        result = enforce(self.spec(),self.base,self.journal)
        self.assertEqual(result['retained_steps'],[250])
        self.assertEqual((selected/'model_world_size_1_rank_0.pt').read_bytes(),b'weights')
        self.assertFalse((self.run/'global_step_125').exists())
        self.assertFalse(best.exists())
        self.assertFalse((self.run/'best_actor').is_symlink())
        self.assertEqual(list((self.run/'retained_ckpts').iterdir()),[])

    def test_stopped_method_without_evaluation_retains_only_maximum(self):
        self.actor('global_step_200/actor')
        self.actor('retained_ckpts/global_step_175/actor')
        result=enforce(self.spec(None,200),self.base,self.journal)
        self.assertEqual(result['retained_steps'],[200])
        self.assertEqual(list((self.run/'retained_ckpts').iterdir()),[])

    def test_different_evaluated_step_is_materialized_without_copying_weights(self):
        self.actor('global_step_225/actor')
        source = self.actor('best_actor_step_200')
        (source/'.frpo-owned-snapshot').touch()
        inode = (source/'model_world_size_1_rank_0.pt').stat().st_ino
        (self.run/'best_actor').symlink_to(source.name)
        self.actor('retained_ckpts/global_step_175/actor')
        result = enforce(self.spec(200,225),self.base,self.journal)
        target = self.run/'global_step_200/actor'
        self.assertEqual(result['retained_steps'],[200,225])
        self.assertEqual((target/'model_world_size_1_rank_0.pt').stat().st_ino,inode)
        self.assertEqual((self.run/'best_actor').resolve(),target)
        self.assertFalse(source.exists())

    def test_active_writer_is_protected_and_latest_backup_survives(self):
        self.actor('global_step_25/actor')
        self.actor('retained_ckpts/global_step_25/actor')
        self.actor('global_step_1/actor')
        in_flight = self.run/'global_step_50'
        in_flight.mkdir()
        (self.run/'latest_checkpointed_iteration.txt').write_text('25')
        metrics = self.assets/'runs/run/metrics.jsonl'
        metrics.parent.mkdir(parents=True)
        metrics.write_text(json.dumps({'step':25})+'\n')
        with patch('checkpoint_selection_policy.maintain'):
            result = enforce(self.spec(latest=None,active=True),self.base,self.journal)
        self.assertEqual(result['retained_steps'],[25])
        self.assertTrue(in_flight.exists())
        self.assertTrue((self.run/'retained_ckpts/global_step_25').exists())
        self.assertFalse((self.run/'global_step_1').exists())

    def test_active_cleanup_waits_for_validation_and_snapshot_publication(self):
        self.actor('global_step_25/actor')
        old = self.actor('global_step_1/actor')
        (self.run/'latest_checkpointed_iteration.txt').write_text('25')
        with patch('checkpoint_selection_policy.maintain'):
            result = enforce(self.spec(latest=None,active=True),self.base,self.journal)
        self.assertTrue(result['deferred_until_step_logged'])
        self.assertTrue(old.exists())

    def test_external_or_symlinked_run_is_rejected(self):
        external = self.assets/'outside'
        external.mkdir()
        spec = self.spec()
        spec['run'] = str(external)
        with self.assertRaises(ValueError):
            enforce(spec,self.base,self.journal)
        link = self.base/'project/link'
        link.symlink_to(self.run,target_is_directory=True)
        spec['run'] = str(link)
        with self.assertRaises(ValueError):
            enforce(spec,self.base,self.journal)


if __name__=='__main__':
    unittest.main()
