"""Exercise interruption recovery before retiring checkpoint tensors."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import qwen3_4b_storage as storage

class ArchiveTests(unittest.TestCase):
    def test_retry_after_partial_retirement_preserves_evaluated_model(self):
        self.archive_interruption_case(8)

    def test_four_rank_archive_interruption_preserves_evaluated_model(self):
        self.archive_interruption_case(4)

    def archive_interruption_case(self,world):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp).resolve();w=a/'pipelines/suite';w.mkdir(parents=True)
            base=a/'ckpts/project';run=base/'qwen3-4b-example';actor=run/'global_step_250/actor'
            hf=actor/'huggingface';hf.mkdir(parents=True);(hf/'config.json').write_text('{}')
            (actor/'fsdp_config.json').write_text(json.dumps({'world_size':world}))
            for rank in range(world):
                for kind in ('model','optim'):(actor/f'{kind}_world_size_{world}_rank_{rank}.pt').write_bytes(b'source')
            (actor/f'extra_state_world_size_{world}_rank_0.pt').write_bytes(b'rng')
            (run/'latest_checkpointed_iteration.txt').write_text('250')
            (run/'training_stop.json').write_text(json.dumps(dict(actual_step=250,status='complete')))
            merged=a/'merged_models'/run.name;merged.mkdir(parents=True)
            (merged/'model.safetensors').write_bytes(b'evaluated-model')
            (merged/'config.json').write_text('{}')
            ev=a/'eval/tag';ev.mkdir(parents=True)
            (ev/'nested_pass8_pass16.json').write_text(json.dumps(dict(num_questions=1546)))
            other=base/'other-run';other.mkdir();(other/'keep.pt').write_bytes(b'other')
            original=Path.unlink;interrupted=[False]
            def fail_once(path,*args,**kw):
                if path.name==f'model_world_size_{world}_rank_1.pt' and not interrupted[0]:
                    interrupted[0]=True;raise OSError('simulated interruption during retirement')
                return original(path,*args,**kw)
            with patch.multiple(storage,A=a,W=w,BASE=base):
                with patch.object(Path,'unlink',fail_once):
                    with self.assertRaises(OSError):storage.archive(run,merged,'tag')
                self.assertEqual((hf/'model.safetensors').read_bytes(),b'evaluated-model')
                storage.archive(run,merged,'tag')
                self.assertEqual(json.loads((run/'inference-archive.json').read_text())['status'],'complete')
                self.assertEqual((hf/'model.safetensors').read_bytes(),b'evaluated-model')
                self.assertFalse(list(actor.glob('model_world*.pt')))
                self.assertFalse(list(actor.glob('optim_world*.pt')))
                self.assertEqual((actor/f'extra_state_world_size_{world}_rank_0.pt').read_bytes(),b'rng')
                self.assertEqual((other/'keep.pt').read_bytes(),b'other')
                self.assertFalse((run/'latest_checkpointed_iteration.txt').exists())
                storage.archive(run,merged,'tag') # completed retries are idempotent

    def test_reject_foreign_run(self):
        with self.assertRaises(AssertionError):storage.checked('/tmp/unrelated')

    def test_resumed_source_retired_only_after_complete_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp).resolve();w=a/'pipelines';w.mkdir()
            base=a/'ckpts/project';run=base/'qwen3-4b-frpo_tolerance-s250-seed42-20261127-v1'
            old=run/'global_step_50';old.mkdir(parents=True);(old/'keep.pt').write_bytes(b'old')
            new=run/'global_step_75';actor=new/'actor';actor.mkdir(parents=True)
            (new/'data.pt').write_bytes(b'dataloader');(actor/'fsdp_config.json').write_text('{"world_size":1}')
            for kind in ('model','extra_state'):(actor/f'{kind}_world_size_1_rank_0.pt').write_bytes(b'state')
            (run/'latest_checkpointed_iteration.txt').write_text('75')
            (w/'state.json').write_text(json.dumps({'recoveries':[{'method':'frpo_tolerance','checkpoint_step':50}]}))
            with patch.multiple(storage,A=a,W=w,BASE=base):
                with self.assertRaises(ValueError):storage.retire_resume_source(run)
                self.assertTrue(old.exists())
                (actor/'optim_world_size_1_rank_0.pt').write_bytes(b'Adam')
                self.assertEqual(storage.retire_resume_source(run),[str(old)])
                self.assertFalse(old.exists());self.assertTrue(new.exists())
                self.assertEqual(storage.retire_resume_source(run),[])

if __name__=='__main__':unittest.main()
