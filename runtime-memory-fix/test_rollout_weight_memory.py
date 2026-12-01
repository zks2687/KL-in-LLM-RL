"""The active engine must free inactive training blocks before vLLM weight wakeup."""
import asyncio
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch
from verl.workers import engine_workers as module

class WeightMemoryTests(unittest.TestCase):
    def run_case(self,free_cache=True,backend='naive'):
        events=[];value=torch.tensor([2.,3.]);received=[]
        engine=NS(is_param_offload_enabled=False,
            get_per_tensor_param=lambda **kw:(iter([('weight',value)]),None))
        async def resume(*,tags):
            if tags==['weights']:
                self.assertTrue(events and events[-1]=='trim', 'vLLM cannot reclaim inactive PyTorch blocks')
            elif tags==['kv_cache']:self.assertIn('transfer',events)
            else:self.fail(tags)
            events.append(tags[0])
        async def update(params,**kwargs):
            received.extend(params);events.append('transfer');self.assertEqual(kwargs['global_steps'],229)
        async def send(params):received.extend(params);events.append('send')
        rollout=NS(resume=resume,update_weights=update)
        worker=NS(config=NS(rollout=NS(checkpoint_engine=NS(backend=backend),free_cache_engine=free_cache)),
            actor=NS(engine=engine),rollout=rollout,layered_summon=False,peft_merge=True,
            base_sync_done=False,checkpoint_engine=NS(send_weights=send))
        def trim(**kwargs):self.assertTrue(kwargs['force_sync']);events.append('trim')
        with patch.dict(os.environ,{'VERL_ROLLOUT_MEMORY_TRACE':'0'}), \
             patch.object(module,'aggressive_empty_cache',side_effect=trim), \
             patch.object(module,'set_expandable_segments'),patch.object(module,'log_gpu_memory_usage'):
            asyncio.run(module.ActorRolloutRefWorker.update_weights(worker,global_steps=229))
        self.assertEqual(len(received),1);self.assertIs(received[0][1],value)
        torch.testing.assert_close(value,torch.tensor([2.,3.]))
        return events,worker

    def test_trim_before_weight_wakeup_and_before_kv_cache(self):
        events,worker=self.run_case()
        self.assertEqual(events,['trim','weights','transfer','trim','kv_cache'])
        self.assertTrue(worker.base_sync_done)

    def test_no_wakeup_when_free_cache_disabled(self):
        events,_=self.run_case(free_cache=False)
        self.assertEqual(events,['transfer','trim'])

    def test_disaggregated_send_path_unchanged(self):
        events,_=self.run_case(backend='mock_disaggregated')
        self.assertEqual(events,['send'])

if __name__=='__main__':unittest.main()
