"""Calibration-only full-context probe; never enabled for formal experiments."""
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

class FullContextProbe(SingleTurnAgentLoop):
    def __init__(self,*args,probe_response_tokens=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.probe_response_tokens=int(probe_response_tokens or self.response_length)
        assert 0<self.probe_response_tokens<=self.response_length

    async def apply_chat_template(self,*args,**kwargs):
        ids=await super().apply_chat_template(*args,**kwargs)
        assert len(ids)<=self.prompt_length
        # Ordinary vocabulary token, not EOS/pad. All positions remain visible.
        return [42]*(self.prompt_length-len(ids))+ids

    async def run(self,sampling_params,**kwargs):
        params=dict(sampling_params,min_tokens=self.probe_response_tokens,max_tokens=self.probe_response_tokens)
        return await super().run(params,**kwargs)
