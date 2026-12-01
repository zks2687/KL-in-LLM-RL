import math
import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.frpo_local import (
    compute_frpo_reference_cost, local_kl_loss_matrix, reference_terms,
    validate_frpo_local_config,
)
from verl.trainer.ppo.core_algos import compute_prl_future_kl, agg_loss


class FrpoLocalTests(unittest.TestCase):
    def test_active_engine_loss_routes_and_gradients(self):
        from verl.workers.utils.losses import ppo_loss
        class EngineData(dict):
            def select(self,*keys):return EngineData({key:self[key] for key in keys})
            def to_padded_tensor(self):return self
        for eps in (0.,.2):
            cfg=OmegaConf.create(dict(loss_agg_mode='token-mean',loss_scale_factor=None,
                global_batch_info={},use_kl_loss=False,entropy_coeff=0.,clip_ratio=.2,
                clip_ratio_low=.2,clip_ratio_high=.2,clip_ratio_c=3.,
                policy_loss=dict(loss_mode='vanilla',frpo_local_placement='loss',frpo_eta=100.,
                    frpo_reference_regularizer='tolerance_k1' if eps else 'original',frpo_reference_epsilon=eps)))
            current=torch.tensor([[-2.,-3.,-4.],[-2.1,-3.1,-4.1]],requires_grad=True)
            old=current.detach()-.02;ref=current.detach()-.3
            mask=torch.tensor([[1,1,1],[1,1,0]])
            a=torch.full_like(current,.5)
            data=EngineData(dp_size=1,batch_num_tokens=5,global_batch_size=2,
                response_mask=mask,old_log_probs=old,ref_log_prob=ref,advantages=a)
            with patch('verl.workers.utils.losses.no_padding_2_padding',side_effect=lambda value,_:value):
                loss,metrics=ppo_loss(cfg,dict(log_probs=current),data)
            matrix=local_kl_loss_matrix(current,old,ref,mask,eps)
            expected=(-(current-old).exp()*a*mask).sum()/5+.01*(matrix*mask).sum()/5
            torch.testing.assert_close(loss,expected)
            torch.testing.assert_close(torch.autograd.grad(loss,current,retain_graph=True)[0],
                                       torch.autograd.grad(expected,current)[0])
            self.assertIn('frpo_local_loss',metrics)
            self.assertEqual(metrics['kl_coef'],.01)

    def test_real_actor_path_receives_reference_without_native_kl_loss(self):
        from verl import DataProto
        from verl.workers.actor.dp_actor import DataParallelPPOActor
        model=torch.nn.Linear(1,1,bias=False)
        model.weight.data.fill_(-2.)
        cfg=OmegaConf.create(dict(ppo_mini_batch_size=2,ppo_micro_batch_size_per_gpu=2,
            ppo_epochs=1,use_dynamic_bsz=False,use_kl_loss=False,entropy_coeff=0.,
            calculate_entropy=False,loss_agg_mode='token-mean',clip_ratio=.2,
            clip_ratio_low=.2,clip_ratio_high=.2,clip_ratio_c=3.,
            global_batch_info=dict(dp_size=1,batch_num_tokens=6),
            policy_loss=dict(loss_mode='vanilla',frpo_local_placement='loss',frpo_eta=100.,
                frpo_reference_regularizer='tolerance_k1',frpo_reference_epsilon=.2)))
        optimizer=torch.optim.SGD(model.parameters(),lr=0.)
        actor=SimpleNamespace(actor_module=model,actor_optimizer=optimizer,config=cfg,
            use_prefix_grouper=False,scaler=None,
            _forward_micro_batch=lambda inputs,**kwargs:dict(log_probs=model.weight.expand_as(inputs['old_log_probs'])),
            _optimizer_step=lambda:model.weight.grad.norm())
        mask=torch.ones(4,3)
        data=DataProto.from_dict(tensors=dict(responses=torch.ones(4,3,dtype=torch.long),
            response_mask=mask,input_ids=torch.ones(4,3,dtype=torch.long),attention_mask=mask,
            position_ids=torch.zeros(4,3,dtype=torch.long),old_log_probs=mask*-2.1,
            ref_log_prob=mask*-2.3,advantages=mask*.5),meta_info=dict(temperature=1.,pad_token_id=0))
        function=DataParallelPPOActor.update_policy
        while hasattr(function,'__wrapped__'):function=function.__wrapped__
        with patch('verl.workers.actor.dp_actor.get_device_id',return_value='cpu'):
            metrics=function(actor,data)
        self.assertIn('actor/frpo_local_loss',metrics)
        self.assertTrue(math.isfinite(metrics['actor/kl_loss']))
        self.assertGreater(abs(metrics['actor/kl_loss']),0)

    def test_driver_integration_preserves_outcome_advantage_and_strict_future(self):
        from verl import DataProto
        from verl.trainer.ppo.ray_trainer import apply_prm_reward_adjustment
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
        mask=torch.ones(2,3)
        old=torch.tensor([[-2.1,-3.2,-4.3],[-2.,-3.,-4.]])
        ref=torch.tensor([[-2.,-3.,-4.],[-2.2,-3.3,-4.1]])
        rewards=torch.tensor([[0.,0.,1.],[0.,0.,0.]])
        uids=np.array(['same','same'])
        batch=DataProto.from_dict(tensors=dict(old_log_probs=old,ref_log_prob=ref,
            response_mask=mask,responses=torch.ones(2,3,dtype=torch.long)),non_tensors=dict(uid=uids))
        outcome,_=compute_grpo_outcome_advantage(rewards.clone(),mask,uids)
        for eps,regularizer in ((0.,'original'),(.2,'tolerance_k1')):
            prm=OmegaConf.create(dict(eta=100.,local_placement='loss',reference_regularizer=regularizer,
                reference_epsilon=eps,kl_estimator='reverse_k1',adv='orm',step_split='none'))
            shaped=apply_prm_reward_adjustment(rewards.clone(),batch,None,
                OmegaConf.create(dict(norm_adv_by_std_in_grpo=True)),prm,2)
            expected=outcome-.01*compute_frpo_reference_cost(old,ref,mask,'loss',eps)
            torch.testing.assert_close(shaped,expected)

    def test_is_estimator_matches_conditional_kl_under_old_sampling(self):
        old_p=torch.tensor([[.2,.3,.5]])
        current_p=torch.tensor([[.3,.4,.3]])
        ref_p=torch.tensor([[.25,.25,.5]])
        for eps in (0.,.2):
            matrix=local_kl_loss_matrix(current_p.log(),old_p.log(),ref_p.log(),torch.ones_like(old_p),eps)
            z=(current_p/ref_p).log()
            signal,_=reference_terms(z,eps)
            torch.testing.assert_close((old_p*matrix).sum(),(current_p*signal).sum())

    def test_zero_epsilon_reproduces_original_k1_boundary_and_future(self):
        old=torch.tensor([[-1.1,-2.2,-3.3],[-2.,-2.,-2.]])
        ref=torch.tensor([[-1.,-2.,-3.],[-2.2,-2.4,-2.6]])
        mask=torch.tensor([[1,1,0],[1,1,1]])
        expected=compute_prl_future_kl(old,ref,response_mask=mask,kl_estimator='reverse_k1')
        actual=compute_frpo_reference_cost(old,ref,mask,'advantage',0)
        torch.testing.assert_close(actual,expected)
        future=compute_frpo_reference_cost(old,ref,mask,'loss',0)
        boundary=(old-ref+1)*mask
        torch.testing.assert_close(actual,future+boundary)
        self.assertAlmostEqual(float(future[1,0]),.4+.6,places=6)
        self.assertEqual(float(future[1,-1]),0)
        self.assertFalse(actual.requires_grad)

    def test_local_is_gradient_matches_boundary_including_band_edges(self):
        for eps in (0.,.2):
            z=torch.tensor([[-.7,math.log(.8),-.1,0.,.1,math.log(1.2),.8]])
            ref=torch.full_like(z,-3.,requires_grad=True)
            old=(ref.detach()+z-.02).requires_grad_()
            current=(ref.detach()+z).requires_grad_()
            matrix=local_kl_loss_matrix(current,old,ref,torch.ones_like(z),eps)
            matrix.sum().backward()
            d=z if eps==0 else z-z.clamp(math.log1p(-eps),math.log1p(eps))
            expected=(current.detach()-old.detach()).exp()*(1+d)
            torch.testing.assert_close(current.grad,expected)
            self.assertIsNone(old.grad)
            self.assertIsNone(ref.grad)

    def test_initial_full_actor_gradient_matches_original_frpo(self):
        ref=torch.tensor([[-2.,-3.,-4.]])
        old=ref+torch.tensor([[-.3,.2,.7]])
        a=torch.tensor([[.5,-.8,0.]])
        mask=torch.ones_like(a)
        current=old.clone().requires_grad_()
        rho=(current-old).exp()
        inclusive=compute_frpo_reference_cost(old,ref,mask,'advantage',0)
        future=compute_frpo_reference_cost(old,ref,mask,'loss',0)
        baseline=-(rho*(a-.01*inclusive)).mean()
        split=-(rho*(a-.01*future)).mean()+.01*local_kl_loss_matrix(current,old,ref,mask,0).mean()
        g0=torch.autograd.grad(baseline,current,retain_graph=True)[0]
        g1=torch.autograd.grad(split,current)[0]
        torch.testing.assert_close(g0,g1)

    def test_tolerance_expectation_and_zero_limit(self):
        generator=torch.Generator().manual_seed(42)
        for eps in (0.,.2,.5):
            for _ in range(12):
                p=torch.softmax(torch.randn(9,generator=generator,dtype=torch.float64),0)
                q=torch.softmax(torch.randn(9,generator=generator,dtype=torch.float64),0)
                z=(p/q).log()
                f,b=reference_terms(z,eps)
                if eps==0:
                    self.assertTrue(torch.equal(f,z))
                    torch.testing.assert_close(b,z+1)
                d=z if eps==0 else z-z.clamp(math.log1p(-eps),math.log1p(eps))
                centered=(-d).expm1()+d
                torch.testing.assert_close((p*f).sum(),(p*centered).sum())
                self.assertGreaterEqual(float((p*f).sum()),-1e-12)

    def test_masked_nonfinite_values_and_empty_rows_are_harmless(self):
        p=torch.tensor([[-2.,float('nan')],[float('inf'),float('nan')]],requires_grad=True)
        old=torch.tensor([[-2.1,float('inf')],[float('nan'),float('nan')]])
        ref=torch.tensor([[-2.2,float('nan')],[float('inf'),float('inf')]])
        mask=torch.tensor([[1,0],[0,0]])
        for eps in (0.,.2):
            costs=compute_frpo_reference_cost(old,ref,mask,'loss',eps)
            self.assertTrue(torch.isfinite(costs).all())
            matrix=local_kl_loss_matrix(p,old,ref,mask,eps)
            self.assertTrue(torch.isfinite(matrix).all())
            matrix.sum().backward()
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertEqual(float(p.grad[1].sum()),0)
            p.grad=None

    def test_global_token_aggregation_keeps_local_weight_when_microbatched(self):
        values=torch.arange(12,dtype=torch.float32).reshape(3,4).requires_grad_()
        mask=torch.tensor([[1,1,1,0],[1,0,0,0],[1,1,0,0]])
        kwargs=dict(loss_agg_mode='token-mean',batch_num_tokens=int(mask.sum()),dp_size=1)
        full=agg_loss(values,mask,**kwargs)
        split=sum(agg_loss(values[i:i+1],mask[i:i+1],**kwargs) for i in range(3))
        torch.testing.assert_close(full,split)
        torch.testing.assert_close(torch.autograd.grad(full,values,retain_graph=True)[0],
                                   torch.autograd.grad(split,values)[0])

    def test_invalid_inputs_fail_without_silent_clipping(self):
        z=torch.zeros(1,2);mask=torch.ones_like(z)
        for epsilon in (-.1,1.,float('nan')):
            with self.assertRaises(ValueError): reference_terms(z,epsilon)
        with self.assertRaises(FloatingPointError):
            local_kl_loss_matrix(z+1000,z,z,mask,0)
        with self.assertRaises(FloatingPointError):
            compute_frpo_reference_cost(z-1000,z,mask,'loss',.2)
        with self.assertRaises(ValueError):
            compute_frpo_reference_cost(z,z,mask,'unknown',0)

    def test_mirrored_config_and_double_regularization_guards(self):
        config=OmegaConf.create(dict(
            prm=dict(eta=100.,local_placement='loss',reference_regularizer='original',reference_epsilon=0.,
                     kl_estimator='reverse_k1',adv='orm',step_split='none'),
            algorithm=dict(adv_estimator='prm',use_kl_in_reward=False),ktg=dict(enabled=False),
            actor_rollout_ref=dict(actor=dict(use_kl_loss=False,policy_loss=dict(loss_mode='vanilla',
                frpo_local_placement='${prm.local_placement}',frpo_eta='${prm.eta}',
                frpo_reference_regularizer='${prm.reference_regularizer}',
                frpo_reference_epsilon='${prm.reference_epsilon}')))))
        validate_frpo_local_config(config)
        config.prm.reference_regularizer='tolerance_k1';config.prm.reference_epsilon=.2
        validate_frpo_local_config(config)
        for path,value in [('ktg.enabled',True),('actor_rollout_ref.actor.use_kl_loss',True),
                           ('prm.length_normalize',True),('prm.kl_estimator','reverse_k3')]:
            bad=OmegaConf.create(OmegaConf.to_container(config,resolve=False))
            OmegaConf.update(bad,path,value)
            with self.assertRaises(ValueError): validate_frpo_local_config(bad)
        bad=OmegaConf.create(OmegaConf.to_container(config,resolve=False))
        bad.actor_rollout_ref.actor.policy_loss.frpo_eta=200
        with self.assertRaises(ValueError): validate_frpo_local_config(bad)


if __name__=='__main__': unittest.main()
