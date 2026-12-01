import math
from pathlib import Path
import sys
import unittest
import numpy as np
from omegaconf import OmegaConf
import torch
from verl.trainer.ppo.ktg import compute_ktg_advantages, validate_ktg_config

sys.path.insert(0,str(Path('/root/KL-in-LLM-RL')))
from frpo_methods import method_overrides


class TestKTG(unittest.TestCase):
    def test_matches_direct_strict_suffix_oracle(self):
        old = torch.tensor([[-2.,-3.,-4.,-5.],[-1.,-2.,-3.,-4.]])
        ref = old+torch.tensor([[.2,-.4,.3,.9],[-.1,.6,0.,-.2]])
        mask = torch.tensor([[1,1,1,0],[1,1,1,1]])
        advantages = torch.ones_like(old)
        adjusted, future, costs = compute_ktg_advantages(advantages,old,ref,mask,4.5)
        oracle = torch.zeros_like(old)
        for i in range(2):
            for t in range(4):
                if mask[i,t]:
                    oracle[i,t] = sum((math.expm1(float(ref[i,j]-old[i,j]))-float(ref[i,j]-old[i,j]))
                        for j in range(t+1,4) if mask[i,j])/mask[i].sum()
        torch.testing.assert_close(future,oracle)
        torch.testing.assert_close(adjusted,(advantages-4.5*oracle)*mask)
        self.assertEqual(float(future[0,2]),0)
        self.assertEqual(float(future[1,3]),0)

    def test_masked_nan_and_empty_response_are_harmless(self):
        old = torch.tensor([[0.,float('nan')],[float('inf'),float('nan')]])
        ref = torch.tensor([[0.,float('inf')],[float('nan'),float('inf')]])
        mask = torch.tensor([[1,0],[0,0]])
        out,future,cost = compute_ktg_advantages(torch.ones_like(old),old,ref,mask)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(future.sum()+cost.sum()),0)
        self.assertEqual(float(out[1].sum()),0)

    def test_beta_zero_identity_and_no_gradient_through_future(self):
        old = torch.tensor([[-2.,-3.]],requires_grad=True)
        ref = torch.tensor([[-1.9,-3.3]],requires_grad=True)
        advantage = torch.tensor([[1.,-.5]],requires_grad=True)
        adjusted,_,_ = compute_ktg_advantages(advantage,old,ref,torch.ones_like(old),0)
        self.assertFalse(adjusted.requires_grad)
        torch.testing.assert_close(adjusted,advantage.detach())
        current = torch.tensor([[-2.1,-3.2]],requires_grad=True)
        # Existing local KL remains differentiable independently of detached credit.
        ratio = ref.detach()-current
        loss = -(torch.exp(current-old.detach())*adjusted).mean()+.01*(ratio.expm1()-ratio).mean()
        loss.backward()
        self.assertIsNotNone(current.grad)
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertIsNone(advantage.grad)

    def test_invalid_costs_and_coefficients_fail(self):
        base = torch.zeros(1,2)
        for beta in (-1,float('nan')):
            with self.assertRaises(ValueError):
                compute_ktg_advantages(base,base,base,torch.ones_like(base),beta)
        with self.assertRaises(FloatingPointError):
            compute_ktg_advantages(base,base,base+1000,torch.ones_like(base))

    def test_catalog_routes_and_rejects_double_regularization(self):
        base = OmegaConf.create(dict(algorithm=dict(adv_estimator='grpo',use_kl_in_reward=False),
            actor_rollout_ref=dict(actor=dict(use_kl_loss=False,kl_loss_coef=.01,kl_loss_type='k3',
                policy_loss=dict(loss_mode='vanilla')))))
        for method in ('ktg','grpo_no_kl','grpo_kl_loss','grpo_kl_reward','frpo','frpo_tolerance'):
            config = OmegaConf.merge(base,OmegaConf.from_dotlist(method_overrides(method)))
            validate_ktg_config(config)
            self.assertEqual(config.ktg.enabled,method=='ktg')
            self.assertEqual(config.actor_rollout_ref.actor.use_kl_loss,method in ('ktg','grpo_kl_loss'))
            self.assertEqual(config.algorithm.use_kl_in_reward,method=='grpo_kl_reward')
        config = OmegaConf.merge(base,OmegaConf.from_dotlist(method_overrides('ktg')))
        config.algorithm.use_kl_in_reward = True
        with self.assertRaises(ValueError):
            validate_ktg_config(config)


if __name__ == '__main__':
    unittest.main()
