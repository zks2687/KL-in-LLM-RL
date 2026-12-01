"""CPU mathematical regression checks; no model loading or training."""
import math
import unittest

import torch
from verl.trainer.ppo.core_algos import (
    compute_prl_future_kl, compute_reference_future_cost, compute_tolerance_future_cost,
    compute_policy_loss_prl_current_kl, compute_policy_loss_vanilla,
)


class TestTolerance(unittest.TestCase):
    def test_original_parity(self):
        p = torch.tensor([[0.1, -0.4, 0.2], [0.3, 0.6, -0.2]])
        ref = torch.zeros_like(p)
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        for estimator in ('reverse_k1', 'reverse_k3', 'reverse_k3+',
                          'forward_k1', 'forward_k3', 'forward_k3+'):
            for normalized in (False, True):
                for baseline in (False, True):
                    kwargs = dict(logprob=p, ref_logprob=ref, sample_logprob=p,
                                  response_mask=mask, kl_estimator=estimator,
                                  length_normalize=normalized, use_k3_future_baseline=baseline)
                    self.assertTrue(torch.equal(compute_prl_future_kl(**kwargs),
                                                compute_reference_future_cost(**kwargs)))

    def test_inside_band_and_masked_nan(self):
        p = torch.tensor([[math.log(.9), 0., math.log(1.1), float('nan')]], requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 0]])
        out = compute_tolerance_future_cost(p, torch.zeros_like(p), mask)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        self.assertFalse(out.requires_grad)

    def test_explicit_suffix_and_boundary(self):
        z = torch.tensor([[math.log(.6), 0., math.log(1.5), 100.]])
        mask = torch.tensor([[1, 1, 1, 0]])
        d = [math.log(.6/.8), 0., math.log(1.5/1.2)]
        c = [x + math.expm1(-x) for x in d]
        expected = torch.tensor([[d[0]+c[1]+c[2], c[2], d[2], 0.]])
        actual = compute_tolerance_future_cost(z, torch.zeros_like(z), mask)
        torch.testing.assert_close(actual, expected)
        normed = compute_tolerance_future_cost(z, torch.zeros_like(z), mask, length_normalize=True)
        torch.testing.assert_close(normed, expected / torch.tensor([[3., 2., 1., 1.]]))

    def test_zero_epsilon_unclipped_k3(self):
        z = torch.tensor([[-.7, .3, 0.]])
        cost = z + torch.expm1(-z)
        expected = torch.tensor([[cost[0, 1]+cost[0, 2], cost[0, 2], 0.]]) + z
        torch.testing.assert_close(compute_tolerance_future_cost(z, torch.zeros_like(z), epsilon=0), expected)

    def test_boundary_identity_and_continuity(self):
        z = torch.tensor([-.8, -.1, 0., .1, .7], dtype=torch.float64, requires_grad=True)
        d = z - z.clamp(math.log(.8), math.log(1.2))
        c = d + torch.expm1(-d)
        dc = torch.autograd.grad(c.sum(), z)[0]
        torch.testing.assert_close(c + dc, d)
        for edge in (math.log(.8), math.log(1.2)):
            x = torch.tensor([[edge-1e-6, edge, edge+1e-6]])
            y = compute_tolerance_future_cost(x, torch.zeros_like(x))
            self.assertLess(y.abs().max().item(), 2e-6)

    def test_validation_and_empty_mask(self):
        z = torch.zeros(1, 3)
        for eps in (-.1, 1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                compute_tolerance_future_cost(z, z, epsilon=eps)
        self.assertTrue(torch.equal(compute_tolerance_future_cost(z, z, torch.zeros_like(z)), z))
        with self.assertRaises(ValueError):
            compute_reference_future_cost(z, z, reference_regularizer='bad')
        with self.assertRaises(ValueError):
            compute_reference_future_cost(z, z, reference_regularizer='tolerance', use_k3_future_baseline=True)
        with self.assertRaises(FloatingPointError):
            compute_tolerance_future_cost(torch.full_like(z, -1000), z)

    def test_current_loss_integration_and_gradient(self):
        from verl.workers.config.actor import ActorConfig, PolicyLossConfig
        config = ActorConfig(strategy='fsdp', rollout_n=5, use_dynamic_bsz=True, policy_loss=PolicyLossConfig(
            loss_mode='prl_current_kl', prl_eta=100.,
            prl_reference_regularizer='tolerance', prl_reference_epsilon=.2))
        logp = torch.tensor([[.4, -.5, .1]], requires_grad=True)
        old = logp.detach() - .01
        ref = torch.zeros_like(logp)
        mask = torch.ones_like(logp)
        advantage = torch.ones_like(logp)
        actual, _ = compute_policy_loss_prl_current_kl(
            old, logp, advantage, mask, config=config, ref_log_prob=ref)
        adjusted = advantage - compute_tolerance_future_cost(logp, ref, mask) / 100.
        expected, _ = compute_policy_loss_vanilla(old, logp, adjusted, mask, config=config)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(logp.grad).all())

    def test_old_trainer_integration(self):
        from types import SimpleNamespace
        from verl.trainer.ppo.ray_trainer import apply_prm_reward_adjustment
        p = torch.tensor([[.4, -.5, .1], [.1, .3, -.4]])
        mask = torch.ones_like(p)
        batch = SimpleNamespace(batch={'old_log_probs': p, 'ref_log_prob': torch.zeros_like(p), 'responses': torch.zeros_like(p, dtype=torch.long),
                                      'response_mask': mask}, non_tensor_batch={'uid': ['a', 'a']})
        reward = torch.tensor([[0., 0., 1.], [0., 0., 0.]])
        cfg = dict(eta=100., adv='orm', step_split='none', reference_regularizer='tolerance',
                   reference_epsilon=.2)
        metrics = {}
        adjusted = apply_prm_reward_adjustment(reward, batch, None,
                                              {'norm_adv_by_std_in_grpo': True}, cfg, 2, metrics)
        group_reward = reward.sum(-1)
        orm = ((group_reward-group_reward.mean())/(group_reward.std()+1e-6)).unsqueeze(-1)
        expected = orm * mask - compute_tolerance_future_cost(p, torch.zeros_like(p), mask) / 100.
        torch.testing.assert_close(adjusted, expected)
        self.assertEqual(metrics['reward/verifier_accuracy'], .5)
        self.assertAlmostEqual(sum(metrics['reference/'+k] for k in
                                   ('within_band_fraction', 'above_band_fraction', 'below_band_fraction')), 1., places=6)


if __name__ == '__main__':
    unittest.main()
