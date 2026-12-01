"""Single catalog for algorithm switches; shared hardware settings live in the launcher."""
import argparse
import os

METHODS = ('ktg', 'grpo_no_kl', 'grpo_kl_loss', 'grpo_kl_reward', 'frpo', 'frpo_tolerance',
           'frpo_local_loss', 'frpo_local_loss_tolerance')


def method_overrides(method, local_kl=.01, reward_kl=.01, ktg_beta=4.5):
    if method not in METHODS:
        raise ValueError(f'Unknown method {method!r}; choices: {METHODS}')
    args = dict(
        **{'algorithm.adv_estimator':'grpo', 'algorithm.use_kl_in_reward':'False',
           'actor_rollout_ref.actor.use_kl_loss':'False',
           'actor_rollout_ref.actor.kl_loss_coef':str(local_kl),
           'actor_rollout_ref.actor.kl_loss_type':'k3',
           'actor_rollout_ref.actor.correct_reverseKL_is':'False',
           'actor_rollout_ref.actor.policy_loss.loss_mode':'vanilla',
           'prm.eta':'0', 'ktg.enabled':'False', 'ktg.beta':str(ktg_beta)})
    if method in ('ktg', 'grpo_kl_loss'):
        args['actor_rollout_ref.actor.use_kl_loss'] = 'True'
    if method == 'ktg':
        args['ktg.enabled'] = 'True'
    if method == 'grpo_kl_reward':
        args.update({'algorithm.use_kl_in_reward':'True', 'algorithm.kl_penalty':'kl',
                     'algorithm.kl_ctrl.type':'fixed', 'algorithm.kl_ctrl.kl_coef':str(reward_kl)})
    if method in ('frpo','frpo_tolerance','frpo_local_loss','frpo_local_loss_tolerance'):
        args.update({'algorithm.adv_estimator':'prm', 'prm.eta':'100',
            'prm.kl_estimator':'reverse_k1', 'prm.length_normalize':'False',
            'prm.k3_future_baseline':'False', 'prm.adv':'orm', 'prm.step_split':'none',
            'prm.reference_regularizer':'tolerance' if method.endswith('tolerance') else 'original',
            'prm.reference_epsilon':'0.2'})
    if method in ('frpo_local_loss','frpo_local_loss_tolerance'):
        args.update({'prm.local_placement':'loss',
            'prm.reference_regularizer':'tolerance_k1' if method.endswith('tolerance') else 'original',
            'prm.reference_epsilon':'0.2' if method.endswith('tolerance') else '0.0'})
    return [f'{key}={value}' for key,value in args.items()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=METHODS)
    args = parser.parse_args()
    print('\n'.join(method_overrides(args.method,
        local_kl=float(os.environ.get('LOCAL_KL_COEF','.01')),
        reward_kl=float(os.environ.get('REWARD_KL_COEF','.01')),
        ktg_beta=float(os.environ.get('KTG_BETA','4.5')))))
