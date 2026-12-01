"""KL-to-Go: detached strict-future k3 credit, plus the actor's local KL loss.

Implements paper_en.pdf Eqs. (18)-(24) and Algorithm 1. The ordinary GRPO
advantage and differentiable local KL remain owned by their existing code paths.
"""
import math
import torch


def validate_ktg_config(config):
    ktg = config.get("ktg", {})
    if not ktg.get("enabled", False):
        return
    beta = float(ktg.get("beta", 4.5))
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("ktg.beta must be finite and non-negative")
    if config.algorithm.adv_estimator != "grpo":
        raise ValueError("KTG requires ordinary GRPO outcome advantages")
    if config.algorithm.use_kl_in_reward:
        raise ValueError("KTG must not combine with KL-in-reward")
    actor = config.actor_rollout_ref.actor
    local_coefficient = float(actor.kl_loss_coef)
    if not actor.use_kl_loss or not math.isfinite(local_coefficient) or local_coefficient <= 0:
        raise ValueError("KTG requires a positive differentiable local KL loss")
    if actor.kl_loss_type not in ("k3", "low_var_kl", "reverse_k3"):
        raise ValueError("KTG local KL must use the ordinary reverse-k3 estimator")
    if actor.policy_loss.loss_mode != "vanilla":
        raise ValueError("KTG requires the ordinary PPO actor, not an additional FRPO correction")


@torch.no_grad()
def compute_ktg_advantages(advantages, old_log_probs, ref_log_probs, response_mask, beta=4.5):
    """Return (detached adjusted advantage, normalized future cost, k3 cost).

    Costs use pi_ref/pi_old; the strict suffix excludes the current token and
    is divided by full effective response length, not remaining suffix length.
    Mask before exponentiation so invalid padded log-probabilities are harmless.
    """
    if not math.isfinite(float(beta)) or beta < 0:
        raise ValueError("KTG beta must be finite and non-negative")
    if not (advantages.shape == old_log_probs.shape == ref_log_probs.shape == response_mask.shape):
        raise ValueError("KTG tensors must have matching [batch, response_length] shapes")
    if advantages.ndim != 2 or advantages.shape[-1] == 0:
        raise ValueError("KTG expects a non-empty response dimension")
    mask = response_mask.bool()
    log_ratio = torch.where(mask, ref_log_probs.float()-old_log_probs.float(), 0.0)
    if not torch.isfinite(log_ratio).all():
        raise FloatingPointError("Non-finite valid KTG log-ratio")
    cost = (torch.expm1(log_ratio)-log_ratio).clamp_min(0)
    if not torch.isfinite(cost).all():
        raise FloatingPointError("Non-finite KTG k3 cost; refusing silent exponential clipping")
    suffix = cost.flip(-1).cumsum(-1).flip(-1)
    # Shift the suffix rather than subtracting nearly equal floating-point sums.
    future = torch.cat((suffix[:, 1:], torch.zeros_like(suffix[:, :1])), dim=-1)
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    normalized = torch.where(mask, future/lengths, 0.0)
    adjusted = torch.where(mask, advantages.float()-float(beta)*normalized, 0.0)
    if not torch.isfinite(adjusted).all():
        raise FloatingPointError("Non-finite KTG advantage")
    return adjusted.detach(), normalized.detach(), cost.detach()
