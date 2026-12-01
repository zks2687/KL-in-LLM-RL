"""FRPO local-placement ablations; k1-compatible tolerance and local IS loss.

Rollout-time credit is detached. The differentiable local loss uses rho*g(z),
with gradients through both the current-policy log-ratio and importance ratio.
epsilon=0 follows the original k1 algebra exactly, without a k3 replacement.
"""
import math
import torch


def _band(z, epsilon):
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0 <= epsilon < 1:
        raise ValueError("FRPO reference epsilon must satisfy 0 <= epsilon < 1")
    if epsilon == 0:
        return torch.zeros_like(z), z
    anchor = z.clamp(math.log1p(-epsilon), math.log1p(epsilon))
    return anchor, z - anchor


def effective_epsilon(regularizer, epsilon):
    if regularizer == "original":
        return 0.0
    if regularizer == "tolerance_k1":
        _band(torch.zeros(()), epsilon)
        return float(epsilon)
    raise ValueError(f"Unsupported split-local FRPO regularizer: {regularizer}")


def _finite(value, label):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Non-finite {label}; refusing silent regularizer clipping")
    return value


def _valid_inputs(logp, reference, mask, old=None):
    if logp.ndim != 2 or logp.shape[-1] == 0 or not (logp.shape == reference.shape == mask.shape):
        raise ValueError("Expected matching nonempty [batch, response_length] tensors")
    if old is not None and old.shape != logp.shape:
        raise ValueError("Old-policy log-probability shape mismatch")
    return mask.bool()


def reference_terms(z, epsilon=0.0):
    """Return g_epsilon(z) and f-u*f' = 1+d_epsilon(z).

    g = exp(-d)+d-1 + 1-exp(-z). The second pair is the fixed zero-mean
    control-variate convention of reverse-k1. Individual estimates can be signed.
    """
    anchor, excess = _band(z, epsilon)
    if epsilon == 0:
        return z, z + 1.0
    signal = excess + torch.exp(-z) * torch.expm1(anchor)
    return _finite(signal, "tolerant k1 signal"), excess + 1.0


@torch.no_grad()
def compute_frpo_reference_cost(old_log_probs, ref_log_probs, response_mask,
                                local_placement="loss", epsilon=0.0):
    if local_placement not in ("advantage", "loss"):
        raise ValueError(f"Invalid FRPO local placement: {local_placement}")
    valid = _valid_inputs(old_log_probs, ref_log_probs, response_mask)
    z = torch.where(valid, old_log_probs.float() - ref_log_probs.float(), 0.0)
    _finite(z, "valid rollout/reference log-ratio")
    signal, boundary = reference_terms(z, epsilon)
    signal = torch.where(valid, signal, 0.0)
    # Preserve original FRPO's reduction order; strictly excludes current token.
    future = signal.sum(-1, keepdim=True) - signal.cumsum(-1)
    cost = future + boundary if local_placement == "advantage" else future
    return _finite(torch.where(valid, cost, 0.0), "FRPO future cost").detach()


def local_kl_loss_matrix(log_probs, old_log_probs, ref_log_probs, response_mask,
                         epsilon=0.0):
    valid = _valid_inputs(log_probs, ref_log_probs, response_mask, old_log_probs)
    current = torch.where(valid, log_probs.float(), 0.0)
    old = torch.where(valid, old_log_probs.detach().float(), 0.0)
    ref = torch.where(valid, ref_log_probs.detach().float(), 0.0)
    _finite(current, "valid current-policy log-probabilities")
    _finite(old, "valid old-policy log-probabilities")
    _finite(ref, "valid reference log-probabilities")
    z = current - ref
    rho = torch.exp(current - old)  # Do not detach the current-policy ratio.
    anchor, excess = _band(z, epsilon)
    if epsilon == 0:
        loss = rho * z
    else:
        # Stable algebra for rho*g(z); avoids exp(-z) followed by multiplication.
        loss = rho * excess + torch.exp(ref - old) * torch.expm1(anchor)
    return _finite(torch.where(valid, loss, 0.0), "importance-weighted local KL loss")


def validate_frpo_local_config(config):
    prm = config.get("prm", {})
    placement = prm.get("local_placement", "advantage")
    if placement not in ("advantage", "loss"):
        raise ValueError("prm.local_placement must be advantage or loss")
    regularizer = prm.get("reference_regularizer", "original")
    if placement == "advantage" and regularizer != "tolerance_k1":
        return  # Preserve every historical method's path and defaults.
    actor = config.actor_rollout_ref.actor
    eta = float(prm.get("eta", 0))
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("Split-local FRPO requires positive finite prm.eta")
    epsilon = effective_epsilon(regularizer, prm.get("reference_epsilon", 0))
    if config.algorithm.adv_estimator != "prm" or prm.get("adv") != "orm":
        raise ValueError("Split-local FRPO requires the existing PRM/ORM outcome path")
    if prm.get("kl_estimator") != "reverse_k1":
        raise ValueError("This controlled ablation requires reverse_k1")
    if prm.get("length_normalize", False) or prm.get("k3_future_baseline", False):
        raise ValueError("Do not change future normalization or add a k3 baseline")
    if prm.get("step_split", "none") != "none":
        raise ValueError("Split-local FRPO requires dense token credit")
    if not all(float(prm.get(key, float("inf"))) == float("inf") for key in ("clip_low", "clip_high")):
        raise ValueError("Controlled ablation requires unclipped FRPO credit")
    if config.get("ktg", {}).get("enabled", False) or config.algorithm.use_kl_in_reward or actor.use_kl_loss:
        raise ValueError("Do not combine split-local FRPO with KTG, KL-reward or native KL-loss")
    mirror = actor.policy_loss
    if mirror.loss_mode != "vanilla":
        raise ValueError("Split-local FRPO uses the existing vanilla PPO actor")
    if (mirror.frpo_local_placement != placement or float(mirror.frpo_eta) != eta
            or mirror.frpo_reference_regularizer != regularizer
            or effective_epsilon(mirror.frpo_reference_regularizer, mirror.frpo_reference_epsilon) != epsilon):
        raise ValueError("Trainer and actor FRPO settings disagree; use configuration interpolation")
