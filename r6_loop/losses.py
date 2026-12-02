"""Training objectives, regularizers, activation jitter, and Stage-2 GSPO RLVR loss."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from r6_loop.model import rms


def deep_supervision_loss(
    pass_logits: Sequence[torch.Tensor],
    targets: torch.Tensor,
    *,
    weights: Sequence[float] | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Progressive multi-pass deep supervision loss.

    Default schedule:
    - ``T=2`` (1 adapted pass): ``[1.0]`` -> ``1.0 * L(s_1)``
    - ``T=3`` (2 adapted passes): ``[0.25, 0.75]`` -> ``0.25 * L(s_1) + 0.75 * L(s_2)``
    - ``T>3``: normalized geometric progression ``2^i`` emphasizing the final pass.
    """
    n = len(pass_logits)
    if n == 0:
        raise ValueError("pass_logits must be non-empty")

    if weights is None:
        if n == 1:
            w = [1.0]
        elif n == 2:
            w = [0.25, 0.75]
        else:
            raw = [float(2**i) for i in range(n)]
            s = sum(raw)
            w = [x / s for x in raw]
    else:
        if len(weights) != n:
            raise ValueError(
                f"weights length {len(weights)} != pass_logits length {n}"
            )
        w = [float(x) for x in weights]

    flat_targets = targets.reshape(-1)
    total: torch.Tensor | None = None
    for weight, logits in zip(w, pass_logits):
        if weight == 0.0:
            continue
        ce = F.cross_entropy(
            logits.to(torch.float32).reshape(-1, logits.shape[-1]),
            flat_targets,
            ignore_index=ignore_index,
        )
        term = ce * weight
        total = term if total is None else total + term
    assert total is not None
    return total


def difficulty_weighted_ce_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    teacher_nll: torch.Tensor,
    *,
    gamma: float = 0.75,
    max_nll: float = 4.0,
    mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Difficulty-weighted cross-entropy emphasizing Pass-0 teacher mistakes.

    Weights each supervised token by
    ``w(t) = 1 + gamma * clip(teacher_nll(t), 0, max_nll)``,
    normalized so the mean weight over active tokens equals ``1.0``.
    """
    nll = F.cross_entropy(
        student_logits.to(torch.float32).reshape(-1, student_logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape(targets.shape)

    active = targets != ignore_index
    if mask is not None:
        active = active & (mask.to(torch.float32) > 0.5)

    if not active.any():
        return (nll * 0.0).sum()

    clipped_teacher = teacher_nll.detach().to(torch.float32).clamp(0.0, float(max_nll))
    raw_w = 1.0 + float(gamma) * clipped_teacher
    mean_w = raw_w[active].mean().clamp(min=1e-8)
    norm_w = raw_w / mean_w
    return (nll[active] * norm_w[active]).mean()


def halt_probe_loss(
    halt_logits: torch.Tensor,
    nll_pass0: torch.Tensor,
    nll_final: torch.Tensor,
    *,
    target_loop_frac: float = 0.35,
    min_gain: float = 0.05,
    adaptive_quantile: bool = True,
    mask: torch.Tensor | None = None,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Train ``HaltProbe`` via BCE against oracle looping utility labels.

    Oracle utility label: ``1[(nll_pass0 - nll_final) > threshold]`` where
    ``nll_pass0`` and ``nll_final`` are strictly detached so zero gradient flows
    into ``s_0`` or the LM backbone. When ``adaptive_quantile=True``, uses
    ``max(min_gain, quantile(gain, 1 - target_loop_frac))`` over active tokens.
    """
    logits_f = halt_logits.to(torch.float32)
    gain = (nll_pass0.detach() - nll_final.detach()).to(torch.float32)

    if mask is not None:
        active = mask.to(torch.float32) > 0.5
    else:
        active = torch.ones_like(logits_f, dtype=torch.bool)

    if not active.any():
        zero_loss = (logits_f * 0.0).sum()
        if not return_stats:
            return zero_loss
        return zero_loss, {"threshold": float(min_gain), "positive_frac": 0.0}

    active_gain = gain[active]
    if adaptive_quantile and active_gain.numel() > 1:
        q = min(max(1.0 - float(target_loop_frac), 0.0), 1.0)
        q_thresh = float(torch.quantile(active_gain, q).item())
        threshold = max(float(min_gain), q_thresh)
    else:
        threshold = float(min_gain)

    oracle = (gain > threshold).to(torch.float32)
    bce = F.binary_cross_entropy_with_logits(
        logits_f[active], oracle[active], reduction="mean"
    )
    if not return_stats:
        return bce
    with torch.no_grad():
        pos_frac = float(oracle[active].mean().item())
        mean_prob = float(torch.sigmoid(logits_f[active]).mean().item())
    return bce, {
        "threshold": threshold,
        "positive_frac": pos_frac,
        "mean_pred_prob": mean_prob,
    }


def selective_entropy_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    entropy_threshold: float = 1.0,
    entropy_temp: float = 0.5,
    low_entropy_weight: float = 1.0,
    high_entropy_weight: float = 0.1,
    temperature: float = 1.0,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Selective entropy-weighted KL anchor to the free ``T=1`` teacher.

    Applies stronger KL weight (~``low_entropy_weight=1.0``) on confident,
    low-entropy easy tokens while relaxing to ``high_entropy_weight=0.1`` (0.1x)
    on high-entropy reasoning pivot tokens.
    """
    inv_t = 1.0 / float(temperature)
    t_logp = F.log_softmax(teacher_logits.detach().to(torch.float32) * inv_t, dim=-1)
    t_prob = torch.exp(t_logp)
    s_logp = F.log_softmax(student_logits.to(torch.float32) * inv_t, dim=-1)

    # Teacher Shannon entropy H_t = -sum p log p
    entropy = -(t_prob * t_logp).sum(dim=-1)
    pivot_gate = torch.sigmoid(
        (entropy - float(entropy_threshold)) / max(float(entropy_temp), 1e-6)
    )
    token_weight = float(low_entropy_weight) - (
        float(low_entropy_weight) - float(high_entropy_weight)
    ) * pivot_gate

    # Forward KL(p_teacher || p_student) per token, scaled by T^2
    kl_per_tok = (t_prob * (t_logp - s_logp)).sum(dim=-1) * (float(temperature) ** 2)
    weighted_kl = token_weight * kl_per_tok

    if mask is not None:
        m = mask.to(torch.float32)
        denom = m.sum().clamp(min=1.0)
        loss = (weighted_kl * m).sum() / denom
    else:
        m = torch.ones_like(weighted_kl)
        denom = m.sum().clamp(min=1.0)
        loss = weighted_kl.mean()

    if not return_stats:
        return loss

    with torch.no_grad():
        low_mask = (entropy < float(entropy_threshold)) & (m > 0.5)
        high_mask = (entropy >= float(entropy_threshold)) & (m > 0.5)
        stats = {
            "mean_entropy": float((entropy * m).sum().item() / denom.item()),
            "mean_kl_weight": float((token_weight * m).sum().item() / denom.item()),
            "low_entropy_mean_weight": (
                float(token_weight[low_mask].mean().item())
                if low_mask.any()
                else float(low_entropy_weight)
            ),
            "high_entropy_mean_weight": (
                float(token_weight[high_mask].mean().item())
                if high_mask.any()
                else float(high_entropy_weight)
            ),
            "raw_kl": float((kl_per_tok * m).sum().item() / denom.item()),
        }
    return loss, stats


def stopping_guard_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    stop_token_ids: Sequence[int],
    *,
    targets: torch.Tensor | None = None,
    ignore_index: int = -100,
    premature_margin: float = 1.15,
    understop_weight: float = 0.25,
) -> torch.Tensor:
    """One-sided ``</think>`` / ``<eos>`` stopping guard against premature termination."""
    if not stop_token_ids:
        raise ValueError("stop_token_ids must be non-empty")
    stop_idx = torch.tensor(
        list(stop_token_ids), dtype=torch.long, device=student_logits.device
    )
    s_prob = F.softmax(student_logits.to(torch.float32), dim=-1)
    t_prob = F.softmax(teacher_logits.detach().to(torch.float32), dim=-1)

    p_s_stop = s_prob.index_select(-1, stop_idx).sum(dim=-1)
    p_t_stop = t_prob.index_select(-1, stop_idx).sum(dim=-1)

    if targets is None:
        premature = F.relu(p_s_stop - float(premature_margin) * p_t_stop).pow(2)
        return premature.mean()

    valid = targets != ignore_index
    is_stop_target = torch.zeros_like(valid)
    for sid in stop_token_ids:
        is_stop_target = is_stop_target | (targets == sid)
    non_stop_valid = valid & (~is_stop_target)
    stop_valid = valid & is_stop_target

    loss = student_logits.new_zeros((), dtype=torch.float32)
    if non_stop_valid.any():
        premature = F.relu(p_s_stop - float(premature_margin) * p_t_stop).pow(2)
        loss = loss + premature[non_stop_valid].mean()
    if stop_valid.any() and understop_weight > 0.0:
        understop = F.relu(p_t_stop - p_s_stop).pow(2)
        loss = loss + float(understop_weight) * understop[stop_valid].mean()
    return loss


@torch.no_grad()
def length_calibration_metrics(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    stop_token_ids: Sequence[int],
    *,
    mask: torch.Tensor | None = None,
    premature_margin: float = 1.15,
) -> dict[str, float]:
    """Diagnostics comparing student vs ``T=1`` teacher stop probability & expected length."""
    stop_idx = torch.tensor(
        list(stop_token_ids), dtype=torch.long, device=student_logits.device
    )
    p_s = (
        F.softmax(student_logits.to(torch.float32), dim=-1)
        .index_select(-1, stop_idx)
        .sum(dim=-1)
    )
    p_t = (
        F.softmax(teacher_logits.to(torch.float32), dim=-1)
        .index_select(-1, stop_idx)
        .sum(dim=-1)
    )
    if mask is not None:
        m = mask.to(torch.bool)
        p_s = p_s[m]
        p_t = p_t[m]
    mean_s = float(p_s.mean().item()) if p_s.numel() else 0.0
    mean_t = float(p_t.mean().item()) if p_t.numel() else 0.0
    eps = 1e-8
    premature_rate = (
        float((p_s > float(premature_margin) * p_t).to(torch.float32).mean().item())
        if p_s.numel()
        else 0.0
    )
    return {
        "student_mean_stop_prob": mean_s,
        "teacher_mean_stop_prob": mean_t,
        "stop_prob_ratio": mean_s / (mean_t + eps),
        "expected_length_ratio": mean_t / (mean_s + eps),
        "premature_stop_excess_rate": premature_rate,
    }


def routing_complementarity_loss(
    pass_router_logits: dict[int, dict[int, torch.Tensor]],
    *,
    temperature: float = 1.0,
    target_overlap: float = 0.25,
    load_balance_weight: float = 0.01,
) -> torch.Tensor:
    """Cross-pass routing diversity regularizer discouraging Pass-0/Pass-q expert collapse.

    Detaches Pass-0 routing distributions and penalizes cosine similarity above
    ``target_overlap`` for every adapted pass ``q >= 1`` across core layers, with
    an optional mild load-balance term preventing single-expert collapse.
    """
    if 0 not in pass_router_logits:
        raise ValueError("pass_router_logits must contain pass 0 as reference")
    p0_layers = pass_router_logits[0]
    inv_t = 1.0 / float(temperature)

    losses: list[torch.Tensor] = []
    for p_idx, layer_map in pass_router_logits.items():
        if p_idx == 0:
            continue
        for lid, q_logits in layer_map.items():
            if lid not in p0_layers:
                continue
            p0_probs = F.softmax(p0_layers[lid].detach().to(torch.float32) * inv_t, dim=-1)
            pq_probs = F.softmax(q_logits.to(torch.float32) * inv_t, dim=-1)

            dot = (p0_probs * pq_probs).sum(dim=-1)
            denom = (
                torch.linalg.vector_norm(p0_probs, dim=-1)
                * torch.linalg.vector_norm(pq_probs, dim=-1)
            ).clamp(min=1e-8)
            cos_sim = dot / denom
            div_term = F.relu(cos_sim - float(target_overlap)).mean()

            if load_balance_weight > 0.0:
                num_experts = pq_probs.shape[-1]
                mean_load = pq_probs.reshape(-1, num_experts).mean(dim=0)
                lb_term = float(num_experts) * (mean_load * mean_load).sum()
                div_term = div_term + float(load_balance_weight) * lb_term
            losses.append(div_term)

    if not losses:
        sample = next(iter(p0_layers.values()))
        return sample.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


@torch.no_grad()
def compute_topk_expert_overlap(
    logits_a: torch.Tensor, logits_b: torch.Tensor, *, top_k: int = 8
) -> float:
    """Mean top-k expert overlap fraction in ``[0, 1]`` between two router logit tensors."""
    k = min(top_k, logits_a.shape[-1])
    top_a = torch.topk(logits_a, k=k, dim=-1).indices  # [..., k]
    top_b = torch.topk(logits_b, k=k, dim=-1).indices  # [..., k]
    matches = (top_a.unsqueeze(-1) == top_b.unsqueeze(-2)).any(dim=-1).to(torch.float32)
    return float(matches.mean().item())


def apply_activation_jitter(
    anchor_h: torch.Tensor,
    *,
    prob: float = 0.25,
    rel_std: float = 0.015,
    training: bool = True,
    force: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastic ``s_0`` activation jitter (1-2% relative noise on 25% of steps).

    Improves robustness across official MXFP4 and 1.75-bpw STQ prelude quantization.
    """
    if not training and not force:
        return anchor_h
    if not force:
        u = torch.rand((), generator=generator).item()
        if u >= float(prob):
            return anchor_h
    af = anchor_h.to(torch.float32)
    scale = rms(af) * float(rel_std)
    noise = torch.randn(
        af.shape, dtype=torch.float32, device=af.device, generator=generator
    )
    return (af + noise * scale).to(anchor_h.dtype)


def compute_gspo_shaped_advantages(
    outcome_rewards: torch.Tensor,
    *,
    t1_outcome_rewards: torch.Tensor | None = None,
    think_lengths: torch.Tensor | None = None,
    t1_think_lengths: torch.Tensor | None = None,
    pass_recovery_bonus: float = 0.5,
    compression_bonus: float = 0.15,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Group-normalized advantages with pass-recovery and ``<think>`` compression shaping.

    Input tensors have shape ``[G]`` (single group) or ``[B, G]`` (batch of groups).
    """
    r = outcome_rewards.to(torch.float32)
    if t1_outcome_rewards is not None:
        r_t1 = t1_outcome_rewards.to(torch.float32)
        recovery = F.relu(r - r_t1)
        r = r + float(pass_recovery_bonus) * recovery
    if think_lengths is not None and t1_think_lengths is not None:
        l_curr = think_lengths.to(torch.float32)
        l_ref = t1_think_lengths.to(torch.float32).clamp(min=1.0)
        rel_save = ((l_ref - l_curr) / l_ref).clamp(-1.0, 1.0)
        correct_mask = (outcome_rewards.to(torch.float32) > 0.0).to(torch.float32)
        r = r + float(compression_bonus) * correct_mask * rel_save

    mean = r.mean(dim=-1, keepdim=True)
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    return (r - mean) / (std + float(eps))


def gspo_sequence_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    ref_logprobs: torch.Tensor | None = None,
    eps_low: float = 3e-4,
    eps_high: float = 4e-4,
    kl_beta: float = 0.01,
    max_log_ratio: float = 10.0,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Stage-2 GSPO (arXiv:2507.18071) sequence-level clipped RLVR objective.

    Computes geometric-mean sequence-level importance ratios:
        ``s_i(theta) = exp( (1 / |y_i|) * sum_t (log pi_theta - log pi_old) )``
    which eliminates MoE token-level routing variance during RLVR fine-tuning.
    """
    m = mask.to(torch.float32)
    seq_len = m.sum(dim=-1).clamp(min=1.0)

    log_diff = (policy_logprobs.to(torch.float32) - old_logprobs.detach().to(torch.float32)) * m
    mean_log_ratio = (log_diff.sum(dim=-1) / seq_len).clamp(
        -float(max_log_ratio), float(max_log_ratio)
    )
    seq_ratio = torch.exp(mean_log_ratio)
    clipped_ratio = torch.clamp(seq_ratio, 1.0 - float(eps_low), 1.0 + float(eps_high))

    adv = advantages.detach().to(torch.float32)
    surr1 = seq_ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -torch.minimum(surr1, surr2).mean()

    kl_loss = policy_logprobs.new_zeros((), dtype=torch.float32)
    if ref_logprobs is not None and kl_beta > 0.0:
        ref_diff = (
            ref_logprobs.detach().to(torch.float32) - policy_logprobs.to(torch.float32)
        ).clamp(-float(max_log_ratio), float(max_log_ratio))
        k3 = torch.exp(ref_diff) - ref_diff - 1.0
        kl_seq = (k3 * m).sum(dim=-1) / seq_len
        kl_loss = kl_seq.mean()
        total_loss = pg_loss + float(kl_beta) * kl_loss
    else:
        total_loss = pg_loss

    if not return_stats:
        return total_loss

    with torch.no_grad():
        clipped_frac = float(
            (
                (seq_ratio < 1.0 - float(eps_low))
                | (seq_ratio > 1.0 + float(eps_high))
            )
            .to(torch.float32)
            .mean()
            .item()
        )
        stats = {
            "pg_loss": float(pg_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "mean_seq_ratio": float(seq_ratio.mean().item()),
            "clipped_frac": clipped_frac,
        }
    return total_loss, stats


def redi_critical_token_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    is_positive: torch.Tensor,
    critical_mask: torch.Tensor,
    *,
    neg_alpha: float = 0.15,
    pos_weight: float = 1.0,
    max_neg_nll: float = 10.0,
    ignore_index: int = -100,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """REDI reference-free asymmetric REINFORCE loss masked to critical error spans.

    - Positive traces (``is_positive == 1``): standard causal LM CE over valid tokens.
    - Negative traces (``is_positive == 0``): asymmetric negative REINFORCE pushing
      down ``log p(y_t)`` strictly on ``critical_mask`` tokens (with bounded NLL cap
      ``max_neg_nll``). Non-critical tokens in negative traces receive exact zero grad.
    """
    nll = F.cross_entropy(
        student_logits.to(torch.float32).reshape(-1, student_logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).reshape(targets.shape)

    valid = targets != ignore_index
    pos_b = is_positive.to(device=targets.device, dtype=torch.bool)
    while pos_b.ndim < targets.ndim:
        pos_b = pos_b.unsqueeze(-1)
    crit = critical_mask.to(device=targets.device, dtype=torch.float32) > 0.5

    pos_mask = valid & pos_b
    neg_mask = valid & (~pos_b) & crit

    pos_loss = (
        nll[pos_mask].mean()
        if pos_mask.any()
        else (nll * 0.0).sum()
    )
    if neg_mask.any():
        # Minimize log p(y_t) = -nll, capped at -max_neg_nll to prevent -inf blowup
        capped_logp = (-nll[neg_mask]).clamp(min=-float(max_neg_nll))
        neg_loss = capped_logp.mean()
    else:
        neg_loss = (nll * 0.0).sum()

    total = float(pos_weight) * pos_loss + float(neg_alpha) * neg_loss
    if not return_stats:
        return total
    return total, {
        "pos_loss": float(pos_loss.item()),
        "neg_loss": float(neg_loss.item()),
        "pos_tokens": float(pos_mask.sum().item()),
        "neg_critical_tokens": float(neg_mask.sum().item()),
    }


def opdvr_cross_loop_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    margin: float = 0.0,
    temperature: float = 1.0,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """OPDVR ReLU-gated per-token reverse-KL against sparse top-K teacher logprobs."""
    inv_t = 1.0 / float(temperature)
    s_logp_full = F.log_softmax(student_logits.to(torch.float32) * inv_t, dim=-1)
    idx = teacher_topk_ids.to(device=student_logits.device, dtype=torch.long)
    s_topk = s_logp_full.gather(-1, idx)
    t_topk = teacher_topk_logprobs.detach().to(
        device=student_logits.device, dtype=torch.float32
    ) * inv_t

    log_qs = F.log_softmax(s_topk, dim=-1)
    qs = torch.exp(log_qs)
    log_qt = F.log_softmax(t_topk, dim=-1)

    rkl = (qs * (log_qs - log_qt)).sum(dim=-1) * (float(temperature) ** 2)
    gated = F.relu(rkl - float(margin))

    if mask is not None:
        m = mask.to(device=student_logits.device, dtype=torch.float32)
        denom = m.sum().clamp(min=1.0)
        loss = (gated * m).sum() / denom
    else:
        m = torch.ones_like(gated)
        denom = m.sum().clamp(min=1.0)
        loss = gated.mean()

    if not return_stats:
        return loss
    with torch.no_grad():
        active_frac = float(((rkl > float(margin)) & (m > 0.5)).to(torch.float32).sum().item() / denom.item())
        mean_rkl = float((rkl * m).sum().item() / denom.item())
    return loss, {"mean_rkl": mean_rkl, "active_frac": active_frac}


def rltt_sapo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    rewards_t2: torch.Tensor,
    rewards_t1_mean: torch.Tensor,
    mask: torch.Tensor,
    *,
    pass_logprobs: Sequence[torch.Tensor] | None = None,
    is_off_policy: torch.Tensor | None = None,
    tau_pos: float = 1.0,
    tau_neg: float = 1.05,
    luffy_beta: float = 0.1,
    ref_logprobs: torch.Tensor | None = None,
    kl_beta: float = 0.01,
    max_log_ratio: float = 10.0,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """RLTT + SAPO + Dr.GRPO + LUFFY counterfactual recurrent-depth RL loss.

    - Counterfactual depth advantage: ``R(T=2) - R_bar(T=1)`` with Dr.GRPO
      mean-centering (no std division bias).
    - Trajectory-level credit across passes when ``pass_logprobs`` is provided.
    - SAPO asymmetric smooth sigmoid gate (``tau_pos=1.0``, ``tau_neg=1.05``):
      ``(4 / tau) * sigmoid(tau * (r - 1)) * A`` (exact unit slope at ``r = 1``).
    - LUFFY off-policy reshaping ``p_theta / (p_theta + beta)`` on off-policy rows.
    """
    m = mask.to(torch.float32)
    denom = m.sum().clamp(min=1.0)

    # Trajectory-level credit across passes
    if pass_logprobs is not None and len(pass_logprobs) > 0:
        n_p = len(pass_logprobs)
        if n_p == 1:
            w_p = [1.0]
        elif n_p == 2:
            w_p = [0.25, 0.75]
        else:
            raw = [float(2**i) for i in range(n_p)]
            s = sum(raw)
            w_p = [x / s for x in raw]
        eff_lp = sum(w * lp.to(torch.float32) for w, lp in zip(w_p, pass_logprobs))
    else:
        eff_lp = policy_logprobs.to(torch.float32)

    # Counterfactual depth advantage + Dr.GRPO normalization (mean-only, no std div)
    raw_adv = rewards_t2.detach().to(torch.float32) - rewards_t1_mean.detach().to(
        torch.float32
    )
    adv = raw_adv - raw_adv.mean() if raw_adv.numel() > 1 else raw_adv
    adv_tok = adv
    while adv_tok.ndim < eff_lp.ndim:
        adv_tok = adv_tok.unsqueeze(-1)

    log_diff = (eff_lp - old_logprobs.detach().to(torch.float32)).clamp(
        -float(max_log_ratio), float(max_log_ratio)
    )
    r_on = torch.exp(log_diff)

    if is_off_policy is not None:
        off_b = is_off_policy.to(device=eff_lp.device, dtype=torch.bool)
        while off_b.ndim < eff_lp.ndim:
            off_b = off_b.unsqueeze(-1)
        p_theta = torch.exp(eff_lp.clamp(min=-20.0, max=0.0))
        r_off = p_theta / (p_theta + float(luffy_beta))
        ratio = torch.where(off_b, r_off, r_on)
    else:
        ratio = r_on

    tau = torch.where(
        adv_tok >= 0.0,
        eff_lp.new_full((), float(tau_pos)),
        eff_lp.new_full((), float(tau_neg)),
    )
    sapo_surr = (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_tok
    pg_loss = -(sapo_surr * m).sum() / denom

    kl_loss = eff_lp.new_zeros((), dtype=torch.float32)
    if ref_logprobs is not None and kl_beta > 0.0:
        ref_diff = (
            ref_logprobs.detach().to(torch.float32) - eff_lp
        ).clamp(-float(max_log_ratio), float(max_log_ratio))
        k3 = torch.exp(ref_diff) - ref_diff - 1.0
        kl_loss = (k3 * m).sum() / denom
        total_loss = pg_loss + float(kl_beta) * kl_loss
    else:
        total_loss = pg_loss

    if not return_stats:
        return total_loss
    with torch.no_grad():
        mean_ratio = float((ratio * m).sum().item() / denom.item())
        mean_adv = float(raw_adv.mean().item())
    return total_loss, {
        "pg_loss": float(pg_loss.item()),
        "kl_loss": float(kl_loss.item()),
        "mean_ratio": mean_ratio,
        "mean_raw_adv": mean_adv,
    }


def rld_update_norm_loss(
    pass_states: Sequence[torch.Tensor],
    *,
    floor: float = 0.05,
    ceiling: float = 0.60,
    eps: float = 1e-6,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Recurrent-Loop Dynamics soft floor+ceiling on ``||s_p - s_{p-1}|| / ||s_{p-1}||``."""
    if len(pass_states) < 2:
        raise ValueError("rld_update_norm_loss requires at least 2 pass states")

    losses: list[torch.Tensor] = []
    mean_rhos: list[float] = []
    for p in range(1, len(pass_states)):
        prev = pass_states[p - 1].to(torch.float32)
        curr = pass_states[p].to(torch.float32)
        diff_flat = (curr - prev).reshape(*curr.shape[:-2], -1)
        prev_flat = prev.reshape(*prev.shape[:-2], -1)
        rho = torch.linalg.vector_norm(diff_flat, dim=-1) / (
            torch.linalg.vector_norm(prev_flat, dim=-1) + float(eps)
        )
        pen = F.relu(float(floor) - rho).pow(2) + F.relu(rho - float(ceiling)).pow(2)
        losses.append(pen.mean())
        mean_rhos.append(float(rho.detach().mean().item()))

    total = torch.stack(losses).mean()
    if not return_stats:
        return total
    return total, {
        "mean_rel_update": sum(mean_rhos) / len(mean_rhos),
        "per_pass_rel_update": mean_rhos,
    }
