"""PyTorch reference implementation of the R6 (sushi-dsv41-loop-v2) architecture.

Supports ``53m``, ``41m``, and ``12m`` presets with 100% backwards compatibility:
- ``sinkhorn_birkhoff``: differentiable log-space Sinkhorn-Knopp projection onto B_n.
- ``WorkspaceEntryV2`` / ``entry_apply_v2``: RLT convex sigmoid gate, optional
  SwiGLU projection (``a_up``), optional orthogonal residual injection
  (``entry_ortho_inj``), Birkhoff 4x4 stream mixing, learnable ``norm_s``/``norm_a``,
  ``pre_beta`` residual stream mix, horizon ``tau`` conditioning, zero-saddle
  ``B=0`` delta, and bitwise Gate-0 short-circuit.
- ``DepthWeightedLoRALayer`` / ``bora_lora_delta``: kernel-safe 5-site stem LoRA
  with optional BoRA block-diagonal mixing (``bora_blocks=4``, ``bora_sigma``) and
  HydraLoRA pass-split ``B_p`` on core layers, plus sparse-attention indexer LoRA.
- ``PassConditionedRouterAdapter``: per-pass core ``p{q}.router_bias``, coda
  ``router_bias``, and optional shared-A / pass-split-B core router LoRA.
- ``LoopSwiGLU``: Pass-1+ parallel SwiGLU side-branch on normalized ``ffn_in``.
- Per-pass ``q_temp`` (``[num_heads]``) & ``layerscale`` (``[2]``) on core layers.
- ``MHCStreamMixDelta``: per-layer mHC stream-mix deltas on ``L24..39``.
- ``IterAdaLN``: multiplicative RMSNorm modulation ``w = w_base * (1 + delta)``.
- ``HaltProbe``: joint linear halting probe on stream-mean ``s_0.mean(dim=-2)``.
- ``adaptive_loop_cd_hidden``: velocity / ``1 - p_halt`` adaptive LoopCD-Hidden
  with Pass-2 oscillation damping.
- ``R6LoopAdapter`` & ``SyntheticLoopBackbone``: complete trainable adapter and
  runnable scaled MoE + mHC transformer for fast CPU verification.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from r6_loop.config import ENTRY_EPS, R6Config


def rms(x: torch.Tensor, eps: float = ENTRY_EPS) -> torch.Tensor:
    """Per-token RMS along the last dimension in FP32."""
    xf = x.to(torch.float32)
    return torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def horizon_tau(pass_idx: int, depth: int) -> float:
    """Normalized recurrent-depth horizon scalar tau = p / max(1, depth - 1)."""
    return float(pass_idx) / float(max(1, depth - 1))


def sinkhorn_birkhoff(logits: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Project square logits onto the Birkhoff polytope B_n via log-space Sinkhorn."""
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError(
            f"sinkhorn_birkhoff expects a square 2D tensor, got {tuple(logits.shape)}"
        )
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    log_m = logits.to(torch.float32)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


def entry_apply_v2(
    anchor: torch.Tensor,
    s: torch.Tensor,
    anchor_pre: torch.Tensor,
    s_pre_curr: torch.Tensor,
    *,
    gs: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    h_loop: torch.Tensor,
    norm_s: torch.Tensor,
    norm_a: torch.Tensor,
    pre_beta: torch.Tensor,
    tau_gs_delta: torch.Tensor,
    tau: float,
    a_up: torch.Tensor | None = None,
    entry_swiglu: bool = False,
    entry_ortho_inj: bool = False,
    gs_bias: float = -3.0,
    sinkhorn_iters: int = 10,
    zero_short_circuit: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateless ``WorkspaceEntryV2`` forward matching ``sushi-dsv41-loop-v2``.

    - When ``entry_swiglu=True`` (requires ``a_up``):
      ``delta = (silu(pair @ a) * (pair @ a_up)) @ b``.
    - When ``entry_ortho_inj=True``:
      ``s_orth = s_mixed - (<s_mixed, af> / (<af, af> + eps)) * af`` and
      ``out = af + alpha * s_orth + delta``.
    - Otherwise: ``out = af + alpha * (s_mixed - af) + delta``.
    """
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim not in (3, 4):
        raise ValueError(
            f"expected 3D [T, hc, D] or 4D [B, T, hc, D], got {anchor.shape}"
        )
    if anchor_pre.shape != s_pre_curr.shape:
        raise ValueError(
            f"anchor_pre shape {anchor_pre.shape} != s_pre_curr shape {s_pre_curr.shape}"
        )
    if zero_short_circuit:
        return anchor, anchor_pre

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = rms(af)
    rms_sf = rms(sf)

    ns = (sf / rms_sf) * norm_s.to(torch.float32)
    na = (af / rms_af) * norm_a.to(torch.float32)

    s_hat = ns * (rms_af / rms(ns))

    h_mat = sinkhorn_birkhoff(h_loop, iters=sinkhorn_iters)
    if af.ndim == 3:
        s_mixed = torch.einsum("ij,tjd->tid", h_mat, s_hat)
    else:
        s_mixed = torch.einsum("ij,btjd->btid", h_mat, s_hat)

    pair = torch.cat((ns, na), dim=-1)
    if entry_swiglu:
        if a_up is None:
            raise ValueError("entry_swiglu=True requires a_up tensor")
        mid = F.silu(torch.matmul(pair, a.to(torch.float32))) * torch.matmul(
            pair, a_up.to(torch.float32)
        )
        delta = torch.matmul(mid, b.to(torch.float32))
    else:
        delta = torch.matmul(
            torch.matmul(pair, a.to(torch.float32)), b.to(torch.float32)
        )

    alpha = torch.sigmoid(
        gs.to(torch.float32)
        + float(gs_bias)
        + float(tau) * tau_gs_delta.to(torch.float32)
    )
    if entry_ortho_inj:
        dot = (s_mixed * af).sum(dim=-1, keepdim=True)
        denom = (af * af).sum(dim=-1, keepdim=True) + ENTRY_EPS
        s_orth = s_mixed - (dot / denom) * af
        out = af + alpha * s_orth + delta
    else:
        out = af + alpha * (s_mixed - af) + delta

    beta = torch.sigmoid(pre_beta.to(torch.float32))
    pre_in = (
        (1.0 - beta) * anchor_pre.to(torch.float32)
        + beta * s_pre_curr.to(torch.float32)
    )
    return out.to(anchor.dtype), pre_in.to(anchor_pre.dtype)


def adaptive_loop_cd_hidden(
    s_curr: torch.Tensor,
    s_ref: torch.Tensor,
    *,
    s_prev2: torch.Tensor | None = None,
    base_omega: float = 0.5,
    halt_prob: torch.Tensor | None = None,
    velocity_scale: float = 1.0,
    max_omega: float = 1.0,
    osc_damping: float = 0.5,
) -> torch.Tensor:
    """Adaptive LoopCD-Hidden with velocity / ``1 - p_halt`` scaling and Pass-2 damping.

    Supports ``[T, hc, D]`` and ``[B, T, hc, D]`` folded stream states.
    """
    if s_curr.shape != s_ref.shape:
        raise ValueError(f"s_curr shape {s_curr.shape} != s_ref shape {s_ref.shape}")
    if base_omega == 0.0:
        return s_curr

    mf = s_curr.to(torch.float32)
    rf = s_ref.to(torch.float32)
    diff = mf - rf

    # Per-token relative state velocity ||s_curr - s_ref|| / (||s_ref|| + eps)
    diff_flat = diff.reshape(*diff.shape[:-2], -1)
    ref_flat = rf.reshape(*rf.shape[:-2], -1)
    velocity = torch.linalg.vector_norm(diff_flat, dim=-1) / (
        torch.linalg.vector_norm(ref_flat, dim=-1) + ENTRY_EPS
    )
    vel_factor = torch.tanh(velocity * float(velocity_scale))
    omega = float(base_omega) * vel_factor

    if halt_prob is not None:
        hp = halt_prob.to(device=mf.device, dtype=torch.float32).clamp(0.0, 1.0)
        omega = omega * (1.0 - hp)

    # Pass-2 oscillation damping when state update reverses direction vs previous step
    if s_prev2 is not None and osc_damping > 0.0:
        prev_diff = rf - s_prev2.to(torch.float32)
        prev_flat = prev_diff.reshape(*prev_diff.shape[:-2], -1)
        cos = (diff_flat * prev_flat).sum(dim=-1) / (
            torch.linalg.vector_norm(diff_flat, dim=-1)
            * torch.linalg.vector_norm(prev_flat, dim=-1)
            + ENTRY_EPS
        )
        reversal = F.relu(-cos)
        omega = omega * (1.0 - float(osc_damping) * reversal).clamp(min=0.0)

    omega = omega.clamp(0.0, float(max_omega))
    while omega.ndim < mf.ndim:
        omega = omega.unsqueeze(-1)

    pushed = mf + omega * diff
    out = pushed * (rms(mf) / rms(pushed))
    return out.to(s_curr.dtype)


class WorkspaceEntryV2(nn.Module):
    """R6 ``WorkspaceEntryV2`` with RLT gate, optional SwiGLU & OrthoInj, and Birkhoff mixing."""

    def __init__(
        self,
        hidden: int,
        hc_mult: int = 4,
        entry_rank: int = 64,
        *,
        entry_swiglu: bool = True,
        entry_ortho_inj: bool = True,
        gs_bias: float = -3.0,
        pre_beta_init: float = -4.0,
        h_loop_diag_init: float = 4.0,
        sinkhorn_iters: int = 10,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.hc_mult = hc_mult
        self.entry_rank = entry_rank
        self.entry_swiglu = bool(entry_swiglu)
        self.entry_ortho_inj = bool(entry_ortho_inj)
        self.gs_bias = float(gs_bias)
        self.sinkhorn_iters = int(sinkhorn_iters)

        self.gs = nn.Parameter(torch.zeros((hc_mult, hidden), dtype=torch.float32))
        self.a = nn.Parameter(torch.empty((2 * hidden, entry_rank), dtype=torch.float32))
        if self.entry_swiglu:
            self.a_up: nn.Parameter | None = nn.Parameter(
                torch.empty((2 * hidden, entry_rank), dtype=torch.float32)
            )
        else:
            self.register_parameter("a_up", None)
        self.b = nn.Parameter(torch.zeros((entry_rank, hidden), dtype=torch.float32))
        self.h_loop = nn.Parameter(
            torch.eye(hc_mult, dtype=torch.float32) * float(h_loop_diag_init)
        )
        self.norm_s = nn.Parameter(torch.ones((hidden,), dtype=torch.float32))
        self.norm_a = nn.Parameter(torch.ones((hidden,), dtype=torch.float32))
        self.pre_beta = nn.Parameter(
            torch.full((hc_mult,), float(pre_beta_init), dtype=torch.float32)
        )
        self.tau_gs_delta = nn.Parameter(
            torch.zeros((hc_mult, hidden), dtype=torch.float32)
        )

        # Standard fan-in init N(0, 1/(2D)) for A/A_up; B=0 with NO gm -> zero saddle!
        std = math.sqrt(1.0 / float(2 * hidden))
        nn.init.normal_(self.a, mean=0.0, std=std)
        if self.a_up is not None:
            nn.init.normal_(self.a_up, mean=0.0, std=std)

    def birkhoff_matrix(self) -> torch.Tensor:
        return sinkhorn_birkhoff(self.h_loop, iters=self.sinkhorn_iters)

    def forward(
        self,
        anchor: torch.Tensor,
        s: torch.Tensor,
        anchor_pre: torch.Tensor,
        s_pre_curr: torch.Tensor,
        *,
        tau: float,
        zero: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return entry_apply_v2(
            anchor,
            s,
            anchor_pre,
            s_pre_curr,
            gs=self.gs,
            a=self.a,
            a_up=self.a_up,
            b=self.b,
            h_loop=self.h_loop,
            norm_s=self.norm_s,
            norm_a=self.norm_a,
            pre_beta=self.pre_beta,
            tau_gs_delta=self.tau_gs_delta,
            tau=tau,
            entry_swiglu=self.entry_swiglu,
            entry_ortho_inj=self.entry_ortho_inj,
            gs_bias=self.gs_bias,
            sinkhorn_iters=self.sinkhorn_iters,
            zero_short_circuit=zero,
        )


class HaltProbe(nn.Module):
    """Joint linear halting probe applied to stream-mean ``s_0.mean(dim=-2)``."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.proj_w = nn.Parameter(torch.zeros((hidden, 1), dtype=torch.float32))
        self.proj_b = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

    def forward(
        self, s_0: torch.Tensor, *, detach_input: bool = True
    ) -> torch.Tensor:
        if s_0.ndim not in (3, 4):
            raise ValueError(
                f"HaltProbe expects [T, hc, D] or [B, T, hc, D], got {tuple(s_0.shape)}"
            )
        sf = (s_0.detach() if detach_input else s_0).to(torch.float32)
        feat = sf.mean(dim=-2)
        return torch.matmul(feat, self.proj_w).squeeze(-1) + self.proj_b.reshape(-1)[0]


def bora_lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b_mat: torch.Tensor,
    sigma: torch.Tensor | None = None,
    *,
    bora_blocks: int = 1,
    scale: float | torch.Tensor = 2.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute LoRA or BoRA delta in FP32 and cast to ``out_dtype``.

    When ``bora_blocks > 1``:
        ``x`` ``[..., b, in//b]``, ``A`` ``[b, in//b, r]``, ``B`` ``[b, r, out//b]``,
        ``sigma`` ``[b, b, r]``:
        ``h = einsum('tju,juk->tjk', x, A)``
        ``z = einsum('ijk,tjk->tik', sigma, h)``
        ``y = einsum('tik,ikv->tiv', z, B).reshape(..., out)``
    """
    xf = x.to(torch.float32)
    af = a.to(torch.float32)
    bf = b_mat.to(torch.float32)
    if bora_blocks <= 1 or sigma is None:
        y = torch.matmul(torch.matmul(xf, af), bf)
    else:
        b = int(bora_blocks)
        in_f, r = af.shape
        out_f = bf.shape[1]
        lead = xf.shape[:-1]
        x_blk = xf.reshape(-1, b, in_f // b)
        a_blk = af.view(b, in_f // b, r)
        # B is stored as [r, out]; block i owns contiguous output slice [i*(out//b) : (i+1)*(out//b)]
        b_blk = bf.view(r, b, out_f // b).transpose(0, 1)
        h = torch.einsum("tju,juk->tjk", x_blk, a_blk)
        z = torch.einsum("ijk,tjk->tik", sigma.to(torch.float32), h)
        y = torch.einsum("tik,ikv->tiv", z, b_blk).reshape(*lead, out_f)
    y = y * scale
    return y.to(x.dtype if out_dtype is None else out_dtype)


class DepthWeightedLoRALayer(nn.Module):
    """FP32 LoRA/BoRA adapter pair with optional HydraLoRA pass-split ``B_p``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        bora_blocks: int = 1,
        pass_split_b: bool = False,
        passes: int = 3,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.bora_blocks = int(bora_blocks)
        self.pass_split_b = bool(pass_split_b)
        self.passes = int(passes)

        self.lora_a = nn.Parameter(
            torch.empty((self.in_features, self.rank), dtype=torch.float32)
        )
        nn.init.normal_(
            self.lora_a, mean=0.0, std=math.sqrt(1.0 / float(self.in_features))
        )

        def _init_sigma() -> torch.Tensor:
            return (
                torch.eye(self.bora_blocks, dtype=torch.float32)[:, :, None]
                .expand(self.bora_blocks, self.bora_blocks, self.rank)
                .clone()
            )

        if self.pass_split_b:
            self.register_parameter("lora_b", None)
            self.pass_lora_b: nn.ParameterDict | None = nn.ParameterDict(
                {
                    f"p{q}": nn.Parameter(
                        torch.zeros((self.rank, self.out_features), dtype=torch.float32)
                    )
                    for q in range(1, self.passes)
                }
            )
            self.register_parameter("bora_sigma", None)
            if self.bora_blocks > 1:
                self.pass_bora_sigma: nn.ParameterDict | None = nn.ParameterDict(
                    {
                        f"p{q}": nn.Parameter(_init_sigma())
                        for q in range(1, self.passes)
                    }
                )
            else:
                self.pass_bora_sigma = None
        else:
            self.lora_b: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.rank, self.out_features), dtype=torch.float32)
            )
            self.pass_lora_b = None
            if self.bora_blocks > 1:
                self.bora_sigma: nn.Parameter | None = nn.Parameter(_init_sigma())
            else:
                self.register_parameter("bora_sigma", None)
            self.pass_bora_sigma = None

    def _slot(self, pass_idx: int | None) -> str:
        slot = 1 if pass_idx is None else min(max(1, int(pass_idx)), self.passes - 1)
        return f"p{slot}"

    def b_for_pass(self, pass_idx: int | None = None) -> torch.Tensor:
        if self.pass_lora_b is not None:
            return self.pass_lora_b[self._slot(pass_idx)]
        assert self.lora_b is not None
        return self.lora_b

    def sigma_for_pass(self, pass_idx: int | None = None) -> torch.Tensor | None:
        if self.pass_bora_sigma is not None:
            return self.pass_bora_sigma[self._slot(pass_idx)]
        return self.bora_sigma

    def forward(
        self,
        x: torch.Tensor,
        *,
        pass_idx: int | None = None,
        scale: float | torch.Tensor = 2.0,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return bora_lora_delta(
            x,
            self.lora_a,
            self.b_for_pass(pass_idx),
            self.sigma_for_pass(pass_idx),
            bora_blocks=self.bora_blocks,
            scale=scale,
            out_dtype=out_dtype,
        )


class PassConditionedRouterAdapter(nn.Module):
    """Pass-conditioned MoE router bias + optional shared-A / pass-split-B router LoRA."""

    def __init__(
        self,
        hidden: int,
        num_experts: int,
        *,
        use_bias: bool = True,
        per_pass_bias: bool = False,
        passes: int = 3,
        use_lora: bool = True,
        lora_rank: int = 24,
        lora_scale: float = 1.0,
        pass_split_b: bool = False,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.num_experts = num_experts
        self.per_pass_bias = bool(per_pass_bias and use_bias)
        self.passes = int(passes)
        self.lora_scale = float(lora_scale)
        self.pass_split_b = bool(pass_split_b and use_lora and lora_rank > 0)

        if use_bias and per_pass_bias:
            self.register_parameter("router_bias", None)
            self.pass_router_biases: nn.ParameterDict | None = nn.ParameterDict(
                {
                    f"p{q}": nn.Parameter(
                        torch.zeros((num_experts,), dtype=torch.float32)
                    )
                    for q in range(1, self.passes)
                }
            )
        elif use_bias:
            self.router_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros((num_experts,), dtype=torch.float32)
            )
            self.pass_router_biases = None
        else:
            self.register_parameter("router_bias", None)
            self.pass_router_biases = None

        if use_lora and lora_rank > 0:
            self.lora_a: nn.Parameter | None = nn.Parameter(
                torch.empty((hidden, lora_rank), dtype=torch.float32)
            )
            nn.init.normal_(self.lora_a, mean=0.0, std=math.sqrt(1.0 / float(hidden)))
            if self.pass_split_b:
                self.register_parameter("lora_b", None)
                self.pass_lora_b: nn.ParameterDict | None = nn.ParameterDict(
                    {
                        f"p{q}": nn.Parameter(
                            torch.zeros((lora_rank, num_experts), dtype=torch.float32)
                        )
                        for q in range(1, self.passes)
                    }
                )
            else:
                self.lora_b: nn.Parameter | None = nn.Parameter(
                    torch.zeros((lora_rank, num_experts), dtype=torch.float32)
                )
                self.pass_lora_b = None
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)
            self.pass_lora_b = None

    def _slot(self, pass_idx: int | None) -> str:
        slot = 1 if pass_idx is None else min(max(1, int(pass_idx)), self.passes - 1)
        return f"p{slot}"

    def bias_for_pass(self, pass_idx: int | None) -> torch.Tensor | None:
        if self.pass_router_biases is not None:
            return self.pass_router_biases[self._slot(pass_idx)]
        return self.router_bias

    def lora_b_for_pass(self, pass_idx: int | None) -> torch.Tensor | None:
        if self.pass_lora_b is not None:
            return self.pass_lora_b[self._slot(pass_idx)]
        return self.lora_b

    def forward(
        self,
        x: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        pass_idx: int | None = None,
        active: bool = True,
        zero: bool = False,
    ) -> torch.Tensor:
        if not active or zero:
            return base_logits
        out = base_logits.to(torch.float32)
        bias = self.bias_for_pass(pass_idx)
        if bias is not None:
            out = out + bias
        b_mat = self.lora_b_for_pass(pass_idx)
        if self.lora_a is not None and b_mat is not None:
            delta = torch.matmul(torch.matmul(x.to(torch.float32), self.lora_a), b_mat)
            out = out + delta * self.lora_scale
        return out.to(base_logits.dtype)


class LoopSwiGLU(nn.Module):
    """Pass-1+ parallel SwiGLU side-branch on normalized ``ffn_in`` (core L24..35)."""

    def __init__(self, hidden: int, d_mid: int) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.d_mid = int(d_mid)
        std = math.sqrt(1.0 / float(self.hidden))
        self.w_gate = nn.Parameter(torch.empty((self.hidden, self.d_mid), dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty((self.hidden, self.d_mid), dtype=torch.float32))
        self.w_down = nn.Parameter(torch.zeros((self.d_mid, self.hidden), dtype=torch.float32))
        nn.init.normal_(self.w_gate, mean=0.0, std=std)
        nn.init.normal_(self.w_up, mean=0.0, std=std)

    def forward(
        self, x: torch.Tensor, *, active: bool = True, zero: bool = False
    ) -> torch.Tensor | None:
        if not active or zero:
            return None
        xf = x.to(torch.float32)
        mid = F.silu(torch.matmul(xf, self.w_gate)) * torch.matmul(xf, self.w_up)
        return torch.matmul(mid, self.w_down).to(x.dtype)


class MHCStreamMixDelta(nn.Module):
    """Per-layer mHC stream-mix deltas (54 params/layer for hc=4 -> 864 across L24..39)."""

    def __init__(self, mix_dim: int = 24) -> None:
        super().__init__()
        self.mix_dim = int(mix_dim)
        self.attn_base_delta = nn.Parameter(
            torch.zeros((self.mix_dim,), dtype=torch.float32)
        )
        self.attn_scale_delta = nn.Parameter(torch.zeros((3,), dtype=torch.float32))
        self.ffn_base_delta = nn.Parameter(
            torch.zeros((self.mix_dim,), dtype=torch.float32)
        )
        self.ffn_scale_delta = nn.Parameter(torch.zeros((3,), dtype=torch.float32))


class IterAdaLN(nn.Module):
    """Zero-initialized multiplicative RMSNorm modulation ``w = w_base * (1 + delta)``."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.delta_weight = nn.Parameter(torch.zeros((hidden,), dtype=torch.float32))

    def apply_rms_norm(
        self,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        eps: float = ENTRY_EPS,
        *,
        active: bool = True,
        zero: bool = False,
    ) -> torch.Tensor:
        xf = x.to(torch.float32)
        inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
        w = base_weight.to(torch.float32)
        if active and not zero:
            w = w * (1.0 + self.delta_weight)
        return (xf * inv_rms * w).to(x.dtype)


class LayerR6Adapter(nn.Module):
    """All R6 trainable adapter modules attached to a single decoder layer."""

    def __init__(self, cfg: R6Config, layer_id: int, *, is_core: bool) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.is_core = is_core
        self.rank = cfg.rank_for_layer(layer_id)
        self.base_lora_scale = float(cfg.lora_scale)
        self.passes = int(cfg.passes)

        self.loras = nn.ModuleDict()
        for site in cfg.targets:
            in_f, out_f = cfg.target_shapes(site)
            self.loras[site] = DepthWeightedLoRALayer(
                in_f,
                out_f,
                self.rank,
                bora_blocks=cfg.bora_blocks,
                pass_split_b=is_core and cfg.pass_split_b,
                passes=cfg.passes,
            )

        self.router = PassConditionedRouterAdapter(
            hidden=cfg.hidden,
            num_experts=cfg.num_routed_experts,
            use_bias=cfg.use_router_bias,
            per_pass_bias=is_core,
            passes=cfg.passes,
            use_lora=is_core and cfg.use_router_lora,
            lora_rank=cfg.router_lora_rank,
            lora_scale=cfg.router_lora_scale,
            pass_split_b=is_core and cfg.router_pass_split_b,
        )

        if cfg.use_iter_adaln:
            self.attn_norm: IterAdaLN | None = IterAdaLN(cfg.hidden)
            self.ffn_norm: IterAdaLN | None = IterAdaLN(cfg.hidden)
        else:
            self.attn_norm = None
            self.ffn_norm = None

        if cfg.use_mhc_deltas:
            self.mhc: MHCStreamMixDelta | None = MHCStreamMixDelta(cfg.mhc_mix_dim)
        else:
            self.mhc = None

        if is_core and cfg.has_indexer_lora(layer_id):
            self.indexer_lora: DepthWeightedLoRALayer | None = DepthWeightedLoRALayer(
                cfg.hidden,
                cfg.indexer_weights_out,
                cfg.indexer_lora_rank,
                bora_blocks=1,
                pass_split_b=False,
                passes=cfg.passes,
            )
        else:
            self.indexer_lora = None

        if is_core and cfg.loop_mlp_dim > 0:
            self.loop_mlp: LoopSwiGLU | None = LoopSwiGLU(cfg.hidden, cfg.loop_mlp_dim)
        else:
            self.loop_mlp = None

        if is_core and cfg.use_q_temp:
            self.pass_q_temp: nn.ParameterDict | None = nn.ParameterDict(
                {
                    f"p{q}": nn.Parameter(
                        torch.zeros((cfg.num_heads,), dtype=torch.float32)
                    )
                    for q in range(1, cfg.passes)
                }
            )
        else:
            self.pass_q_temp = None

        if is_core and cfg.use_layerscale_p:
            self.pass_layerscale: nn.ParameterDict | None = nn.ParameterDict(
                {
                    f"p{q}": nn.Parameter(torch.zeros((2,), dtype=torch.float32))
                    for q in range(1, cfg.passes)
                }
            )
        else:
            self.pass_layerscale = None

        if is_core and cfg.use_tau_lora_scale:
            self.tau_lora_scale: nn.Parameter | None = nn.Parameter(
                torch.zeros((2,), dtype=torch.float32)
            )
        else:
            self.register_parameter("tau_lora_scale", None)

    def _slot(self, pass_idx: int | None) -> str:
        slot = 1 if pass_idx is None else min(max(1, int(pass_idx)), self.passes - 1)
        return f"p{slot}"

    def q_temp_for_pass(self, pass_idx: int | None) -> torch.Tensor | None:
        if self.pass_q_temp is None or pass_idx is None or pass_idx < 1:
            return None
        return self.pass_q_temp[self._slot(pass_idx)]

    def layerscale_for_pass(self, pass_idx: int | None) -> torch.Tensor | None:
        if self.pass_layerscale is None or pass_idx is None or pass_idx < 1:
            return None
        return self.pass_layerscale[self._slot(pass_idx)]

    def effective_lora_scale(
        self, tau: float | None = None, *, zero: bool = False
    ) -> float | torch.Tensor:
        if zero or tau is None or self.tau_lora_scale is None:
            return self.base_lora_scale
        t = float(tau)
        mult = 1.0 + (1.0 - t) * self.tau_lora_scale[0] + t * self.tau_lora_scale[1]
        return self.base_lora_scale * mult


class R6LoopAdapter(nn.Module):
    """Complete ``sushi-dsv41-loop-v2`` adapter bundle as a trainable PyTorch module."""

    def __init__(self, cfg: R6Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.entries = nn.ModuleDict(
            {
                f"p{q}": WorkspaceEntryV2(
                    hidden=cfg.hidden,
                    hc_mult=cfg.hc_mult,
                    entry_rank=cfg.entry_rank,
                    entry_swiglu=cfg.entry_swiglu,
                    entry_ortho_inj=cfg.entry_ortho_inj,
                    gs_bias=cfg.entry_gs_bias,
                    pre_beta_init=cfg.entry_pre_beta_init,
                    h_loop_diag_init=cfg.entry_h_loop_diag_init,
                    sinkhorn_iters=cfg.entry_sinkhorn_iters,
                )
                for q in range(1, cfg.passes)
            }
        )
        self.halt_probe: HaltProbe | None = (
            HaltProbe(cfg.hidden) if cfg.use_halt_probe else None
        )
        self.core_layers = nn.ModuleDict(
            {str(lid): LayerR6Adapter(cfg, lid, is_core=True) for lid in cfg.core_layers}
        )
        self.coda_layers = nn.ModuleDict(
            {str(lid): LayerR6Adapter(cfg, lid, is_core=False) for lid in cfg.coda_layers}
        )

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryV2:
        """Clamp ``pass_idx >= passes`` to ``passes - 1`` for depth extrapolation."""
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.cfg.passes - 1)
        return self.entries[f"p{slot}"]

    def layer_adapter(self, layer_id: int) -> LayerR6Adapter | None:
        key = str(layer_id)
        if key in self.core_layers:
            return self.core_layers[key]
        if key in self.coda_layers:
            return self.coda_layers[key]
        return None

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def zeroed(self) -> R6LoopAdapter:
        """Return a deep copy with Gate-0 zeroed gates, B matrices, biases, and deltas."""
        clone = copy.deepcopy(self)
        with torch.no_grad():
            for entry in clone.entries.values():
                entry.gs.zero_()
                entry.b.zero_()
                entry.tau_gs_delta.zero_()
                entry.norm_s.fill_(1.0)
                entry.norm_a.fill_(1.0)
                entry.h_loop.copy_(
                    torch.eye(self.cfg.hc_mult, dtype=torch.float32)
                    * self.cfg.entry_h_loop_diag_init
                )
                entry.pre_beta.fill_(self.cfg.entry_pre_beta_init)
            if clone.halt_probe is not None:
                clone.halt_probe.proj_w.zero_()
                clone.halt_probe.proj_b.zero_()
            for layer_dict in (clone.core_layers, clone.coda_layers):
                for la in layer_dict.values():
                    for lora in la.loras.values():
                        if lora.lora_b is not None:
                            lora.lora_b.zero_()
                        if lora.pass_lora_b is not None:
                            for pb in lora.pass_lora_b.values():
                                pb.zero_()
                    if la.indexer_lora is not None and la.indexer_lora.lora_b is not None:
                        la.indexer_lora.lora_b.zero_()
                    if la.loop_mlp is not None:
                        la.loop_mlp.w_down.zero_()
                    if la.router.router_bias is not None:
                        la.router.router_bias.zero_()
                    if la.router.pass_router_biases is not None:
                        for pb in la.router.pass_router_biases.values():
                            pb.zero_()
                    if la.router.lora_b is not None:
                        la.router.lora_b.zero_()
                    if la.router.pass_lora_b is not None:
                        for pb in la.router.pass_lora_b.values():
                            pb.zero_()
                    if la.attn_norm is not None:
                        la.attn_norm.delta_weight.zero_()
                    if la.ffn_norm is not None:
                        la.ffn_norm.delta_weight.zero_()
                    if la.mhc is not None:
                        la.mhc.attn_base_delta.zero_()
                        la.mhc.attn_scale_delta.zero_()
                        la.mhc.ffn_base_delta.zero_()
                        la.mhc.ffn_scale_delta.zero_()
                    if la.pass_q_temp is not None:
                        for qt in la.pass_q_temp.values():
                            qt.zero_()
                    if la.pass_layerscale is not None:
                        for ls in la.pass_layerscale.values():
                            ls.zero_()
                    if la.tau_lora_scale is not None:
                        la.tau_lora_scale.zero_()
        return clone


class _RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = ENTRY_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((hidden,), dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        *,
        adaln: IterAdaLN | None = None,
        active: bool = False,
        zero: bool = False,
    ) -> torch.Tensor:
        if adaln is not None and active and not zero:
            return adaln.apply_rms_norm(
                x, self.weight, self.eps, active=True, zero=False
            )
        xf = x.to(torch.float32)
        inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.to(torch.float32)).to(x.dtype)


class _SyntheticDecoderLayer(nn.Module):
    """Frozen MoE + mHC decoder block matching DeepSeek-V4.1 R6 loop hook semantics."""

    def __init__(self, cfg: R6Config, layer_id: int) -> None:
        super().__init__()
        d = cfg.hidden
        hc = cfg.hc_mult
        self.cfg = cfg
        self.layer_id = layer_id

        self.attn_norm = _RMSNorm(d)
        self.ffn_norm = _RMSNorm(d)

        # Kernel-safe attention projections matching DeepSeek-V4.1 LoRA sites
        self.wq_a = nn.Linear(d, cfg.wq_a_out, bias=False)
        self.wkv = nn.Linear(d, cfg.wkv_out, bias=False)
        self.num_heads = max(1, int(cfg.num_heads))
        # Project Q/K/V into multi-head space divisible by num_heads for q_temp
        self.head_dim = max(2, cfg.wkv_out // self.num_heads)
        self.q_to_heads = nn.Linear(
            cfg.wq_a_out, self.num_heads * self.head_dim, bias=False
        )
        self.kv_to_heads = nn.Linear(
            cfg.wkv_out, self.num_heads * self.head_dim, bias=False
        )
        self.heads_to_o = nn.Linear(
            self.num_heads * self.head_dim, cfg.wo_b_in, bias=False
        )
        self.wo_b = nn.Linear(cfg.wo_b_in, d, bias=False)

        # Sparse-attention indexer weights_proj on core index-source layers
        if layer_id in cfg.indexer_layers:
            self.indexer_weights_proj: nn.Linear | None = nn.Linear(
                d, cfg.indexer_weights_out, bias=False
            )
            self.indexer_to_o: nn.Linear | None = nn.Linear(
                cfg.indexer_weights_out, cfg.wo_b_in, bias=False
            )
        else:
            self.indexer_weights_proj = None
            self.indexer_to_o = None

        # Shared experts (SwiGLU): w1, w3 adapted; w2 unadapted (zero defusion!)
        self.shexp_w1 = nn.Linear(d, cfg.shexp_inter, bias=False)
        self.shexp_w3 = nn.Linear(d, cfg.shexp_inter, bias=False)
        self.shexp_w2 = nn.Linear(cfg.shexp_inter, d, bias=False)

        # Routed MoE
        self.gate = nn.Linear(d, cfg.num_routed_experts, bias=False)
        expert_inter = max(8, cfg.shexp_inter // 2)
        self.expert_w1 = nn.Parameter(
            torch.randn(cfg.num_routed_experts, d, expert_inter) * (1.0 / math.sqrt(d))
        )
        self.expert_w2 = nn.Parameter(
            torch.randn(cfg.num_routed_experts, expert_inter, d)
            * (1.0 / math.sqrt(expert_inter))
        )

        # Frozen mHC stream-mix parameters: base [2*hc + hc*hc] + scale [3] per sublayer
        mix_dim = 2 * hc + hc * hc
        self.mhc_attn_base = nn.Parameter(torch.randn(mix_dim) * 0.1)
        self.mhc_attn_scale = nn.Parameter(torch.full((3,), 0.5))
        self.mhc_ffn_base = nn.Parameter(torch.randn(mix_dim) * 0.1)
        self.mhc_ffn_scale = nn.Parameter(torch.full((3,), 0.5))

        self.hc_post_attn = nn.Parameter(torch.full((hc,), 1.0 / hc))
        self.hc_post_ffn = nn.Parameter(torch.full((hc,), 1.0 / hc))
        self.pre_update = nn.Linear(d, hc, bias=False)

    def _mhc_mix_params(
        self,
        base: torch.Tensor,
        scale: torch.Tensor,
        base_delta: torch.Tensor | None,
        scale_delta: torch.Tensor | None,
        *,
        active: bool,
        zero: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_eff = base.to(torch.float32)
        s_eff = scale.to(torch.float32)
        if active and not zero and base_delta is not None and scale_delta is not None:
            b_eff = b_eff + base_delta.to(torch.float32)
            s_eff = s_eff + scale_delta.to(torch.float32)
        hc = self.cfg.hc_mult
        pre_b = s_eff[0] * b_eff[:hc]
        post_b = s_eff[1] * b_eff[hc : 2 * hc]
        res_logits = s_eff[2] * b_eff[2 * hc :].view(hc, hc) + torch.eye(
            hc, device=base.device, dtype=torch.float32
        ) * 2.0
        res_h = sinkhorn_birkhoff(res_logits, iters=5)
        return pre_b, post_b, res_h

    def _causal_attn(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        *,
        q_temp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = q.shape
        qh = self.q_to_heads(q).view(b, t, self.num_heads, self.head_dim)
        if q_temp is not None:
            qh = (qh.to(torch.float32) * (1.0 + q_temp.view(1, 1, -1, 1))).to(q.dtype)
        kh = self.kv_to_heads(kv).view(b, t, self.num_heads, self.head_dim)
        qh = qh.transpose(1, 2)  # [B, H, T, hd]
        kh = kh.transpose(1, 2)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
        mask = torch.triu(
            torch.ones((t, t), dtype=torch.bool, device=scores.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        attn_w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_w, kh).transpose(1, 2).reshape(b, t, -1)
        return self.heads_to_o(ctx)

    def _routed_moe(
        self,
        x_norm: torch.Tensor,
        *,
        adapter: LayerR6Adapter | None,
        pass_idx: int | None,
        active: bool,
        zero: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_logits = self.gate(x_norm)
        if adapter is not None:
            logits = adapter.router(
                x_norm, base_logits, pass_idx=pass_idx, active=active, zero=zero
            )
        else:
            logits = base_logits

        k = min(self.cfg.top_k_experts, self.cfg.num_routed_experts)
        topk_vals, topk_idx = torch.topk(logits, k=k, dim=-1)
        topk_weights = torch.softmax(topk_vals.to(torch.float32), dim=-1).to(
            x_norm.dtype
        )

        w1_sel = self.expert_w1[topk_idx]
        w2_sel = self.expert_w2[topk_idx]
        h = F.silu(torch.einsum("btd,btkde->btke", x_norm, w1_sel))
        e_out = torch.einsum("btke,btked->btkd", h, w2_sel)
        moe_out = torch.einsum("btk,btkd->btd", topk_weights, e_out)
        return moe_out, logits

    def forward(
        self,
        h_streams: torch.Tensor,
        pre_mix: torch.Tensor,
        *,
        adapter: LayerR6Adapter | None = None,
        pass_idx: int | None = None,
        active: bool = False,
        tau: float | None = None,
        zero: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_lora = adapter is not None and active and not zero
        lora_scale = (
            adapter.effective_lora_scale(tau=tau, zero=zero)
            if use_lora and adapter is not None
            else 0.0
        )
        q_temp = (
            adapter.q_temp_for_pass(pass_idx)
            if use_lora and adapter is not None
            else None
        )
        layerscale = (
            adapter.layerscale_for_pass(pass_idx)
            if use_lora and adapter is not None
            else None
        )

        # Attention sublayer mHC stream-mix
        mhc_mod = adapter.mhc if adapter is not None else None
        a_pre_b, a_post_b, a_res_h = self._mhc_mix_params(
            self.mhc_attn_base,
            self.mhc_attn_scale,
            mhc_mod.attn_base_delta if mhc_mod is not None else None,
            mhc_mod.attn_scale_delta if mhc_mod is not None else None,
            active=active,
            zero=zero,
        )
        pre_w_attn = torch.softmax(
            pre_mix.to(torch.float32) + a_pre_b, dim=-1
        ).to(h_streams.dtype)
        x_in = torch.einsum("bth,bthd->btd", pre_w_attn, h_streams)

        # Attention + 3 kernel-safe LoRA/BoRA sites (wq_a, wkv, wo_b) + optional indexer LoRA
        x_an = self.attn_norm(
            x_in,
            adaln=adapter.attn_norm if adapter is not None else None,
            active=active,
            zero=zero,
        )
        q = self.wq_a(x_an)
        kv = self.wkv(x_an)
        if use_lora and adapter is not None:
            q = q + adapter.loras["wq_a"](
                x_an, pass_idx=pass_idx, scale=lora_scale, out_dtype=q.dtype
            )
            kv = kv + adapter.loras["wkv"](
                x_an, pass_idx=pass_idx, scale=lora_scale, out_dtype=kv.dtype
            )

        attn_mid = self._causal_attn(q, kv, q_temp=q_temp)
        if self.indexer_weights_proj is not None and self.indexer_to_o is not None:
            idx_w = self.indexer_weights_proj(x_an)
            if use_lora and adapter is not None and adapter.indexer_lora is not None:
                idx_w = idx_w + adapter.indexer_lora(
                    x_an, pass_idx=pass_idx, scale=lora_scale, out_dtype=idx_w.dtype
                )
            attn_mid = attn_mid * (1.0 + 0.1 * torch.tanh(self.indexer_to_o(idx_w)))

        attn_out = self.wo_b(attn_mid)
        if use_lora and adapter is not None:
            attn_out = attn_out + adapter.loras["wo_b"](
                attn_mid, pass_idx=pass_idx, scale=lora_scale, out_dtype=attn_out.dtype
            )
        if layerscale is not None:
            attn_out = (attn_out.to(torch.float32) * (1.0 + layerscale[0])).to(
                attn_out.dtype
            )

        h_res_attn = torch.einsum(
            "ij,btjd->btid", a_res_h.to(h_streams.dtype), h_streams
        )
        h_streams = h_res_attn + attn_out.unsqueeze(-2) * (
            self.hc_post_attn + a_post_b.to(h_streams.dtype)
        ).view(1, 1, -1, 1)

        # FFN sublayer mHC stream-mix
        f_pre_b, f_post_b, f_res_h = self._mhc_mix_params(
            self.mhc_ffn_base,
            self.mhc_ffn_scale,
            mhc_mod.ffn_base_delta if mhc_mod is not None else None,
            mhc_mod.ffn_scale_delta if mhc_mod is not None else None,
            active=active,
            zero=zero,
        )
        pre_w_ffn = torch.softmax(
            pre_mix.to(torch.float32) + f_pre_b, dim=-1
        ).to(h_streams.dtype)
        x_ffn_in = torch.einsum("bth,bthd->btd", pre_w_ffn, h_streams)
        x_fn = self.ffn_norm(
            x_ffn_in,
            adaln=adapter.ffn_norm if adapter is not None else None,
            active=active,
            zero=zero,
        )
        sh_gate = self.shexp_w1(x_fn)
        sh_up = self.shexp_w3(x_fn)
        if use_lora and adapter is not None:
            for k1 in ("shexp_w1", "w1"):
                if k1 in adapter.loras:
                    sh_gate = sh_gate + adapter.loras[k1](
                        x_fn, pass_idx=pass_idx, scale=lora_scale, out_dtype=sh_gate.dtype
                    )
                    break
            for k3 in ("shexp_w3", "w3"):
                if k3 in adapter.loras:
                    sh_up = sh_up + adapter.loras[k3](
                        x_fn, pass_idx=pass_idx, scale=lora_scale, out_dtype=sh_up.dtype
                    )
                    break
        sh_act = F.silu(sh_gate) * sh_up
        shared_out = self.shexp_w2(sh_act)
        if use_lora and adapter is not None:
            for k2 in ("shexp_w2", "w2"):
                if k2 in adapter.loras:
                    shared_out = shared_out + adapter.loras[k2](
                        sh_act, pass_idx=pass_idx, scale=lora_scale, out_dtype=shared_out.dtype
                    )
                    break
        moe_out, router_logits = self._routed_moe(
            x_fn, adapter=adapter, pass_idx=pass_idx, active=active, zero=zero
        )
        ffn_out = shared_out + moe_out

        # Pass-1+ LoopSwiGLU side-branch (core only)
        if (
            use_lora
            and adapter is not None
            and adapter.loop_mlp is not None
            and pass_idx is not None
            and pass_idx >= 1
        ):
            mlp_delta = adapter.loop_mlp(x_fn, active=True, zero=False)
            if mlp_delta is not None:
                ffn_out = ffn_out + mlp_delta

        if layerscale is not None:
            ffn_out = (ffn_out.to(torch.float32) * (1.0 + layerscale[1])).to(
                ffn_out.dtype
            )

        h_res_ffn = torch.einsum(
            "ij,btjd->btid", f_res_h.to(h_streams.dtype), h_streams
        )
        h_streams = h_res_ffn + ffn_out.unsqueeze(-2) * (
            self.hc_post_ffn + f_post_b.to(h_streams.dtype)
        ).view(1, 1, -1, 1)
        pre_mix_out = pre_mix + 0.1 * self.pre_update(ffn_out)
        return h_streams, pre_mix_out, router_logits


@dataclass
class LoopForwardOutput:
    """Structured output from ``SyntheticLoopBackbone.forward``."""

    logits: torch.Tensor
    pass_logits: list[torch.Tensor] = field(default_factory=list)
    teacher_logits: torch.Tensor | None = None
    halt_logits: torch.Tensor | None = None
    pass_states: list[torch.Tensor] = field(default_factory=list)
    pass_router_logits: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)


class SyntheticLoopBackbone(nn.Module):
    """Small frozen MoE + mHC backbone for verifying R6 T=1/2/3 forward & backward."""

    def __init__(self, cfg: R6Config, vocab_size: int = 128) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size

        self.embed = nn.Embedding(vocab_size, cfg.hidden)
        self.stream_init = nn.Linear(cfg.hidden, cfg.hc_mult * cfg.hidden, bias=False)
        self.pre_init = nn.Linear(cfg.hidden, cfg.hc_mult, bias=True)
        self.layers = nn.ModuleList(
            [_SyntheticDecoderLayer(cfg, lid) for lid in range(cfg.num_layers)]
        )
        self.final_norm = _RMSNorm(cfg.hidden)
        self.lm_head = nn.Linear(cfg.hidden, vocab_size, bias=False)

    def freeze_backbone(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def _run_coda_and_head(
        self,
        h_streams: torch.Tensor,
        pre_mix: torch.Tensor,
        *,
        adapter: R6LoopAdapter | None,
        active: bool,
        zero: bool,
    ) -> torch.Tensor:
        for lid in self.cfg.coda_layers:
            la = adapter.layer_adapter(lid) if adapter is not None else None
            h_streams, pre_mix, _ = self.layers[lid](
                h_streams,
                pre_mix,
                adapter=la,
                pass_idx=None,
                active=active,
                tau=None,
                zero=zero,
            )
        pre_w = torch.softmax(pre_mix.to(torch.float32), dim=-1).to(h_streams.dtype)
        final_h = torch.einsum("bth,bthd->btd", pre_w, h_streams)
        return self.lm_head(self.final_norm(final_h))

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        adapter: R6LoopAdapter | None = None,
        depth: int = 1,
        zero: bool = False,
        return_deep_supervision: bool = False,
        return_teacher_logits: bool = False,
        s0_jitter_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> LoopForwardOutput:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        control = adapter.cfg.control if adapter is not None else False

        b, t = input_ids.shape
        emb = self.embed(input_ids)
        h_streams = self.stream_init(emb).view(b, t, self.cfg.hc_mult, self.cfg.hidden)
        pre_mix = self.pre_init(emb)

        # Prelude [0, core_start): always unadapted
        for lid in range(0, self.cfg.core_start):
            h_streams, pre_mix, _ = self.layers[lid](
                h_streams,
                pre_mix,
                adapter=None,
                pass_idx=None,
                active=False,
                tau=None,
                zero=False,
            )

        # Stock T=1 bypass: bitwise identical to adapter=None
        if adapter is None or (depth == 1 and not control):
            p0_routers: dict[int, torch.Tensor] = {}
            for lid in self.cfg.core_layers:
                h_streams, pre_mix, r_logits = self.layers[lid](
                    h_streams,
                    pre_mix,
                    adapter=None,
                    pass_idx=0,
                    active=False,
                    tau=None,
                    zero=False,
                )
                p0_routers[lid] = r_logits
            logits = self._run_coda_and_head(
                h_streams, pre_mix, adapter=None, active=False, zero=False
            )
            return LoopForwardOutput(
                logits=logits,
                pass_logits=[],
                teacher_logits=logits.detach() if return_teacher_logits else None,
                halt_logits=None,
                pass_states=[h_streams],
                pass_router_logits={0: p0_routers},
            )

        anchor_h = h_streams
        anchor_pre = pre_mix
        if s0_jitter_fn is not None and not zero:
            anchor_h = s0_jitter_fn(anchor_h)

        pass_states: list[torch.Tensor] = []
        pass_logits: list[torch.Tensor] = []
        pass_router_logits: dict[int, dict[int, torch.Tensor]] = {}

        # Pass 0: starts at anchor with core adaptation off (unless control=True)
        s_curr, s_pre_curr = anchor_h, anchor_pre
        p0_routers = {}
        for lid in self.cfg.core_layers:
            la = adapter.layer_adapter(lid) if control else None
            s_curr, s_pre_curr, r_logits = self.layers[lid](
                s_curr,
                s_pre_curr,
                adapter=la,
                pass_idx=1 if control else 0,
                active=control,
                tau=0.0 if control else None,
                zero=zero,
            )
            p0_routers[lid] = r_logits
        pass_states.append(s_curr)
        pass_router_logits[0] = p0_routers

        halt_logits: torch.Tensor | None = None
        if adapter.halt_probe is not None and not zero:
            halt_logits = adapter.halt_probe(s_curr, detach_input=True)

        teacher_logits: torch.Tensor | None = None
        if return_teacher_logits:
            with torch.no_grad():
                teacher_logits = self._run_coda_and_head(
                    s_curr.detach(),
                    s_pre_curr.detach(),
                    adapter=None,
                    active=False,
                    zero=False,
                ).detach()

        # Passes p = 1 .. depth - 1
        for p in range(1, depth):
            tau = horizon_tau(p, depth)
            entry = adapter.entry_for_pass(p)
            h_in, pre_in = entry(
                anchor_h,
                s_curr,
                anchor_pre,
                s_pre_curr,
                tau=tau,
                zero=zero,
            )
            p_routers: dict[int, torch.Tensor] = {}
            for lid in self.cfg.core_layers:
                la = adapter.layer_adapter(lid)
                h_in, pre_in, r_logits = self.layers[lid](
                    h_in,
                    pre_in,
                    adapter=la,
                    pass_idx=p,
                    active=True,
                    tau=tau,
                    zero=zero,
                )
                p_routers[lid] = r_logits
            s_curr, s_pre_curr = h_in, pre_in
            pass_states.append(s_curr)
            pass_router_logits[p] = p_routers

            if return_deep_supervision and p < depth - 1:
                inter_logits = self._run_coda_and_head(
                    s_curr,
                    s_pre_curr,
                    adapter=adapter,
                    active=True,
                    zero=zero,
                )
                pass_logits.append(inter_logits)

        final_logits = self._run_coda_and_head(
            s_curr,
            s_pre_curr,
            adapter=adapter,
            active=(depth > 1 or control),
            zero=zero,
        )
        if return_deep_supervision and depth >= 2:
            pass_logits.append(final_logits)

        return LoopForwardOutput(
            logits=final_logits,
            pass_logits=pass_logits,
            teacher_logits=teacher_logits,
            halt_logits=halt_logits,
            pass_states=pass_states,
            pass_router_logits=pass_router_logits,
        )
