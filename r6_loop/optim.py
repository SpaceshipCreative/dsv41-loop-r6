"""LoRA+, LoRA-Muon (Newton-Schulz), FAMO loss balancer, GoRA rank allocator, and EMA."""

from __future__ import annotations

import contextlib
import math
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn


def build_r6_param_groups(
    adapter: nn.Module,
    *,
    lr_lora_a: float = 3e-5,
    lr_lora_b: float = 3e-4,
    lr_entry_proj: float = 3e-4,
    lr_entry_gates: float = 1e-3,
    lr_router_adaln: float = 5e-4,
    weight_decay: float = 0.01,
    grad_clip_lora: float = 1.0,
    grad_clip_gates: float = 0.5,
) -> list[dict[str, Any]]:
    """Partition every trainable R6 adapter tensor into LoRA+ AdamW parameter groups.

    Groups:
    1. ``lora_a``: stem LoRA/BoRA A + router LoRA A + indexer LoRA A (``lr=3e-5``, ``wd=0.01``)
    2. ``lora_b``: stem LoRA/BoRA B (incl. pass-split ``p{q}``) + router B + indexer B
       (``lr=3e-4`` = 10x ``lr_lora_a``, ``wd=0.01``)
    3. ``entry_proj``: WorkspaceEntryV2 ``a``/``a_up``/``b`` + ``LoopSwiGLU`` 2D projections
       (``lr=3e-4``, ``wd=0.01``)
    4. ``entry_gates_and_norms``: ``gs``, ``tau_gs_delta``, ``h_loop``, ``pre_beta``,
       ``norm_s``, ``norm_a``, ``tau_lora_scale``, ``halt_probe.*``, ``bora_sigma``,
       ``pass_q_temp.*``, ``pass_layerscale.*`` (``lr=1e-3``, ``wd=0.0``)
    5. ``router_and_adaln``: per-pass core ``pass_router_biases.*``, coda
       ``router_bias``, ``attn_norm.delta_weight``, ``ffn_norm.delta_weight``,
       ``mhc.{attn,ffn}_{base,scale}_delta`` (``lr=5e-4``, ``wd=0.0``)
    """
    buckets: dict[str, list[nn.Parameter]] = {
        "lora_a": [],
        "lora_b": [],
        "entry_proj": [],
        "entry_gates_and_norms": [],
        "router_and_adaln": [],
    }
    seen_ids: set[int] = set()

    for name, param in adapter.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        if name.startswith("entries."):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("a", "a_up", "b"):
                buckets["entry_proj"].append(param)
            elif leaf in (
                "gs",
                "tau_gs_delta",
                "h_loop",
                "pre_beta",
                "norm_s",
                "norm_a",
            ):
                buckets["entry_gates_and_norms"].append(param)
            else:
                raise ValueError(f"unclassified entry parameter {name!r}")
        elif name.startswith("halt_probe."):
            buckets["entry_gates_and_norms"].append(param)
        elif ".loop_mlp." in name:
            buckets["entry_proj"].append(param)
        elif name.endswith(".lora_a"):
            buckets["lora_a"].append(param)
        elif name.endswith(".lora_b") or ".pass_lora_b." in name:
            buckets["lora_b"].append(param)
        elif (
            name.endswith(".bora_sigma")
            or ".pass_bora_sigma." in name
            or name.endswith(".tau_lora_scale")
            or ".pass_q_temp." in name
            or ".pass_layerscale." in name
        ):
            buckets["entry_gates_and_norms"].append(param)
        elif (
            name.endswith(".router_bias")
            or ".pass_router_biases." in name
            or name.endswith(".delta_weight")
            or ".mhc." in name
        ):
            buckets["router_and_adaln"].append(param)
        else:
            raise ValueError(f"unclassified R6 adapter parameter {name!r}")

    specs = (
        ("lora_a", lr_lora_a, weight_decay, grad_clip_lora),
        ("lora_b", lr_lora_b, weight_decay, grad_clip_lora),
        ("entry_proj", lr_entry_proj, weight_decay, grad_clip_lora),
        ("entry_gates_and_norms", lr_entry_gates, 0.0, grad_clip_gates),
        ("router_and_adaln", lr_router_adaln, 0.0, grad_clip_gates),
    )

    groups: list[dict[str, Any]] = []
    for gname, lr, wd, max_norm in specs:
        params = buckets[gname]
        if not params:
            continue
        groups.append(
            {
                "name": gname,
                "params": params,
                "lr": float(lr),
                "weight_decay": float(wd),
                "max_grad_norm": float(max_norm),
            }
        )
    return groups


def newton_schulz_5(
    grad: torch.Tensor, *, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization for 2D Muon spectral updates."""
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects 2D matrix, got {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.to(torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    norm = torch.linalg.matrix_norm(x, ord="fro").clamp(min=float(eps))
    x = x / norm
    for _ in range(int(steps)):
        a_mat = torch.matmul(x, x.t())
        b_mat = b * a_mat + c * torch.matmul(a_mat, a_mat)
        x = a * x + torch.matmul(b_mat, x)
    if transposed:
        x = x.t()
    return x


class LoRAMuonOptimizer(torch.optim.Optimizer):
    """Hybrid LoRA-Muon + Muon + AdamW optimizer for ``R6LoopAdapter``.

    - LoRA/BoRA 2D ``(A, B)`` pairs: 5-step Newton-Schulz spectral updates with
      aspect-ratio RMS scaling and split weight decay (``wd_a``, ``wd_b``).
    - Standalone 2D matrices (``WorkspaceEntry`` ``a``/``a_up``/``b``, ``LoopSwiGLU``
      ``w_gate``/``w_up``/``w_down``): standard Muon (Nesterov + 5-step Newton-Schulz).
    - All 1D/small/gate/bias/norm/``bora_sigma``/``h_loop``/``mhc``/``q_temp``/
      ``layerscale``/``halt_probe`` tensors: decoupled AdamW (``wd=0.0``).
    """

    def __init__(
        self,
        adapter: nn.Module,
        *,
        lr_lora_a: float = 3e-5,
        lr_lora_b: float = 3e-4,
        lr_muon_2d: float = 3e-4,
        lr_adamw_1d: float = 1e-3,
        momentum: float = 0.95,
        ns_steps: int = 5,
        wd_a: float = 0.01,
        wd_b: float = 0.005,
        wd_muon_2d: float = 0.01,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        lora_a_params: list[nn.Parameter] = []
        lora_b_params: list[nn.Parameter] = []
        muon_2d_params: list[nn.Parameter] = []
        adamw_1d_params: list[nn.Parameter] = []

        for name, p in adapter.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and name.endswith(".lora_a"):
                lora_a_params.append(p)
            elif p.ndim == 2 and (name.endswith(".lora_b") or ".pass_lora_b." in name):
                lora_b_params.append(p)
            elif p.ndim == 2 and (
                (name.startswith("entries.") and name.rsplit(".", 1)[-1] in ("a", "a_up", "b"))
                or ".loop_mlp." in name
            ):
                muon_2d_params.append(p)
            else:
                adamw_1d_params.append(p)

        param_groups: list[dict[str, Any]] = []
        if lora_a_params:
            param_groups.append(
                {
                    "name": "lora_muon_a",
                    "mode": "lora_muon",
                    "params": lora_a_params,
                    "lr": float(lr_lora_a),
                    "weight_decay": float(wd_a),
                    "momentum": float(momentum),
                    "ns_steps": int(ns_steps),
                    "max_grad_norm": 1.0,
                }
            )
        if lora_b_params:
            param_groups.append(
                {
                    "name": "lora_muon_b",
                    "mode": "lora_muon",
                    "params": lora_b_params,
                    "lr": float(lr_lora_b),
                    "weight_decay": float(wd_b),
                    "momentum": float(momentum),
                    "ns_steps": int(ns_steps),
                    "max_grad_norm": 1.0,
                }
            )
        if muon_2d_params:
            param_groups.append(
                {
                    "name": "muon_2d",
                    "mode": "muon",
                    "params": muon_2d_params,
                    "lr": float(lr_muon_2d),
                    "weight_decay": float(wd_muon_2d),
                    "momentum": float(momentum),
                    "ns_steps": int(ns_steps),
                    "max_grad_norm": 1.0,
                }
            )
        if adamw_1d_params:
            param_groups.append(
                {
                    "name": "adamw_1d",
                    "mode": "adamw",
                    "params": adamw_1d_params,
                    "lr": float(lr_adamw_1d),
                    "weight_decay": 0.0,
                    "betas": adamw_betas,
                    "eps": float(adamw_eps),
                    "max_grad_norm": 0.5,
                }
            )

        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            mode = group["mode"]
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if mode in ("lora_muon", "muon"):
                mu = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(torch.float32)
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    # Nesterov lookahead before Newton-Schulz orthogonalization
                    g_nesterov = g + mu * buf
                    ortho = newton_schulz_5(g_nesterov, steps=ns_steps)
                    # RMS aspect-ratio scaling: sqrt(max(m, n) / min(m, n)) * 0.2
                    m, n = ortho.shape
                    aspect = math.sqrt(float(max(m, n)) / float(max(1, min(m, n))))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho.to(p.dtype), alpha=-lr * 0.2 * aspect)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(torch.float32)
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)

        return loss


class FAMOLossBalancer:
    """Fast Adaptive Multitask Optimization (FAMO) O(1) multi-loss reweighter."""

    def __init__(
        self,
        num_losses: int,
        *,
        lr: float = 0.025,
        gamma: float = 0.001,
        eps: float = 1e-8,
        device: torch.device | None = None,
    ) -> None:
        if num_losses < 1:
            raise ValueError(f"num_losses must be >= 1, got {num_losses}")
        self.num_losses = int(num_losses)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.w_logits = torch.zeros(self.num_losses, dtype=torch.float32, device=device)
        self.min_losses = torch.full(
            (self.num_losses,), float("inf"), dtype=torch.float32, device=device
        )

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.w_logits, dim=0)

    def weighted_loss(self, losses: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(losses) != self.num_losses:
            raise ValueError(
                f"expected {self.num_losses} losses, got {len(losses)}"
            )
        z = self.weights().to(device=losses[0].device, dtype=torch.float32)
        stacked = torch.stack([loss.to(torch.float32) for loss in losses])
        return (z * stacked).sum()

    @torch.no_grad()
    def update(
        self,
        prev_losses: Sequence[float | torch.Tensor],
        curr_losses: Sequence[float | torch.Tensor],
    ) -> torch.Tensor:
        """O(1) logit update from previous vs current scalar loss values."""
        p = torch.tensor(
            [float(x.item() if isinstance(x, torch.Tensor) else x) for x in prev_losses],
            dtype=torch.float32,
            device=self.w_logits.device,
        )
        c = torch.tensor(
            [float(x.item() if isinstance(x, torch.Tensor) else x) for x in curr_losses],
            dtype=torch.float32,
            device=self.w_logits.device,
        )
        self.min_losses = torch.minimum(self.min_losses, torch.minimum(p, c))
        # Relative log-progress delta = log(prev) - log(curr); slower tasks gain weight
        delta = torch.log(p.clamp(min=self.eps)) - torch.log(c.clamp(min=self.eps))
        z = self.weights()
        # Descend on +delta so fast-improving tasks (large delta) lose weight and
        # slower/stalled tasks (small delta) gain weight on the simplex.
        grad = z * (delta - (z * delta).sum()) + self.gamma * self.w_logits
        self.w_logits.sub_(self.lr * grad)
        return self.weights()


def allocate_gora_ranks(
    grad_scores: dict[str, float],
    total_rank_budget: int,
    *,
    min_rank: int = 8,
    max_rank: int = 64,
    multiple_of: int = 4,
) -> dict[str, int]:
    """Gradient-sensitivity GoRA rank allocator under an exact fixed rank budget.

    Allocates higher ranks to sites with larger gradient Frobenius sensitivity
    while guaranteeing ``min_rank <= r <= max_rank``, divisibility by
    ``multiple_of`` (e.g. ``4`` for BoRA), and exact ``sum == total_rank_budget``.
    """
    if not grad_scores:
        return {}
    n = len(grad_scores)
    step = max(1, int(multiple_of))
    if total_rank_budget % step != 0:
        raise ValueError(
            f"total_rank_budget={total_rank_budget} must be divisible by multiple_of={step}"
        )
    if min_rank % step != 0 or max_rank % step != 0:
        raise ValueError("min_rank and max_rank must be divisible by multiple_of")
    if total_rank_budget < n * min_rank or total_rank_budget > n * max_rank:
        raise ValueError(
            f"total_rank_budget={total_rank_budget} outside feasible range "
            f"[{n * min_rank}, {n * max_rank}]"
        )

    keys = list(grad_scores.keys())
    raw_weights = [math.sqrt(max(float(grad_scores[k]), 0.0) + 1e-12) for k in keys]
    w_sum = sum(raw_weights)
    # Initial proportional quantized allocation clamped to [min_rank, max_rank]
    ranks: dict[str, int] = {}
    for k, w in zip(keys, raw_weights):
        ideal = total_rank_budget * (w / w_sum)
        q = int(round(ideal / step)) * step
        ranks[k] = min(max(q, min_rank), max_rank)

    # Greedy budget reconciliation by largest priority residual
    cur_total = sum(ranks.values())
    while cur_total != total_rank_budget:
        if cur_total < total_rank_budget:
            candidates = [k for k in keys if ranks[k] + step <= max_rank]
            best = max(
                candidates,
                key=lambda k: (
                    total_rank_budget
                    * (raw_weights[keys.index(k)] / w_sum)
                    - ranks[k],
                    raw_weights[keys.index(k)],
                ),
            )
            ranks[best] += step
            cur_total += step
        else:
            candidates = [k for k in keys if ranks[k] - step >= min_rank]
            best = min(
                candidates,
                key=lambda k: (
                    total_rank_budget
                    * (raw_weights[keys.index(k)] / w_sum)
                    - ranks[k],
                    raw_weights[keys.index(k)],
                ),
            )
            ranks[best] -= step
            cur_total -= step
    return ranks


def clip_grad_norm_by_group(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Clip gradient norms independently per optimizer parameter group."""
    norms: dict[str, float] = {}
    for idx, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{idx}"))
        max_norm = float(group.get("max_grad_norm", 1.0))
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            norms[name] = 0.0
            continue
        total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        norms[name] = float(total_norm.item())
    return norms


def cosine_lr_lambda(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio``."""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


class AdapterEMA:
    """Lightweight FP32 exponential moving average tracker for ``R6LoopAdapter``."""

    def __init__(self, adapter: nn.Module, decay: float = 0.985) -> None:
        if not (0.0 <= float(decay) < 1.0):
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._adapter = adapter
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().to(dtype=torch.float32).clone()
            for name, p in adapter.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, adapter: nn.Module | None = None) -> None:
        target = self._adapter if adapter is None else adapter
        d = self.decay
        for name, p in target.named_parameters():
            if not p.requires_grad:
                continue
            src = p.detach().to(device=self.shadow[name].device, dtype=torch.float32)
            self.shadow[name].mul_(d).add_(src, alpha=1.0 - d)
        self.num_updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        loaded_shadow = state["shadow"]
        if set(loaded_shadow.keys()) != set(self.shadow.keys()):
            raise ValueError("AdapterEMA state_dict keys do not match tracked parameters")
        for k, v in loaded_shadow.items():
            self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=torch.float32))

    @contextlib.contextmanager
    def swap_into(self, adapter: nn.Module | None = None) -> Iterator[nn.Module]:
        """Temporarily copy EMA shadow weights into ``adapter`` for eval/export."""
        target = self._adapter if adapter is None else adapter
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in target.named_parameters():
                if name in self.shadow:
                    backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        try:
            yield target
        finally:
            with torch.no_grad():
                for name, p in target.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])
