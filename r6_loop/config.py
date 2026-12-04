"""R6 (sushi-dsv41-loop-v2) configuration, 53m/41m/12m presets, and exact parameter budgets."""

from __future__ import annotations

from dataclasses import dataclass, field

V2_FORMAT = "sushi-dsv41-loop-v2"
V2_ADAPTER_FORMAT = "sushi-dsv41-loop-v2-adapter"
V2_TARGETS: tuple[str, ...] = ("wq_a", "wkv", "wo_b", "shexp_w1", "shexp_w3")
FUSED_SAFE_V2_TARGET_SETS: tuple[frozenset[str], ...] = (
    frozenset({"wq_a", "wkv", "wo_b", "shexp_w1", "shexp_w3"}),
    frozenset({"wq_a", "wkv", "wo_b", "w1", "w3"}),
    frozenset({"wq_a", "wkv", "wq_b", "wo_b", "shexp_w2"}),
    frozenset({"wq_a", "wkv", "wq_b", "wo_b", "w2"}),
)
FORBIDDEN_V2_TARGETS: frozenset[str] = frozenset({"wo_a", "wq_b", "shexp_w2", "w2"})
ENTRY_EPS: float = 1e-6
SUPPORTED_PRESETS: tuple[str, ...] = ("53m", "41m", "12m")


def default_dsv41_lora_ranks(
    core_start: int = 24,
    core_end: int = 36,
    coda_end: int = 40,
    early_rank: int = 16,
    late_rank: int = 48,
    late_core_layers: int = 4,
) -> dict[int, int]:
    """Depth-weighted LoRA rank schedule (default 53m/41m: L24..31=16, L32..39=48)."""
    ranks: dict[int, int] = {}
    split = max(core_start, core_end - late_core_layers)
    for lid in range(core_start, core_end):
        ranks[lid] = early_rank if lid < split else late_rank
    for lid in range(core_end, coda_end):
        ranks[lid] = late_rank
    return ranks


@dataclass(frozen=True)
class R6Config:
    """Architecture and adapter dimensions for ``sushi-dsv41-loop-v2`` (53m / 41m / 12m)."""

    # Preset label
    preset: str = "53m"

    # Layer layout
    num_layers: int = 40
    core_start: int = 24
    core_end: int = 36  # exclusive -> core is L24..35, coda is L36..coda_end-1
    coda_end: int | None = None  # optional exclusive coda upper bound (e.g. 38 when L38..39 frozen)
    passes: int = 3  # trained passes -> entries p1..p{passes-1}

    # Model hidden & hyper-connection geometry (DeepSeek-V4.1 exact)
    hidden: int = 5120
    hc_mult: int = 4
    num_heads: int = 64
    num_routed_experts: int = 384
    top_k_experts: int = 8

    # Projection dimensions for the 5 kernel-safe LoRA targets
    wq_a_out: int = 1280
    wq_b_out: int = 32768
    wkv_out: int = 512
    wo_b_in: int = 8192
    shexp_inter: int = 2304

    # WorkspaceEntryV2
    entry_rank: int = 64
    entry_gate_mode: str = "rlt"
    entry_gs_bias: float = -3.0
    entry_pre_beta_init: float = -4.0
    entry_h_loop_diag_init: float = 4.0
    entry_sinkhorn_iters: int = 10
    entry_swiglu: bool = True
    entry_ortho_inj: bool = True

    # Depth-weighted Stem LoRA + BoRA + HydraLoRA pass-split B_p
    lora_rank: int = 32  # nominal fallback in loop.json
    lora_scale: float = 2.0
    lora_ranks: dict[int, int] = field(default_factory=default_dsv41_lora_ranks)
    targets: tuple[str, ...] = V2_TARGETS
    bora_blocks: int = 4
    pass_split_b: bool = True
    control: bool = False

    # Pass-conditioned MoE router adapter
    use_router_bias: bool = True
    use_router_lora: bool = True
    router_lora_rank: int = 24
    router_lora_scale: float = 1.0
    router_pass_split_b: bool = True

    # Pass-1+ LoopSwiGLU side-branch (core L24..35 only, 0 disables)
    loop_mlp_dim: int = 128

    # Per-pass Q-temperature & LayerScale_p (core L24..35 only)
    use_q_temp: bool = True
    use_layerscale_p: bool = True

    # IterAdaLN + horizon-conditioned LoRA scale
    use_iter_adaln: bool = True
    use_tau_lora_scale: bool = True

    # Per-layer mHC stream-mix deltas (L24..39: base [mix_hc=24] + scale [3] for attn & ffn)
    use_mhc_deltas: bool = True
    mhc_mix_dim: int = 24  # hc + hc + hc*hc = 4 + 4 + 16 = 24

    # Sparse-attention indexer weights_proj LoRA on core index-source layers
    indexer_layers: tuple[int, ...] = (24, 28, 32)
    indexer_lora_rank: int = 16
    indexer_weights_out: int = 64

    # Joint HaltProbe module (exported to halt.safetensors)
    use_halt_probe: bool = True

    def __post_init__(self) -> None:
        if self.core_start < 1 or self.core_end <= self.core_start:
            raise ValueError(
                f"invalid core range [{self.core_start}, {self.core_end})"
            )
        if self.core_end > self.num_layers:
            raise ValueError(
                f"core_end={self.core_end} exceeds num_layers={self.num_layers}"
            )
        if self.passes < 2:
            raise ValueError(f"passes must be >= 2, got {self.passes}")
        if self.entry_gate_mode != "rlt":
            raise ValueError(
                f"entry_gate_mode must be 'rlt' for v2, got {self.entry_gate_mode!r}"
            )
        if self.bora_blocks < 1:
            raise ValueError(f"bora_blocks must be >= 1, got {self.bora_blocks}")
        if self.loop_mlp_dim < 0:
            raise ValueError(f"loop_mlp_dim must be >= 0, got {self.loop_mlp_dim}")
        if self.coda_end is not None and not (self.core_end <= self.coda_end <= self.num_layers):
            raise ValueError(
                f"coda_end={self.coda_end} must lie in [{self.core_end}, {self.num_layers}]"
            )
        if frozenset(self.targets) not in FUSED_SAFE_V2_TARGET_SETS:
            bad = set(self.targets) & FORBIDDEN_V2_TARGETS
            if bad:
                raise ValueError(
                    f"v2 forbids kernel-defusing LoRA targets {sorted(bad)}"
                )
        if self.bora_blocks > 1:
            for site in self.targets:
                in_f, out_f = self.target_shapes(site)
                if in_f % self.bora_blocks != 0 or out_f % self.bora_blocks != 0:
                    raise ValueError(
                        f"site {site} ({in_f}, {out_f}) not divisible by "
                        f"bora_blocks={self.bora_blocks}"
                    )
        expected_mix = 2 * self.hc_mult + self.hc_mult * self.hc_mult
        if self.use_mhc_deltas and self.mhc_mix_dim != expected_mix:
            raise ValueError(
                f"mhc_mix_dim={self.mhc_mix_dim} != 2*hc + hc^2 ({expected_mix})"
            )
        for lid in self.indexer_layers:
            if not (self.core_start <= lid < self.core_end):
                raise ValueError(
                    f"indexer layer {lid} must lie in core [{self.core_start}, {self.core_end})"
                )

    @property
    def core_layers(self) -> list[int]:
        return list(range(self.core_start, self.core_end))

    @property
    def coda_layers(self) -> list[int]:
        end = self.num_layers if self.coda_end is None else int(self.coda_end)
        return list(range(self.core_end, end))

    @property
    def adapted_layers(self) -> list[int]:
        return self.core_layers + self.coda_layers

    @property
    def num_adapted_passes(self) -> int:
        return self.passes - 1

    def rank_for_layer(self, layer_id: int) -> int:
        return int(self.lora_ranks.get(layer_id, self.lora_rank))

    def has_indexer_lora(self, layer_id: int) -> bool:
        return self.indexer_lora_rank > 0 and layer_id in self.indexer_layers

    def target_shapes(self, site: str) -> tuple[int, int]:
        """Return ``(in_features, out_features)`` for a v2 LoRA target."""
        if site == "wq_a":
            return (self.hidden, self.wq_a_out)
        if site == "wq_b":
            return (self.wq_a_out, self.wq_b_out)
        if site == "wkv":
            return (self.hidden, self.wkv_out)
        if site == "wo_b":
            return (self.wo_b_in, self.hidden)
        if site in ("shexp_w1", "w1", "shexp_w3", "w3"):
            return (self.hidden, self.shexp_inter)
        if site in ("shexp_w2", "w2"):
            return (self.shexp_inter, self.hidden)
        raise ValueError(f"unsupported v2 LoRA target {site!r}")

    @classmethod
    def from_preset(
        cls, preset: str = "53m", *, use_router_lora: bool = True
    ) -> R6Config:
        """Build an exact DeepSeek-V4.1 R6 preset (``53m`` | ``41m`` | ``12m``)."""
        p = str(preset).lower().strip()
        if p == "12m":
            return cls(
                preset="12m",
                entry_rank=32,
                entry_swiglu=False,
                entry_ortho_inj=False,
                lora_rank=16,
                lora_ranks=default_dsv41_lora_ranks(early_rank=8, late_rank=24),
                bora_blocks=1,
                pass_split_b=False,
                loop_mlp_dim=0,
                use_router_lora=use_router_lora,
                router_lora_rank=8,
                router_pass_split_b=False,
                indexer_lora_rank=8,
                use_q_temp=False,
                use_layerscale_p=False,
                num_heads=64,
            )
        if p == "41m":
            return cls(
                preset="41m",
                entry_rank=64,
                entry_swiglu=True,
                entry_ortho_inj=True,
                lora_rank=32,
                lora_ranks=default_dsv41_lora_ranks(early_rank=16, late_rank=48),
                bora_blocks=4,
                pass_split_b=True,
                loop_mlp_dim=64,
                use_router_lora=use_router_lora,
                router_lora_rank=24,
                router_pass_split_b=True,
                indexer_lora_rank=16,
                use_q_temp=True,
                use_layerscale_p=True,
                num_heads=64,
            )
        if p == "53m":
            return cls(
                preset="53m",
                entry_rank=64,
                entry_swiglu=True,
                entry_ortho_inj=True,
                lora_rank=32,
                lora_ranks=default_dsv41_lora_ranks(early_rank=16, late_rank=48),
                bora_blocks=4,
                pass_split_b=True,
                loop_mlp_dim=128,
                use_router_lora=use_router_lora,
                router_lora_rank=24,
                router_pass_split_b=True,
                indexer_lora_rank=16,
                use_q_temp=True,
                use_layerscale_p=True,
                num_heads=64,
            )
        raise ValueError(
            f"unsupported preset {preset!r} (expected one of {SUPPORTED_PRESETS})"
        )

    @classmethod
    def dsv41_full(
        cls, *, preset: str = "53m", use_router_lora: bool = True
    ) -> R6Config:
        """Exact DeepSeek-V4.1 R6 production configuration (default ``53m``)."""
        return cls.from_preset(preset, use_router_lora=use_router_lora)

    @classmethod
    def synthetic_small(
        cls,
        *,
        preset: str = "53m",
        hidden: int = 64,
        hc_mult: int = 4,
        num_heads: int = 8,
        num_layers: int = 8,
        core_start: int = 2,
        core_end: int = 6,
        passes: int = 3,
        num_routed_experts: int = 16,
        top_k_experts: int = 2,
        entry_rank: int = 8,
        early_rank: int = 4,
        late_rank: int = 8,
        router_lora_rank: int = 4,
        use_router_lora: bool = True,
        indexer_layers: tuple[int, ...] = (2, 4),
        indexer_lora_rank: int = 4,
        indexer_weights_out: int = 8,
        bora_blocks: int | None = None,
        pass_split_b: bool | None = None,
        router_pass_split_b: bool | None = None,
        loop_mlp_dim: int | None = None,
        entry_swiglu: bool | None = None,
        entry_ortho_inj: bool | None = None,
        use_q_temp: bool | None = None,
        use_layerscale_p: bool | None = None,
    ) -> R6Config:
        """Scaled-down configuration matching ``53m``, ``41m``, or ``12m`` semantics."""
        p = str(preset).lower().strip()
        if p not in SUPPORTED_PRESETS:
            raise ValueError(
                f"unsupported preset {preset!r} (expected one of {SUPPORTED_PRESETS})"
            )
        is_12m = p == "12m"
        ranks = default_dsv41_lora_ranks(
            core_start=core_start,
            core_end=core_end,
            coda_end=num_layers,
            early_rank=early_rank,
            late_rank=late_rank,
            late_core_layers=max(1, (core_end - core_start) // 2),
        )
        eff_loop_mlp = (
            (0 if is_12m else (8 if p == "41m" else 16))
            if loop_mlp_dim is None
            else int(loop_mlp_dim)
        )
        return cls(
            preset=p,
            num_layers=num_layers,
            core_start=core_start,
            core_end=core_end,
            passes=passes,
            hidden=hidden,
            hc_mult=hc_mult,
            num_heads=num_heads,
            num_routed_experts=num_routed_experts,
            top_k_experts=top_k_experts,
            wq_a_out=hidden // 2,
            wkv_out=hidden // 4,
            wo_b_in=hidden,
            shexp_inter=hidden // 2,
            entry_rank=entry_rank,
            entry_swiglu=(not is_12m) if entry_swiglu is None else bool(entry_swiglu),
            entry_ortho_inj=(
                (not is_12m) if entry_ortho_inj is None else bool(entry_ortho_inj)
            ),
            lora_rank=late_rank,
            lora_ranks=ranks,
            bora_blocks=(1 if is_12m else 4) if bora_blocks is None else int(bora_blocks),
            pass_split_b=(not is_12m) if pass_split_b is None else bool(pass_split_b),
            router_lora_rank=router_lora_rank,
            use_router_lora=use_router_lora,
            router_pass_split_b=(
                (not is_12m)
                if router_pass_split_b is None
                else bool(router_pass_split_b)
            ),
            loop_mlp_dim=eff_loop_mlp,
            use_q_temp=(not is_12m) if use_q_temp is None else bool(use_q_temp),
            use_layerscale_p=(
                (not is_12m) if use_layerscale_p is None else bool(use_layerscale_p)
            ),
            mhc_mix_dim=2 * hc_mult + hc_mult * hc_mult,
            indexer_layers=indexer_layers,
            indexer_lora_rank=indexer_lora_rank,
            indexer_weights_out=indexer_weights_out,
        )


def count_r6_parameters(cfg: R6Config) -> dict[str, int]:
    """Exact analytic parameter count breakdown for an ``R6Config``."""
    num_entries = cfg.passes - 1
    d = cfg.hidden
    hc = cfg.hc_mult

    # Entry per pass: gs, a, [a_up], b, h_loop, norm_s, norm_a, pre_beta, tau_gs_delta
    entry_per_pass = (
        hc * d  # gs
        + (2 * d) * cfg.entry_rank  # a
        + ((2 * d) * cfg.entry_rank if cfg.entry_swiglu else 0)  # a_up
        + cfg.entry_rank * d  # b
        + hc * hc  # h_loop
        + d  # norm_s
        + d  # norm_a
        + hc  # pre_beta
        + hc * d  # tau_gs_delta
    )
    entry_total = num_entries * entry_per_pass

    def _lora_params_for_layers(layers: list[int], *, is_core: bool) -> int:
        total = 0
        n_b = num_entries if (is_core and cfg.pass_split_b) else 1
        for lid in layers:
            r = cfg.rank_for_layer(lid)
            sigma_params = (cfg.bora_blocks * cfg.bora_blocks * r) if cfg.bora_blocks > 1 else 0
            for site in cfg.targets:
                in_f, out_f = cfg.target_shapes(site)
                total += in_f * r + n_b * (r * out_f + sigma_params)
        return total

    core_lora = _lora_params_for_layers(cfg.core_layers, is_core=True)
    coda_lora = _lora_params_for_layers(cfg.coda_layers, is_core=False)

    # Per-pass distinct router_bias on core (p1..p{passes-1}), single on coda
    core_router_bias = (
        len(cfg.core_layers) * num_entries * cfg.num_routed_experts
        if cfg.use_router_bias
        else 0
    )
    coda_router_bias = (
        len(cfg.coda_layers) * cfg.num_routed_experts if cfg.use_router_bias else 0
    )
    if cfg.use_router_lora:
        n_rb = num_entries if cfg.router_pass_split_b else 1
        core_router_lora = len(cfg.core_layers) * (
            d * cfg.router_lora_rank + n_rb * cfg.router_lora_rank * cfg.num_routed_experts
        )
    else:
        core_router_lora = 0

    core_iter_adaln = len(cfg.core_layers) * (2 * d) if cfg.use_iter_adaln else 0
    coda_iter_adaln = len(cfg.coda_layers) * (2 * d) if cfg.use_iter_adaln else 0
    core_tau_scale = len(cfg.core_layers) * 2 if cfg.use_tau_lora_scale else 0

    mhc_per_layer = 2 * (cfg.mhc_mix_dim + 3) if cfg.use_mhc_deltas else 0
    core_mhc_deltas = len(cfg.core_layers) * mhc_per_layer
    coda_mhc_deltas = len(cfg.coda_layers) * mhc_per_layer

    core_indexer_lora = (
        len(cfg.indexer_layers) * (d + cfg.indexer_weights_out) * cfg.indexer_lora_rank
        if cfg.indexer_lora_rank > 0
        else 0
    )

    core_loop_mlp = (
        len(cfg.core_layers) * (3 * d * cfg.loop_mlp_dim)
        if cfg.loop_mlp_dim > 0
        else 0
    )
    core_q_temp = (
        len(cfg.core_layers) * num_entries * cfg.num_heads if cfg.use_q_temp else 0
    )
    core_layerscale = (
        len(cfg.core_layers) * num_entries * 2 if cfg.use_layerscale_p else 0
    )

    halt_probe = (d + 1) if cfg.use_halt_probe else 0

    core_total = (
        core_lora
        + core_router_bias
        + core_router_lora
        + core_iter_adaln
        + core_tau_scale
        + core_mhc_deltas
        + core_indexer_lora
        + core_loop_mlp
        + core_q_temp
        + core_layerscale
    )
    coda_total = coda_lora + coda_router_bias + coda_iter_adaln + coda_mhc_deltas
    grand_total = entry_total + halt_probe + core_total + coda_total

    return {
        "entry": entry_total,
        "halt_probe": halt_probe,
        "core_lora": core_lora,
        "coda_lora": coda_lora,
        "core_router_bias": core_router_bias,
        "coda_router_bias": coda_router_bias,
        "core_router_lora": core_router_lora,
        "core_iter_adaln": core_iter_adaln,
        "coda_iter_adaln": coda_iter_adaln,
        "core_tau_scale": core_tau_scale,
        "core_mhc_deltas": core_mhc_deltas,
        "coda_mhc_deltas": coda_mhc_deltas,
        "core_indexer_lora": core_indexer_lora,
        "core_loop_mlp": core_loop_mlp,
        "core_q_temp": core_q_temp,
        "core_layerscale": core_layerscale,
        "core_total": core_total,
        "coda_total": coda_total,
        "total": grand_total,
    }


def count_r5_baseline_parameters() -> dict[str, int]:
    """Exact parameter counts of ``R5-A@300`` (``sushi-dsv41-loop-v1``)."""
    d, hc, r_entry, r_lora = 5120, 4, 128, 16
    entry_per_pass = 2 * hc * d + (2 * d) * r_entry + r_entry * d  # gs, gm, a, b
    entry_total = 2 * entry_per_pass

    per_layer_sites = {
        "wq_a": (5120 + 1280) * r_lora,
        "wkv": (5120 + 512) * r_lora,
        "wq_b": (1280 + 32768) * r_lora,
        "wo_a": 8 * (4096 + 1024) * r_lora,
        "wo_b": (8192 + 5120) * r_lora,
        "shexp_w1": (5120 + 2304) * r_lora,
        "shexp_w3": (5120 + 2304) * r_lora,
        "shexp_w2": (2304 + 5120) * r_lora,
    }
    per_layer = sum(per_layer_sites.values())
    core_total = 12 * per_layer
    coda_total = 4 * per_layer
    lora_total = core_total + coda_total
    defusing_total = 16 * (
        per_layer_sites["wo_a"] + per_layer_sites["wq_b"] + per_layer_sites["shexp_w2"]
    )
    wo_a_wq_b_total = 16 * (per_layer_sites["wo_a"] + per_layer_sites["wq_b"])
    return {
        "entry": entry_total,
        "core_total": core_total,
        "coda_total": coda_total,
        "lora_total": lora_total,
        "wo_a_plus_wq_b": wo_a_wq_b_total,
        "defusing_sites_total": defusing_total,
        "total": entry_total + lora_total,
    }
