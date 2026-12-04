"""Exporter, loader, validator, and test-fixture CLI for ``sushi-dsv41-loop-v2``."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from r6_loop.config import (
    FORBIDDEN_V2_TARGETS,
    FUSED_SAFE_V2_TARGET_SETS,
    SUPPORTED_PRESETS,
    V2_ADAPTER_FORMAT,
    V2_FORMAT,
    V2_TARGETS,
    R6Config,
)
from r6_loop.model import R6LoopAdapter

_SITE_TO_KEY_PREFIX: dict[str, str] = {
    "wq_a": "attn.linears.wq_a",
    "wkv": "attn.linears.wkv",
    "wq_b": "attn.linears.wq_b",
    "wo_b": "attn.linears.wo_b",
    "shexp_w1": "ffn.shared_experts.w1",
    "w1": "ffn.shared_experts.w1",
    "shexp_w2": "ffn.shared_experts.w2",
    "w2": "ffn.shared_experts.w2",
    "shexp_w3": "ffn.shared_experts.w3",
    "w3": "ffn.shared_experts.w3",
}
_FUSED_SAFE_V2_TARGET_SETS: tuple[frozenset[str], ...] = FUSED_SAFE_V2_TARGET_SETS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256(path: Path, expected_hex: str | None, label: str) -> None:
    if not expected_hex:
        raise ValueError(f"{path}: missing required {label}")
    actual = sha256_file(path)
    if actual.lower() != expected_hex.lower():
        raise ValueError(
            f"{path}: {label} SHA-256 mismatch (expected {expected_hex}, got {actual})"
        )


def _to_fp32_cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _collect_entry_tensors(adapter: R6LoopAdapter) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for q in range(1, adapter.cfg.passes):
        entry = adapter.entries[f"p{q}"]
        pfx = f"entry.p{q}."
        out[f"{pfx}gs"] = _to_fp32_cpu(entry.gs)
        out[f"{pfx}a"] = _to_fp32_cpu(entry.a)
        if entry.a_up is not None:
            out[f"{pfx}a_up"] = _to_fp32_cpu(entry.a_up)
        out[f"{pfx}b"] = _to_fp32_cpu(entry.b)
        out[f"{pfx}h_loop"] = _to_fp32_cpu(entry.h_loop)
        out[f"{pfx}norm_s"] = _to_fp32_cpu(entry.norm_s)
        out[f"{pfx}norm_a"] = _to_fp32_cpu(entry.norm_a)
        out[f"{pfx}pre_beta"] = _to_fp32_cpu(entry.pre_beta)
        out[f"{pfx}tau_gs_delta"] = _to_fp32_cpu(entry.tau_gs_delta)
    return out


def _collect_halt_tensors(adapter: R6LoopAdapter) -> dict[str, torch.Tensor] | None:
    if adapter.halt_probe is None:
        return None
    return {
        "halt.proj_w": _to_fp32_cpu(adapter.halt_probe.proj_w),
        "halt.proj_b": _to_fp32_cpu(adapter.halt_probe.proj_b),
    }


def _collect_part_tensors(
    adapter: R6LoopAdapter, *, is_core: bool
) -> dict[str, torch.Tensor]:
    layer_dict = adapter.core_layers if is_core else adapter.coda_layers
    layer_ids = adapter.cfg.core_layers if is_core else adapter.cfg.coda_layers
    out: dict[str, torch.Tensor] = {}

    for lid in layer_ids:
        la = layer_dict[str(lid)]
        pfx = f"blocks.{lid}."
        for site in adapter.cfg.targets:
            sub = _SITE_TO_KEY_PREFIX[site]
            lora = la.loras[site]
            out[f"{pfx}{sub}.lora_a"] = _to_fp32_cpu(lora.lora_a)
            if lora.pass_lora_b is not None:
                for q in range(1, adapter.cfg.passes):
                    out[f"{pfx}{sub}.p{q}.lora_b"] = _to_fp32_cpu(
                        lora.pass_lora_b[f"p{q}"]
                    )
                if lora.pass_bora_sigma is not None:
                    for q in range(1, adapter.cfg.passes):
                        out[f"{pfx}{sub}.p{q}.bora_sigma"] = _to_fp32_cpu(
                            lora.pass_bora_sigma[f"p{q}"]
                        )
            else:
                assert lora.lora_b is not None
                out[f"{pfx}{sub}.lora_b"] = _to_fp32_cpu(lora.lora_b)
                if lora.bora_sigma is not None:
                    out[f"{pfx}{sub}.bora_sigma"] = _to_fp32_cpu(lora.bora_sigma)

        # Per-pass distinct router_bias on core (p1..p{passes-1}); single on coda
        if la.router.pass_router_biases is not None:
            for q in range(1, adapter.cfg.passes):
                out[f"{pfx}ffn.gate.p{q}.router_bias"] = _to_fp32_cpu(
                    la.router.pass_router_biases[f"p{q}"]
                )
        elif la.router.router_bias is not None:
            out[f"{pfx}ffn.gate.router_bias"] = _to_fp32_cpu(la.router.router_bias)

        if la.router.lora_a is not None:
            out[f"{pfx}ffn.gate.lora_a"] = _to_fp32_cpu(la.router.lora_a)
            if la.router.pass_lora_b is not None:
                for q in range(1, adapter.cfg.passes):
                    out[f"{pfx}ffn.gate.p{q}.lora_b"] = _to_fp32_cpu(
                        la.router.pass_lora_b[f"p{q}"]
                    )
            elif la.router.lora_b is not None:
                out[f"{pfx}ffn.gate.lora_b"] = _to_fp32_cpu(la.router.lora_b)

        if la.attn_norm is not None:
            out[f"{pfx}attn_norm.delta_weight"] = _to_fp32_cpu(la.attn_norm.delta_weight)
        if la.ffn_norm is not None:
            out[f"{pfx}ffn_norm.delta_weight"] = _to_fp32_cpu(la.ffn_norm.delta_weight)

        if la.mhc is not None:
            out[f"{pfx}mhc.attn_base_delta"] = _to_fp32_cpu(la.mhc.attn_base_delta)
            out[f"{pfx}mhc.attn_scale_delta"] = _to_fp32_cpu(la.mhc.attn_scale_delta)
            out[f"{pfx}mhc.ffn_base_delta"] = _to_fp32_cpu(la.mhc.ffn_base_delta)
            out[f"{pfx}mhc.ffn_scale_delta"] = _to_fp32_cpu(la.mhc.ffn_scale_delta)

        if la.indexer_lora is not None:
            assert la.indexer_lora.lora_b is not None
            out[f"{pfx}attn.indexer.weights_proj.lora_a"] = _to_fp32_cpu(
                la.indexer_lora.lora_a
            )
            out[f"{pfx}attn.indexer.weights_proj.lora_b"] = _to_fp32_cpu(
                la.indexer_lora.lora_b
            )

        if la.loop_mlp is not None:
            out[f"{pfx}loop_mlp.w_gate"] = _to_fp32_cpu(la.loop_mlp.w_gate)
            out[f"{pfx}loop_mlp.w_up"] = _to_fp32_cpu(la.loop_mlp.w_up)
            out[f"{pfx}loop_mlp.w_down"] = _to_fp32_cpu(la.loop_mlp.w_down)

        if la.pass_q_temp is not None:
            for q in range(1, adapter.cfg.passes):
                out[f"{pfx}attn.p{q}.q_temp"] = _to_fp32_cpu(la.pass_q_temp[f"p{q}"])

        if la.pass_layerscale is not None:
            for q in range(1, adapter.cfg.passes):
                out[f"{pfx}p{q}.layerscale"] = _to_fp32_cpu(
                    la.pass_layerscale[f"p{q}"]
                )

        if la.tau_lora_scale is not None:
            out[f"{pfx}tau_lora_scale"] = _to_fp32_cpu(la.tau_lora_scale)

    return out


def export_v2_bundle(
    adapter: R6LoopAdapter,
    export_dir: str | Path,
    *,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an ``R6LoopAdapter`` to a ``sushi-dsv41-loop-v2`` directory."""
    out_dir = Path(export_dir)
    core_dir = out_dir / "core"
    coda_dir = out_dir / "coda"
    core_dir.mkdir(parents=True, exist_ok=True)
    coda_dir.mkdir(parents=True, exist_ok=True)

    cfg = adapter.cfg

    # 1. entry.safetensors
    entry_path = out_dir / "entry.safetensors"
    entry_tensors = _collect_entry_tensors(adapter)
    save_safetensors(entry_tensors, str(entry_path))
    entry_sha = sha256_file(entry_path)

    # 2. Optional halt.safetensors
    halt_tensors = _collect_halt_tensors(adapter)
    halt_sha: str | None = None
    if halt_tensors is not None:
        halt_path = out_dir / "halt.safetensors"
        save_safetensors(halt_tensors, str(halt_path))
        halt_sha = sha256_file(halt_path)

    # 3. core/adapter.safetensors + adapter_config.json
    core_st = core_dir / "adapter.safetensors"
    core_tensors = _collect_part_tensors(adapter, is_core=True)
    save_safetensors(core_tensors, str(core_st))
    core_sha = sha256_file(core_st)

    core_ranks = {str(lid): cfg.rank_for_layer(lid) for lid in cfg.core_layers}
    core_cfg = {
        "format": V2_ADAPTER_FORMAT,
        "preset": str(cfg.preset),
        "adapter_sha256": core_sha,
        "rank": cfg.lora_rank,
        "lora_ranks": core_ranks,
        "alpha": float(cfg.lora_rank) * float(cfg.lora_scale),
        "lora_scale": float(cfg.lora_scale),
        "adapter_layers": list(cfg.core_layers),
        "targets": list(cfg.targets),
        "bora_blocks": int(cfg.bora_blocks),
        "pass_split_b": bool(cfg.pass_split_b),
        "router_bias": bool(cfg.use_router_bias),
        "per_pass_router_bias": bool(cfg.use_router_bias),
        "router_lora": bool(cfg.use_router_lora),
        "router_lora_rank": int(cfg.router_lora_rank) if cfg.use_router_lora else 0,
        "router_lora_scale": float(cfg.router_lora_scale),
        "router_pass_split_b": bool(cfg.router_pass_split_b),
        "num_routed_experts": int(cfg.num_routed_experts),
        "loop_mlp_dim": int(cfg.loop_mlp_dim),
        "use_q_temp": bool(cfg.use_q_temp),
        "use_layerscale_p": bool(cfg.use_layerscale_p),
        "num_heads": int(cfg.num_heads),
        "iter_adaln": bool(cfg.use_iter_adaln),
        "mhc_deltas": bool(cfg.use_mhc_deltas),
        "mhc_mix_dim": int(cfg.mhc_mix_dim),
        "indexer_layers": list(cfg.indexer_layers),
        "indexer_lora_rank": int(cfg.indexer_lora_rank),
        "indexer_weights_out": int(cfg.indexer_weights_out),
        "tau_lora_scale": bool(cfg.use_tau_lora_scale),
    }
    (core_dir / "adapter_config.json").write_text(
        json.dumps(core_cfg, indent=2) + "\n"
    )

    # 4. coda/adapter.safetensors + adapter_config.json
    coda_st = coda_dir / "adapter.safetensors"
    coda_tensors = _collect_part_tensors(adapter, is_core=False)
    save_safetensors(coda_tensors, str(coda_st))
    coda_sha = sha256_file(coda_st)

    coda_ranks = {str(lid): cfg.rank_for_layer(lid) for lid in cfg.coda_layers}
    coda_cfg = {
        "format": V2_ADAPTER_FORMAT,
        "preset": str(cfg.preset),
        "adapter_sha256": coda_sha,
        "rank": cfg.lora_rank,
        "lora_ranks": coda_ranks,
        "alpha": float(cfg.lora_rank) * float(cfg.lora_scale),
        "lora_scale": float(cfg.lora_scale),
        "adapter_layers": list(cfg.coda_layers),
        "targets": list(cfg.targets),
        "bora_blocks": int(cfg.bora_blocks),
        "pass_split_b": False,
        "router_bias": bool(cfg.use_router_bias),
        "per_pass_router_bias": False,
        "router_lora": False,
        "router_lora_rank": 0,
        "router_lora_scale": float(cfg.router_lora_scale),
        "router_pass_split_b": False,
        "num_routed_experts": int(cfg.num_routed_experts),
        "loop_mlp_dim": 0,
        "use_q_temp": False,
        "use_layerscale_p": False,
        "num_heads": int(cfg.num_heads),
        "iter_adaln": bool(cfg.use_iter_adaln),
        "mhc_deltas": bool(cfg.use_mhc_deltas),
        "mhc_mix_dim": int(cfg.mhc_mix_dim),
        "tau_lora_scale": False,
    }
    (coda_dir / "adapter_config.json").write_text(
        json.dumps(coda_cfg, indent=2) + "\n"
    )

    # 5. loop.json manifest
    zero_gates = {
        f"p{q}": bool(
            torch.count_nonzero(entry_tensors[f"entry.p{q}.gs"]) == 0
            and torch.count_nonzero(entry_tensors[f"entry.p{q}.b"]) == 0
            and torch.count_nonzero(entry_tensors[f"entry.p{q}.tau_gs_delta"]) == 0
        )
        for q in range(1, cfg.passes)
    }
    all_ranks = {str(lid): cfg.rank_for_layer(lid) for lid in cfg.adapted_layers}
    manifest: dict[str, Any] = {
        "format": V2_FORMAT,
        "preset": str(cfg.preset),
        "core": [int(cfg.core_start), int(cfg.core_end)],
        "coda": [int(lid) for lid in cfg.coda_layers],
        "passes": int(cfg.passes),
        "entry_rank": int(cfg.entry_rank),
        "hidden": int(cfg.hidden),
        "hc_mult": int(cfg.hc_mult),
        "num_heads": int(cfg.num_heads),
        "lora_rank": int(cfg.lora_rank),
        "lora_ranks": all_ranks,
        "lora_scale": float(cfg.lora_scale),
        "control": bool(cfg.control),
        "entry_gate_mode": str(cfg.entry_gate_mode),
        "entry_gs_bias": float(cfg.entry_gs_bias),
        "entry_sinkhorn_iters": int(cfg.entry_sinkhorn_iters),
        "entry_swiglu": bool(cfg.entry_swiglu),
        "entry_ortho_inj": bool(cfg.entry_ortho_inj),
        "bora_blocks": int(cfg.bora_blocks),
        "pass_split_b": bool(cfg.pass_split_b),
        "router_lora_rank": int(cfg.router_lora_rank) if cfg.use_router_lora else 0,
        "router_lora_scale": float(cfg.router_lora_scale),
        "router_pass_split_b": bool(cfg.router_pass_split_b),
        "num_routed_experts": int(cfg.num_routed_experts),
        "loop_mlp_dim": int(cfg.loop_mlp_dim),
        "use_q_temp": bool(cfg.use_q_temp),
        "use_layerscale_p": bool(cfg.use_layerscale_p),
        "mhc_deltas": bool(cfg.use_mhc_deltas),
        "mhc_mix_dim": int(cfg.mhc_mix_dim),
        "indexer_layers": [int(x) for x in cfg.indexer_layers],
        "indexer_lora_rank": int(cfg.indexer_lora_rank),
        "indexer_weights_out": int(cfg.indexer_weights_out),
        "zero_gates": zero_gates,
        "entry_sha256": entry_sha,
        "adapters": {
            "core": {
                "layers": [int(lid) for lid in cfg.core_layers],
                "adapter_sha256": core_sha,
                "targets": list(cfg.targets),
                "bora_blocks": int(cfg.bora_blocks),
                "pass_split_b": bool(cfg.pass_split_b),
                "router_bias": bool(cfg.use_router_bias),
                "per_pass_router_bias": bool(cfg.use_router_bias),
                "router_lora": bool(cfg.use_router_lora),
                "router_pass_split_b": bool(cfg.router_pass_split_b),
                "loop_mlp_dim": int(cfg.loop_mlp_dim),
                "use_q_temp": bool(cfg.use_q_temp),
                "use_layerscale_p": bool(cfg.use_layerscale_p),
                "iter_adaln": bool(cfg.use_iter_adaln),
                "mhc_deltas": bool(cfg.use_mhc_deltas),
                "indexer_layers": [int(x) for x in cfg.indexer_layers],
                "tau_lora_scale": bool(cfg.use_tau_lora_scale),
            },
            "coda": {
                "layers": [int(lid) for lid in cfg.coda_layers],
                "adapter_sha256": coda_sha,
                "targets": list(cfg.targets),
                "bora_blocks": int(cfg.bora_blocks),
                "pass_split_b": False,
                "router_bias": bool(cfg.use_router_bias),
                "per_pass_router_bias": False,
                "router_lora": False,
                "router_pass_split_b": False,
                "loop_mlp_dim": 0,
                "use_q_temp": False,
                "use_layerscale_p": False,
                "iter_adaln": bool(cfg.use_iter_adaln),
                "mhc_deltas": bool(cfg.use_mhc_deltas),
                "tau_lora_scale": False,
            },
        },
        "entry": (
            "RLT convex gate (with optional OrthoInj & SwiGLU a_up) + "
            "Birkhoff 4x4 Sinkhorn(iters=10) + learnable norm_s/norm_a + "
            "pre_beta + tau horizon conditioning + zero-saddle B=0 delta (no gm)"
        ),
    }
    if halt_sha is not None:
        manifest["halt_sha256"] = halt_sha
    if source is not None:
        manifest["source"] = source

    (out_dir / "loop.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_v2_bundle(export_dir: str | Path) -> dict[str, Any]:
    """Strictly validate a ``sushi-dsv41-loop-v2`` directory (53m / 41m / 12m)."""
    root = Path(export_dir)
    loop_json_path = root / "loop.json"
    if not loop_json_path.is_file():
        raise FileNotFoundError(f"missing {loop_json_path}")
    meta = json.loads(loop_json_path.read_text())

    if meta.get("format") != V2_FORMAT:
        raise ValueError(f"expected format={V2_FORMAT!r}, got {meta.get('format')!r}")
    if meta.get("entry_gate_mode") != "rlt":
        raise ValueError(
            f"expected entry_gate_mode='rlt', got {meta.get('entry_gate_mode')!r}"
        )

    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    coda_layers = [int(x) for x in meta["coda"]]
    core_layers = list(range(core_start, core_end))
    passes = int(meta["passes"])
    hidden = int(meta["hidden"])
    hc = int(meta["hc_mult"])
    num_heads = int(meta.get("num_heads", 64))
    entry_rank = int(meta["entry_rank"])
    entry_swiglu = bool(meta.get("entry_swiglu", False))
    bora_blocks = int(meta.get("bora_blocks", 1))
    pass_split_b = bool(meta.get("pass_split_b", False))
    router_pass_split_b = bool(meta.get("router_pass_split_b", False))
    loop_mlp_dim = int(meta.get("loop_mlp_dim", 0))
    use_q_temp = bool(meta.get("use_q_temp", False))
    use_layerscale_p = bool(meta.get("use_layerscale_p", False))
    lora_ranks = {int(k): int(v) for k, v in (meta.get("lora_ranks") or {}).items()}
    num_experts = int(meta.get("num_routed_experts", 384))
    router_lora_rank = int(meta.get("router_lora_rank", 0))
    mhc_mix_dim = int(meta.get("mhc_mix_dim", 2 * hc + hc * hc))
    indexer_layers = [int(x) for x in meta.get("indexer_layers", [])]
    indexer_lora_rank = int(meta.get("indexer_lora_rank", 8))
    indexer_weights_out = int(meta.get("indexer_weights_out", 64))

    # 1. Verify entry.safetensors
    entry_path = root / "entry.safetensors"
    _verify_sha256(entry_path, meta.get("entry_sha256"), "entry_sha256")
    et = load_safetensors(str(entry_path))
    for q in range(1, passes):
        expected_entry: dict[str, tuple[int, ...]] = {
            f"entry.p{q}.gs": (hc, hidden),
            f"entry.p{q}.a": (2 * hidden, entry_rank),
            f"entry.p{q}.b": (entry_rank, hidden),
            f"entry.p{q}.h_loop": (hc, hc),
            f"entry.p{q}.norm_s": (hidden,),
            f"entry.p{q}.norm_a": (hidden,),
            f"entry.p{q}.pre_beta": (hc,),
            f"entry.p{q}.tau_gs_delta": (hc, hidden),
        }
        if entry_swiglu:
            expected_entry[f"entry.p{q}.a_up"] = (2 * hidden, entry_rank)
        if f"entry.p{q}.gm" in et:
            raise ValueError(
                f"v2 entry.safetensors must NOT contain v1 double-gate key entry.p{q}.gm"
            )
        for key, shape in expected_entry.items():
            if key not in et:
                raise ValueError(f"missing entry tensor {key}")
            t = et[key]
            if t.dtype != torch.float32:
                raise ValueError(f"{key} dtype {t.dtype} != torch.float32")
            if tuple(t.shape) != shape:
                raise ValueError(f"{key} shape {tuple(t.shape)} != expected {shape}")
            if not torch.isfinite(t).all():
                raise ValueError(f"{key} contains non-finite values")

    total_params = sum(t.numel() for t in et.values())

    # 2. Verify optional halt.safetensors
    halt_path = root / "halt.safetensors"
    halt_sha = meta.get("halt_sha256")
    if halt_path.is_file() or halt_sha:
        if not halt_path.is_file():
            raise FileNotFoundError(
                f"{root}: loop.json specifies halt_sha256 but halt.safetensors is missing"
            )
        _verify_sha256(halt_path, halt_sha, "halt_sha256")
        ht = load_safetensors(str(halt_path))
        for key, shape in (
            ("halt.proj_w", (hidden, 1)),
            ("halt.proj_b", (1,)),
        ):
            if key not in ht:
                raise ValueError(f"halt.safetensors missing {key}")
            t = ht[key]
            if t.dtype != torch.float32:
                raise ValueError(f"{key} dtype {t.dtype} != torch.float32")
            if tuple(t.shape) != shape:
                raise ValueError(f"{key} shape {tuple(t.shape)} != expected {shape}")
            if not torch.isfinite(t).all():
                raise ValueError(f"{key} contains non-finite values")
        total_params += sum(t.numel() for t in ht.values())

    # 3. Verify core & coda adapters
    adapters_meta = meta["adapters"]
    for part, layers, is_core in (
        ("core", core_layers, True),
        ("coda", coda_layers, False),
    ):
        part_meta = adapters_meta[part]
        part_targets = list(part_meta["targets"])
        if frozenset(part_targets) not in _FUSED_SAFE_V2_TARGET_SETS:
            bad_targets = set(part_targets) & FORBIDDEN_V2_TARGETS
            if bad_targets:
                raise ValueError(f"{part} declares forbidden targets {sorted(bad_targets)}")
            raise ValueError(
                f"{part} targets {part_targets} != expected supported v2 target set"
            )
        uses_w2_set = any(t in ("wq_b", "shexp_w2", "w2") for t in part_targets)
        forb_substrings = (
            (".wo_a.", ".shared_experts.w1.", ".shared_experts.w3.", ".shexp_w1.", ".shexp_w3.")
            if uses_w2_set
            else (".wo_a.", ".wq_b.", ".shared_experts.w2.", ".shexp_w2.")
        )
        part_dir = root / part
        st_path = part_dir / "adapter.safetensors"
        _verify_sha256(st_path, part_meta.get("adapter_sha256"), f"{part}.adapter_sha256")
        acfg = json.loads((part_dir / "adapter_config.json").read_text())
        if acfg.get("adapter_sha256") != part_meta.get("adapter_sha256"):
            raise ValueError(f"{part}/adapter_config.json SHA-256 disagrees with loop.json")
        tensors = load_safetensors(str(st_path))

        for k, t in tensors.items():
            if any(forb in k for forb in forb_substrings):
                raise ValueError(f"{part}: forbidden kernel-defusing tensor {k}")
            if t.dtype != torch.float32:
                raise ValueError(f"{part}: {k} dtype {t.dtype} != torch.float32")
            if not torch.isfinite(t).all():
                raise ValueError(f"{part}: {k} contains non-finite values")

        split_b_here = is_core and pass_split_b
        for lid in layers:
            r = lora_ranks.get(lid, int(meta["lora_rank"]))
            pfx = f"blocks.{lid}."
            for site in part_targets:
                sub = _SITE_TO_KEY_PREFIX[site]
                ka = f"{pfx}{sub}.lora_a"
                if ka not in tensors or tensors[ka].shape[1] != r:
                    raise ValueError(f"{part}: missing or bad rank on {ka}")
                if split_b_here:
                    for q in range(1, passes):
                        kb = f"{pfx}{sub}.p{q}.lora_b"
                        if kb not in tensors or tensors[kb].shape[0] != r:
                            raise ValueError(f"{part}: missing or bad rank on {kb}")
                        if bora_blocks > 1:
                            ks = f"{pfx}{sub}.p{q}.bora_sigma"
                            if ks not in tensors or tuple(tensors[ks].shape) != (
                                bora_blocks,
                                bora_blocks,
                                r,
                            ):
                                raise ValueError(f"{part}: invalid or missing {ks}")
                else:
                    kb = f"{pfx}{sub}.lora_b"
                    if kb not in tensors or tensors[kb].shape[0] != r:
                        raise ValueError(f"{part}: missing or bad rank on {kb}")
                    if bora_blocks > 1:
                        ks = f"{pfx}{sub}.bora_sigma"
                        if ks not in tensors or tuple(tensors[ks].shape) != (
                            bora_blocks,
                            bora_blocks,
                            r,
                        ):
                            raise ValueError(f"{part}: invalid or missing {ks}")

            if part_meta.get("router_bias", True):
                if is_core and part_meta.get("per_pass_router_bias", True):
                    for q in range(1, passes):
                        k = f"{pfx}ffn.gate.p{q}.router_bias"
                        if k not in tensors or tuple(tensors[k].shape) != (num_experts,):
                            raise ValueError(f"{part}: invalid or missing {k}")
                else:
                    k = f"{pfx}ffn.gate.router_bias"
                    if k not in tensors or tuple(tensors[k].shape) != (num_experts,):
                        raise ValueError(f"{part}: invalid or missing {k}")
            if is_core and part_meta.get("router_lora", False):
                ka = f"{pfx}ffn.gate.lora_a"
                if ka not in tensors or tuple(tensors[ka].shape) != (
                    hidden,
                    router_lora_rank,
                ):
                    raise ValueError(f"{part}: invalid or missing {ka}")
                if router_pass_split_b:
                    for q in range(1, passes):
                        kb = f"{pfx}ffn.gate.p{q}.lora_b"
                        if kb not in tensors or tuple(tensors[kb].shape) != (
                            router_lora_rank,
                            num_experts,
                        ):
                            raise ValueError(f"{part}: invalid or missing {kb}")
                else:
                    kb = f"{pfx}ffn.gate.lora_b"
                    if kb not in tensors or tuple(tensors[kb].shape) != (
                        router_lora_rank,
                        num_experts,
                    ):
                        raise ValueError(f"{part}: invalid or missing {kb}")
            if part_meta.get("iter_adaln", True):
                for nk in (
                    f"{pfx}attn_norm.delta_weight",
                    f"{pfx}ffn_norm.delta_weight",
                ):
                    if nk not in tensors or tuple(tensors[nk].shape) != (hidden,):
                        raise ValueError(f"{part}: invalid or missing {nk}")
            if part_meta.get("mhc_deltas", False):
                for mk, expected_shape in (
                    (f"{pfx}mhc.attn_base_delta", (mhc_mix_dim,)),
                    (f"{pfx}mhc.attn_scale_delta", (3,)),
                    (f"{pfx}mhc.ffn_base_delta", (mhc_mix_dim,)),
                    (f"{pfx}mhc.ffn_scale_delta", (3,)),
                ):
                    if mk not in tensors or tuple(tensors[mk].shape) != expected_shape:
                        raise ValueError(f"{part}: invalid or missing {mk}")
            if is_core and lid in indexer_layers and indexer_lora_rank > 0:
                ka = f"{pfx}attn.indexer.weights_proj.lora_a"
                kb = f"{pfx}attn.indexer.weights_proj.lora_b"
                if ka not in tensors or kb not in tensors:
                    raise ValueError(f"{part}: missing indexer LoRA {ka}/{kb}")
                if tuple(tensors[ka].shape) != (hidden, indexer_lora_rank) or tuple(
                    tensors[kb].shape
                ) != (indexer_lora_rank, indexer_weights_out):
                    raise ValueError(
                        f"{part}: indexer LoRA shape mismatch on layer {lid}"
                    )
            if is_core and loop_mlp_dim > 0:
                for lk, expected_shape in (
                    (f"{pfx}loop_mlp.w_gate", (hidden, loop_mlp_dim)),
                    (f"{pfx}loop_mlp.w_up", (hidden, loop_mlp_dim)),
                    (f"{pfx}loop_mlp.w_down", (loop_mlp_dim, hidden)),
                ):
                    if lk not in tensors or tuple(tensors[lk].shape) != expected_shape:
                        raise ValueError(f"{part}: invalid or missing {lk}")
            if is_core and use_q_temp:
                for q in range(1, passes):
                    qk = f"{pfx}attn.p{q}.q_temp"
                    if qk not in tensors or tuple(tensors[qk].shape) != (num_heads,):
                        raise ValueError(f"{part}: invalid or missing {qk}")
            if is_core and use_layerscale_p:
                for q in range(1, passes):
                    lsk = f"{pfx}p{q}.layerscale"
                    if lsk not in tensors or tuple(tensors[lsk].shape) != (2,):
                        raise ValueError(f"{part}: invalid or missing {lsk}")
            if is_core and part_meta.get("tau_lora_scale", True):
                tk = f"{pfx}tau_lora_scale"
                if tk not in tensors or tuple(tensors[tk].shape) != (2,):
                    raise ValueError(f"{part}: invalid or missing {tk}")
        total_params += sum(t.numel() for t in tensors.values())

    return {
        "valid": True,
        "format": V2_FORMAT,
        "preset": meta.get("preset", "12m"),
        "total_params": total_params,
        "entry_sha256": meta["entry_sha256"],
        "halt_sha256": halt_sha,
        "core_sha256": adapters_meta["core"]["adapter_sha256"],
        "coda_sha256": adapters_meta["coda"]["adapter_sha256"],
    }


def load_v2_bundle(export_dir: str | Path) -> R6LoopAdapter:
    """Validate and reload a ``sushi-dsv41-loop-v2`` directory into an ``R6LoopAdapter``."""
    validate_v2_bundle(export_dir)
    root = Path(export_dir)
    meta = json.loads((root / "loop.json").read_text())

    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    coda_layers = [int(x) for x in meta["coda"]]
    coda_end = max(coda_layers) + 1 if coda_layers else core_end
    num_layers = max(int(meta.get("num_layers", 0)), coda_end)

    core_tensors = load_safetensors(str(root / "core" / "adapter.safetensors"))
    coda_tensors = load_safetensors(str(root / "coda" / "adapter.safetensors"))
    entry_tensors = load_safetensors(str(root / "entry.safetensors"))
    halt_path = root / "halt.safetensors"
    halt_tensors = load_safetensors(str(halt_path)) if halt_path.is_file() else None

    pass_split_b = bool(meta.get("pass_split_b", False))
    b_suffix = ".p1.lora_b" if pass_split_b else ".lora_b"
    sample_lid = core_start
    wq_a_out = int(core_tensors[f"blocks.{sample_lid}.attn.linears.wq_a{b_suffix}"].shape[1])
    wq_b_key = f"blocks.{sample_lid}.attn.linears.wq_b{b_suffix}"
    wq_b_out = int(core_tensors[wq_b_key].shape[1]) if wq_b_key in core_tensors else int(meta.get("num_heads", 64)) * 512
    wkv_out = int(core_tensors[f"blocks.{sample_lid}.attn.linears.wkv{b_suffix}"].shape[1])
    wo_b_in = int(core_tensors[f"blocks.{sample_lid}.attn.linears.wo_b.lora_a"].shape[0])
    w1_key = f"blocks.{sample_lid}.ffn.shared_experts.w1{b_suffix}"
    w3_key = f"blocks.{sample_lid}.ffn.shared_experts.w3{b_suffix}"
    w2_a_key = f"blocks.{sample_lid}.ffn.shared_experts.w2.lora_a"
    if w1_key in core_tensors:
        shexp_inter = int(core_tensors[w1_key].shape[1])
    elif w3_key in core_tensors:
        shexp_inter = int(core_tensors[w3_key].shape[1])
    elif w2_a_key in core_tensors:
        shexp_inter = int(core_tensors[w2_a_key].shape[0])
    else:
        raise KeyError(
            f"cannot infer shexp_inter: none of {w1_key}, {w3_key}, {w2_a_key} found in core/adapter.safetensors"
        )

    core_meta = meta["adapters"]["core"]
    hc_mult = int(meta["hc_mult"])
    cfg = R6Config(
        preset=str(meta.get("preset", "12m")),
        num_layers=num_layers,
        core_start=core_start,
        core_end=core_end,
        coda_end=coda_end,
        passes=int(meta["passes"]),
        hidden=int(meta["hidden"]),
        hc_mult=hc_mult,
        num_heads=int(meta.get("num_heads", 64)),
        num_routed_experts=int(meta.get("num_routed_experts", 384)),
        wq_a_out=wq_a_out,
        wq_b_out=wq_b_out,
        wkv_out=wkv_out,
        wo_b_in=wo_b_in,
        shexp_inter=shexp_inter,
        entry_rank=int(meta["entry_rank"]),
        entry_gate_mode=str(meta["entry_gate_mode"]),
        entry_gs_bias=float(meta["entry_gs_bias"]),
        entry_sinkhorn_iters=int(meta.get("entry_sinkhorn_iters", 10)),
        entry_swiglu=bool(meta.get("entry_swiglu", False)),
        entry_ortho_inj=bool(meta.get("entry_ortho_inj", False)),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        lora_ranks={int(k): int(v) for k, v in meta["lora_ranks"].items()},
        targets=tuple(core_meta["targets"]),
        bora_blocks=int(meta.get("bora_blocks", 1)),
        pass_split_b=pass_split_b,
        control=bool(meta.get("control", False)),
        use_router_bias=bool(core_meta.get("router_bias", True)),
        use_router_lora=bool(core_meta.get("router_lora", False)),
        router_lora_rank=int(meta.get("router_lora_rank", 8)),
        router_lora_scale=float(meta.get("router_lora_scale", 1.0)),
        router_pass_split_b=bool(meta.get("router_pass_split_b", False)),
        loop_mlp_dim=int(meta.get("loop_mlp_dim", 0)),
        use_q_temp=bool(meta.get("use_q_temp", False)),
        use_layerscale_p=bool(meta.get("use_layerscale_p", False)),
        use_iter_adaln=bool(core_meta.get("iter_adaln", True)),
        use_tau_lora_scale=bool(core_meta.get("tau_lora_scale", True)),
        use_mhc_deltas=bool(meta.get("mhc_deltas", core_meta.get("mhc_deltas", False))),
        mhc_mix_dim=int(meta.get("mhc_mix_dim", 2 * hc_mult + hc_mult * hc_mult)),
        indexer_layers=tuple(int(x) for x in meta.get("indexer_layers", ())),
        indexer_lora_rank=int(meta.get("indexer_lora_rank", 8)),
        indexer_weights_out=int(meta.get("indexer_weights_out", 64)),
        use_halt_probe=halt_tensors is not None,
    )

    adapter = R6LoopAdapter(cfg)
    with torch.no_grad():
        for q in range(1, cfg.passes):
            entry = adapter.entries[f"p{q}"]
            pfx = f"entry.p{q}."
            entry.gs.copy_(entry_tensors[f"{pfx}gs"])
            entry.a.copy_(entry_tensors[f"{pfx}a"])
            if entry.a_up is not None:
                entry.a_up.copy_(entry_tensors[f"{pfx}a_up"])
            entry.b.copy_(entry_tensors[f"{pfx}b"])
            entry.h_loop.copy_(entry_tensors[f"{pfx}h_loop"])
            entry.norm_s.copy_(entry_tensors[f"{pfx}norm_s"])
            entry.norm_a.copy_(entry_tensors[f"{pfx}norm_a"])
            entry.pre_beta.copy_(entry_tensors[f"{pfx}pre_beta"])
            entry.tau_gs_delta.copy_(entry_tensors[f"{pfx}tau_gs_delta"])

        if adapter.halt_probe is not None and halt_tensors is not None:
            adapter.halt_probe.proj_w.copy_(halt_tensors["halt.proj_w"])
            adapter.halt_probe.proj_b.copy_(halt_tensors["halt.proj_b"])

        for layer_dict, layer_ids, tensors in (
            (adapter.core_layers, cfg.core_layers, core_tensors),
            (adapter.coda_layers, cfg.coda_layers, coda_tensors),
        ):
            for lid in layer_ids:
                la = layer_dict[str(lid)]
                pfx = f"blocks.{lid}."
                for site in cfg.targets:
                    sub = _SITE_TO_KEY_PREFIX[site]
                    lora = la.loras[site]
                    lora.lora_a.copy_(tensors[f"{pfx}{sub}.lora_a"])
                    if lora.pass_lora_b is not None:
                        for q in range(1, cfg.passes):
                            lora.pass_lora_b[f"p{q}"].copy_(
                                tensors[f"{pfx}{sub}.p{q}.lora_b"]
                            )
                        if lora.pass_bora_sigma is not None:
                            for q in range(1, cfg.passes):
                                lora.pass_bora_sigma[f"p{q}"].copy_(
                                    tensors[f"{pfx}{sub}.p{q}.bora_sigma"]
                                )
                    else:
                        assert lora.lora_b is not None
                        lora.lora_b.copy_(tensors[f"{pfx}{sub}.lora_b"])
                        if lora.bora_sigma is not None:
                            lora.bora_sigma.copy_(tensors[f"{pfx}{sub}.bora_sigma"])

                if la.router.pass_router_biases is not None:
                    for q in range(1, cfg.passes):
                        la.router.pass_router_biases[f"p{q}"].copy_(
                            tensors[f"{pfx}ffn.gate.p{q}.router_bias"]
                        )
                elif la.router.router_bias is not None:
                    la.router.router_bias.copy_(tensors[f"{pfx}ffn.gate.router_bias"])

                if la.router.lora_a is not None:
                    la.router.lora_a.copy_(tensors[f"{pfx}ffn.gate.lora_a"])
                    if la.router.pass_lora_b is not None:
                        for q in range(1, cfg.passes):
                            la.router.pass_lora_b[f"p{q}"].copy_(
                                tensors[f"{pfx}ffn.gate.p{q}.lora_b"]
                            )
                    elif la.router.lora_b is not None:
                        la.router.lora_b.copy_(tensors[f"{pfx}ffn.gate.lora_b"])

                if la.attn_norm is not None:
                    la.attn_norm.delta_weight.copy_(
                        tensors[f"{pfx}attn_norm.delta_weight"]
                    )
                if la.ffn_norm is not None:
                    la.ffn_norm.delta_weight.copy_(
                        tensors[f"{pfx}ffn_norm.delta_weight"]
                    )
                if la.mhc is not None:
                    la.mhc.attn_base_delta.copy_(tensors[f"{pfx}mhc.attn_base_delta"])
                    la.mhc.attn_scale_delta.copy_(tensors[f"{pfx}mhc.attn_scale_delta"])
                    la.mhc.ffn_base_delta.copy_(tensors[f"{pfx}mhc.ffn_base_delta"])
                    la.mhc.ffn_scale_delta.copy_(tensors[f"{pfx}mhc.ffn_scale_delta"])
                if la.indexer_lora is not None:
                    assert la.indexer_lora.lora_b is not None
                    la.indexer_lora.lora_a.copy_(
                        tensors[f"{pfx}attn.indexer.weights_proj.lora_a"]
                    )
                    la.indexer_lora.lora_b.copy_(
                        tensors[f"{pfx}attn.indexer.weights_proj.lora_b"]
                    )
                if la.loop_mlp is not None:
                    la.loop_mlp.w_gate.copy_(tensors[f"{pfx}loop_mlp.w_gate"])
                    la.loop_mlp.w_up.copy_(tensors[f"{pfx}loop_mlp.w_up"])
                    la.loop_mlp.w_down.copy_(tensors[f"{pfx}loop_mlp.w_down"])
                if la.pass_q_temp is not None:
                    for q in range(1, cfg.passes):
                        la.pass_q_temp[f"p{q}"].copy_(
                            tensors[f"{pfx}attn.p{q}.q_temp"]
                        )
                if la.pass_layerscale is not None:
                    for q in range(1, cfg.passes):
                        la.pass_layerscale[f"p{q}"].copy_(
                            tensors[f"{pfx}p{q}.layerscale"]
                        )
                if la.tau_lora_scale is not None:
                    la.tau_lora_scale.copy_(tensors[f"{pfx}tau_lora_scale"])

    return adapter


def make_test_fixture(
    out_dir: str | Path,
    *,
    preset: str = "53m",
    full_dims: bool = False,
    seed: int = 42,
    nonzero: bool = True,
) -> dict[str, Any]:
    """Write a valid ``sushi-dsv41-loop-v2`` test fixture for cross-testing."""
    torch.manual_seed(seed)
    cfg = (
        R6Config.from_preset(preset)
        if full_dims
        else R6Config.synthetic_small(preset=preset)
    )
    adapter = R6LoopAdapter(cfg)
    if nonzero:
        with torch.no_grad():
            for p in adapter.parameters():
                p.add_(torch.randn_like(p) * 0.01)
    manifest = export_v2_bundle(
        adapter,
        out_dir,
        source={
            "run": f"r6_{preset}_test_fixture",
            "step": 0,
            "full_dims": full_dims,
        },
    )
    validate_v2_bundle(out_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export, validate, or generate test fixtures for sushi-dsv41-loop-v2."
    )
    parser.add_argument(
        "--make-test-fixture",
        type=Path,
        default=None,
        help="Output directory to write a valid sushi-dsv41-loop-v2 test fixture.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=SUPPORTED_PRESETS,
        default="53m",
        help="R6 preset for --make-test-fixture (53m|41m|12m, default: 53m).",
    )
    parser.add_argument(
        "--full-dims",
        action="store_true",
        help="Use full DeepSeek-V4.1 dimensions (hidden=5120, L24..39) for --make-test-fixture.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for fixture generation."
    )
    parser.add_argument(
        "--validate",
        type=Path,
        default=None,
        help="Validate an existing sushi-dsv41-loop-v2 bundle directory.",
    )
    args = parser.parse_args(argv)

    if args.make_test_fixture is None and args.validate is None:
        parser.error("specify --make-test-fixture <dir> and/or --validate <dir>")

    if args.make_test_fixture is not None:
        manifest = make_test_fixture(
            args.make_test_fixture,
            preset=args.preset,
            full_dims=args.full_dims,
            seed=args.seed,
        )
        print(
            f"Wrote sushi-dsv41-loop-v2 ({manifest['preset']}) fixture to "
            f"{args.make_test_fixture} (hidden={manifest['hidden']}, "
            f"entry_sha256={manifest['entry_sha256'][:12]}...)"
        )

    if args.validate is not None:
        summary = validate_v2_bundle(args.validate)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
