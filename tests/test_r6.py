"""Comprehensive unit tests proving all R6-53M / 41M / 12M (sushi-dsv41-loop-v2) invariants."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from r6_loop import (
    V2_FORMAT,
    V2_TARGETS,
    AdapterEMA,
    FAMOLossBalancer,
    HaltProbe,
    IterAdaLN,
    LoRAMuonOptimizer,
    LoopSwiGLU,
    R6Config,
    R6LoopAdapter,
    SyntheticLoopBackbone,
    adaptive_loop_cd_hidden,
    allocate_gora_ranks,
    apply_activation_jitter,
    bora_lora_delta,
    build_r6_param_groups,
    clip_grad_norm_by_group,
    compute_gspo_shaped_advantages,
    compute_topk_expert_overlap,
    count_r5_baseline_parameters,
    count_r6_parameters,
    deep_supervision_loss,
    difficulty_weighted_ce_loss,
    entry_apply_v2,
    export_v2_bundle,
    gspo_sequence_loss,
    halt_probe_loss,
    length_calibration_metrics,
    load_v2_bundle,
    newton_schulz_5,
    opdvr_cross_loop_loss,
    redi_critical_token_loss,
    rld_update_norm_loss,
    rltt_sapo_loss,
    rms,
    routing_complementarity_loss,
    selective_entropy_kl_loss,
    sinkhorn_birkhoff,
    stopping_guard_loss,
    validate_v2_bundle,
)
from r6_loop.export_v2 import main as export_cli_main


def _load_script_module(filename: str, mod_name: str):
    script_path = Path(__file__).resolve().parent.parent / "scripts" / filename
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_small_setup(seed: int = 1234, *, preset: str = "53m"):
    torch.manual_seed(seed)
    cfg = R6Config.synthetic_small(preset=preset)
    backbone = SyntheticLoopBackbone(cfg, vocab_size=64)
    backbone.freeze_backbone()
    adapter = R6LoopAdapter(cfg)
    input_ids = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))
    return cfg, backbone, adapter, input_ids, targets


# ---------------------------------------------------------------------------
# 1. Exact parameter budgets for 12m / 41m / 53m presets vs R5-A@300
# ---------------------------------------------------------------------------


def test_exact_parameter_budgets_all_three_presets():
    r5 = count_r5_baseline_parameters()
    assert r5["total"] == 35_405_824
    assert r5["wo_a_plus_wq_b"] == 19_202_048

    expected_totals = {
        "12m": 12_208_033,
        "41m": 41_633_745,
        "53m": 53_430_225,
    }
    for preset, expected in expected_totals.items():
        cfg = R6Config.from_preset(preset)
        counts = count_r6_parameters(cfg)
        assert counts["total"] == expected, f"{preset}: {counts['total']} != {expected}"
        # Instantiate the real full-dim DeepSeek-V4.1 module and verify down to 1 param!
        adapter = R6LoopAdapter(cfg)
        assert adapter.total_parameters() == expected
        assert tuple(cfg.targets) == V2_TARGETS
        for forbidden in ("wo_a", "wq_b", "shexp_w2"):
            assert forbidden not in cfg.targets

    # Verify exact component breakdown on 53m vs 41m
    c41 = count_r6_parameters(R6Config.from_preset("41m"))
    c53 = count_r6_parameters(R6Config.from_preset("53m"))
    assert c41["core_loop_mlp"] == 11_796_480
    assert c53["core_loop_mlp"] == 23_592_960
    assert c53["total"] - c41["total"] == 11_796_480
    assert c53["core_q_temp"] == 1_536
    assert c53["core_layerscale"] == 48
    assert c53["core_indexer_lora"] == 248_832
    assert c53["core_router_lora"] == 1_695_744


# ---------------------------------------------------------------------------
# 2. BoRA identity equivalence, SwiGLU Entry + OrthoInj, LoopSwiGLU, q_temp, LayerScale_p
# ---------------------------------------------------------------------------


def test_bora_identity_and_block_diagonal_equivalence():
    torch.manual_seed(17)
    t, in_f, out_f, r, b = 6, 32, 24, 8, 4
    x = torch.randn(t, in_f)
    a = torch.randn(in_f, r) * 0.1
    b_mat = torch.randn(r, out_f) * 0.1

    # All-ones sigma reduces BoRA bit-for-bit to standard LoRA (x @ A) @ B
    sigma_ones = torch.ones((b, b, r), dtype=torch.float32)
    y_bora_ones = bora_lora_delta(x, a, b_mat, sigma_ones, bora_blocks=b, scale=2.0)
    y_std = ((x @ a) @ b_mat) * 2.0
    assert torch.allclose(y_bora_ones, y_std, atol=1e-5)

    # Identity sigma (init) equals exact block-diagonal LoRA y_i = (x_i @ A_i) @ B_i
    sigma_eye = torch.eye(b, dtype=torch.float32)[:, :, None].expand(b, b, r).clone()
    y_bora_eye = bora_lora_delta(x, a, b_mat, sigma_eye, bora_blocks=b, scale=2.0)
    blocks = []
    in_blk, out_blk = in_f // b, out_f // b
    for i in range(b):
        xi = x[:, i * in_blk : (i + 1) * in_blk]
        ai = a[i * in_blk : (i + 1) * in_blk, :]
        bi = b_mat[:, i * out_blk : (i + 1) * out_blk]
        blocks.append(((xi @ ai) @ bi) * 2.0)
    y_block_diag = torch.cat(blocks, dim=-1)
    assert torch.allclose(y_bora_eye, y_block_diag, atol=1e-5)

    # Non-diagonal sigma strictly mixes across blocks
    sigma_mix = sigma_eye + 0.3 * torch.randn(b, b, r)
    y_bora_mix = bora_lora_delta(x, a, b_mat, sigma_mix, bora_blocks=b, scale=2.0)
    assert (y_bora_mix - y_bora_eye).abs().max().item() > 1e-3


def test_swiglu_entry_ortho_inj_and_multiplicative_iter_adaln():
    torch.manual_seed(5)
    t, hc, d, r = 4, 4, 16, 8
    anchor = torch.randn(t, hc, d)
    s = torch.randn(t, hc, d)
    anchor_pre = torch.randn(t, hc)
    s_pre = torch.randn(t, hc)
    gs = torch.zeros((hc, d))
    a = torch.randn(2 * d, r) * 0.2
    a_up = torch.randn(2 * d, r) * 0.2
    b = torch.zeros(r, d)
    h_loop = torch.eye(hc) * 4.0
    norm_s = torch.ones(d)
    norm_a = torch.ones(d)
    pre_beta = torch.full((hc,), -4.0)
    tau_gs_delta = torch.zeros(hc, d)

    # OrthoInj: when b=0, (out - anchor) / alpha is strictly orthogonal to anchor!
    out_ortho, _ = entry_apply_v2(
        anchor,
        s,
        anchor_pre,
        s_pre,
        gs=gs,
        a=a,
        a_up=a_up,
        b=b,
        h_loop=h_loop,
        norm_s=norm_s,
        norm_a=norm_a,
        pre_beta=pre_beta,
        tau_gs_delta=tau_gs_delta,
        tau=1.0,
        entry_swiglu=True,
        entry_ortho_inj=True,
        gs_bias=-3.0,
    )
    injected = out_ortho - anchor  # == alpha * s_orth (since alpha is scalar-constant here)
    dot = (injected * anchor).sum(dim=-1)
    assert dot.abs().max().item() < 1e-5

    # SwiGLU delta exact check when gs -> -100 (alpha -> 0) and b != 0
    b_nz = torch.randn(r, d) * 0.2
    out_swi, _ = entry_apply_v2(
        anchor,
        s,
        anchor_pre,
        s_pre,
        gs=torch.full((hc, d), -100.0),
        a=a,
        a_up=a_up,
        b=b_nz,
        h_loop=h_loop,
        norm_s=norm_s,
        norm_a=norm_a,
        pre_beta=torch.full((hc,), -100.0),
        tau_gs_delta=tau_gs_delta,
        tau=1.0,
        entry_swiglu=True,
        entry_ortho_inj=True,
        gs_bias=-3.0,
    )
    pair = torch.cat((s / rms(s), anchor / rms(anchor)), dim=-1)
    expected_delta = (F.silu(pair @ a) * (pair @ a_up)) @ b_nz
    assert torch.allclose(out_swi - anchor, expected_delta, atol=1e-5)

    # Multiplicative IterAdaLN: w = w_base * (1.0 + delta_weight)
    adaln = IterAdaLN(d)
    base_w = torch.randn(d) + 1.5
    with torch.no_grad():
        adaln.delta_weight.fill_(0.25)
    x = torch.randn(2, 4, d)
    y = adaln.apply_rms_norm(x, base_w, active=True, zero=False)
    inv_rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
    assert torch.allclose(y, x * inv_rms * (base_w * 1.25), atol=1e-6)


def test_loop_swiglu_q_temp_layerscale_and_adaptive_loop_cd():
    # LoopSwiGLU standalone check
    torch.manual_seed(33)
    mlp = LoopSwiGLU(hidden=32, d_mid=16)
    x = torch.randn(2, 6, 32)
    assert mlp(x, active=False) is None
    assert mlp(x, active=True, zero=True) is None
    assert torch.allclose(mlp(x, active=True), torch.zeros_like(x))
    with torch.no_grad():
        mlp.w_down.normal_(std=0.1)
    expected = (F.silu(x @ mlp.w_gate) * (x @ mlp.w_up)) @ mlp.w_down
    assert torch.allclose(mlp(x, active=True), expected, atol=1e-5)

    # q_temp and layerscale_p independently differentiate Pass 1 vs Pass 2
    cfg, backbone, adapter, input_ids, _ = _make_small_setup(seed=34, preset="53m")
    base_out = backbone(input_ids, adapter=adapter, depth=3)

    first_core = adapter.core_layers[str(cfg.core_layers[0])]
    assert first_core.pass_q_temp is not None and first_core.pass_layerscale is not None
    with torch.no_grad():
        first_core.pass_q_temp["p2"].fill_(0.8)
    qt_out = backbone(input_ids, adapter=adapter, depth=3)
    # Pass 0 & Pass 1 unchanged, Pass 2 changed!
    assert torch.equal(base_out.pass_states[0], qt_out.pass_states[0])
    assert torch.equal(base_out.pass_states[1], qt_out.pass_states[1])
    assert (base_out.pass_states[2] - qt_out.pass_states[2]).abs().max().item() > 1e-4

    with torch.no_grad():
        first_core.pass_q_temp["p2"].zero_()
        first_core.pass_layerscale["p2"].copy_(torch.tensor([0.5, -0.3]))
    ls_out = backbone(input_ids, adapter=adapter, depth=3)
    assert torch.equal(base_out.pass_states[1], ls_out.pass_states[1])
    assert (base_out.pass_states[2] - ls_out.pass_states[2]).abs().max().item() > 1e-4

    # adaptive_loop_cd_hidden: RMS preservation, 1-p_halt scaling, Pass-2 oscillation damping
    s0 = torch.randn(2, 6, 4, 16)
    step1 = torch.randn_like(s0) * 0.4
    s1 = s0 + step1
    s2_same = s1 + step1 * 0.8  # consistent direction
    s2_osc = s1 - step1 * 0.8  # oscillating reversal!

    out_same = adaptive_loop_cd_hidden(s2_same, s1, s_prev2=s0, base_omega=0.6, osc_damping=0.7)
    out_osc = adaptive_loop_cd_hidden(s2_osc, s1, s_prev2=s0, base_omega=0.6, osc_damping=0.7)
    # Per-(token, stream) RMS preserved
    assert torch.allclose(rms(out_same), rms(s2_same), atol=1e-5)
    assert torch.allclose(rms(out_osc), rms(s2_osc), atol=1e-5)
    # Oscillation damping strictly shrinks contrast push compared to undamped
    out_osc_nodamp = adaptive_loop_cd_hidden(s2_osc, s1, s_prev2=None, base_omega=0.6)
    assert (out_osc - s2_osc).norm() < (out_osc_nodamp - s2_osc).norm()
    # halt_prob=1.0 suppresses contrast push completely
    out_halted = adaptive_loop_cd_hidden(
        s2_same, s1, base_omega=0.6, halt_prob=torch.ones(2, 6)
    )
    assert torch.allclose(out_halted, s2_same, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Bitwise T=1 & Gate-0 zero=True identity (on full 53m preset!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["12m", "53m"])
def test_bitwise_t1_and_gate0_zero_identity(preset: str):
    _, backbone, adapter, input_ids, _ = _make_small_setup(seed=7, preset=preset)

    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(torch.randn_like(p) * 0.25)

    stock = backbone(input_ids, adapter=None, depth=1)
    t1_with_adapter = backbone(input_ids, adapter=adapter, depth=1)
    assert torch.equal(stock.logits, t1_with_adapter.logits)

    t2_zero = backbone(input_ids, adapter=adapter, depth=2, zero=True)
    t3_zero = backbone(input_ids, adapter=adapter, depth=3, zero=True)
    assert torch.equal(stock.logits, t2_zero.logits)
    assert torch.equal(stock.logits, t3_zero.logits)


# ---------------------------------------------------------------------------
# 4. Zero-saddle step-0 & step-1 gradients on EVERY 53m trainable tensor
# ---------------------------------------------------------------------------


def test_zero_saddle_step0_and_step1_gradients_53m():
    cfg, backbone, adapter, input_ids, targets = _make_small_setup(seed=42, preset="53m")

    out = backbone(
        input_ids,
        adapter=adapter,
        depth=3,
        return_deep_supervision=True,
        return_teacher_logits=True,
    )
    assert out.teacher_logits is not None and out.halt_logits is not None
    nll_p0 = F.cross_entropy(
        out.teacher_logits.reshape(-1, out.teacher_logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    nll_final = F.cross_entropy(
        out.logits.detach().reshape(-1, out.logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    synth_p0 = nll_p0 + torch.linspace(0.0, 1.0, targets.numel()).reshape(targets.shape)
    loss0 = deep_supervision_loss(out.pass_logits, targets) + halt_probe_loss(
        out.halt_logits, synth_p0, nll_final, min_gain=0.05
    )
    loss0.backward()

    # Step-0 non-zero checks across all zero-saddle tensors (incl. LoopSwiGLU w_down, q_temp, layerscale, pass-split B)
    for lid_str, la in adapter.core_layers.items():
        assert la.loop_mlp is not None
        assert la.loop_mlp.w_down.grad is not None and la.loop_mlp.w_down.grad.abs().max().item() > 0.0
        assert la.pass_q_temp is not None and la.pass_layerscale is not None
        for q in range(1, cfg.passes):
            assert la.pass_q_temp[f"p{q}"].grad.abs().max().item() > 0.0
            assert la.pass_layerscale[f"p{q}"].grad.abs().max().item() > 0.0
            for site in cfg.targets:
                pb = la.loras[site].pass_lora_b[f"p{q}"]
                assert pb.grad is not None and pb.grad.abs().max().item() > 0.0
            assert la.router.pass_lora_b[f"p{q}"].grad.abs().max().item() > 0.0

    # After 1 AdamW step -> 100% of ALL 53m parameters (including a_up, bora_sigma, w_gate, w_up, lora_a)
    # must have strictly non-zero finite gradients!
    opt = torch.optim.AdamW(build_r6_param_groups(adapter))
    opt.step()
    opt.zero_grad(set_to_none=True)

    out1 = backbone(
        input_ids,
        adapter=adapter,
        depth=3,
        return_deep_supervision=True,
        return_teacher_logits=True,
    )
    assert out1.halt_logits is not None
    loss1 = deep_supervision_loss(out1.pass_logits, targets) + halt_probe_loss(
        out1.halt_logits, synth_p0, nll_final, min_gain=0.05
    )
    loss1.backward()

    for name, p in adapter.named_parameters():
        assert p.grad is not None, f"step-1 missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"step-1 non-finite grad on {name}"
        assert p.grad.abs().max().item() > 0.0, f"step-1 zero grad on {name}"


# ---------------------------------------------------------------------------
# 5. LoRAMuon (Newton-Schulz 5), FAMO, and GoRA rank allocator
# ---------------------------------------------------------------------------


def test_lora_muon_famo_and_gora():
    # Newton-Schulz 5 produces near-orthonormal singular values on tall & wide matrices
    torch.manual_seed(88)
    for shape in ((16, 8), (8, 24)):
        g = torch.randn(*shape)
        ortho = newton_schulz_5(g, steps=5)
        assert ortho.shape == shape and torch.isfinite(ortho).all()
        svals = torch.linalg.svdvals(ortho)
        assert svals.min().item() > 0.65 and svals.max().item() < 1.35

    # LoRAMuonOptimizer runs cleanly across all 53m param types and reduces loss
    _, backbone, adapter, input_ids, targets = _make_small_setup(seed=89, preset="53m")
    opt = LoRAMuonOptimizer(adapter, lr_lora_a=3e-4, lr_lora_b=3e-3, lr_muon_2d=3e-3, lr_adamw_1d=5e-3)
    modes = {g["name"]: g["mode"] for g in opt.param_groups}
    assert modes["lora_muon_a"] == "lora_muon"
    assert modes["lora_muon_b"] == "lora_muon"
    assert modes["muon_2d"] == "muon"
    assert modes["adamw_1d"] == "adamw"

    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        out = backbone(input_ids, adapter=adapter, depth=3, return_deep_supervision=True)
        loss = deep_supervision_loss(out.pass_logits, targets)
        losses.append(loss.item())
        loss.backward()
        opt.step()
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0]
    for p in adapter.parameters():
        assert torch.isfinite(p).all()

    # FAMOLossBalancer: O(1) update shifts weight toward slower-improving task
    famo = FAMOLossBalancer(num_losses=3, lr=0.2)
    w0 = famo.weights().clone()
    assert torch.allclose(w0, torch.full((3,), 1.0 / 3.0))
    # Task 0 improved strongly (2.0 -> 1.0), Task 2 stalled (2.0 -> 2.0)
    w1 = famo.update([2.0, 2.0, 2.0], [1.0, 1.8, 2.0])
    assert math.isclose(w1.sum().item(), 1.0, rel_tol=1e-5)
    assert w1[2].item() > w1[0].item()
    wl = famo.weighted_loss([torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0)])
    assert torch.isfinite(wl)

    # GoRA rank allocation: exact budget, bounds, divisibility, sensitivity ordering
    scores = {f"L{i}": float(i + 1) ** 2 for i in range(8)}
    ranks = allocate_gora_ranks(
        scores, total_rank_budget=192, min_rank=8, max_rank=48, multiple_of=4
    )
    assert sum(ranks.values()) == 192
    assert all(8 <= r <= 48 and r % 4 == 0 for r in ranks.values())
    assert ranks["L7"] > ranks["L0"]


# ---------------------------------------------------------------------------
# 6. REDI, OPDVR, RLTT+SAPO+Dr.GRPO+LUFFY, and RLD losses
# ---------------------------------------------------------------------------


def test_redi_opdvr_rltt_sapo_and_rld_losses():
    torch.manual_seed(123)
    b, t, v = 2, 10, 32

    # REDI: non-critical negative tokens get EXACT ZERO grad; critical neg tokens get opposite sign
    logits = torch.randn(b, t, v, requires_grad=True)
    targets = torch.randint(0, v, (b, t))
    is_pos = torch.tensor([1, 0], dtype=torch.bool)
    crit_mask = torch.zeros(b, t)
    crit_mask[1, 3:6] = 1.0  # critical error span only on negative trace tokens 3..5

    redi, r_stats = redi_critical_token_loss(
        logits, targets, is_pos, crit_mask, neg_alpha=0.2, return_stats=True
    )
    assert torch.isfinite(redi)
    assert r_stats["neg_critical_tokens"] == 3.0
    redi.backward()
    assert logits.grad is not None
    # Non-critical tokens of negative sample (row 1, outside 3..5) must have EXACT zero grad!
    assert logits.grad[1, :3].abs().max().item() == 0.0
    assert logits.grad[1, 6:].abs().max().item() == 0.0
    # Critical tokens of negative sample (row 1, 3..5) push target logit DOWN (positive grad on target logit)
    for pos_idx in range(3, 6):
        tgt = int(targets[1, pos_idx].item())
        assert logits.grad[1, pos_idx, tgt].item() > 0.0

    # OPDVR: zero when student matches sparse top-K teacher, positive with grad when mismatched
    k = 8
    t_logits_full = torch.randn(b, t, v)
    t_lp_full = F.log_softmax(t_logits_full, dim=-1)
    t_vals, t_ids = torch.topk(t_lp_full, k=k, dim=-1)

    s_match = t_logits_full.clone().detach().requires_grad_(True)
    l_match = opdvr_cross_loop_loss(s_match, t_ids, t_vals)
    assert l_match.item() < 1e-5

    s_diff = torch.randn(b, t, v, requires_grad=True)
    l_diff, op_stats = opdvr_cross_loop_loss(s_diff, t_ids, t_vals, return_stats=True)
    assert l_diff.item() > 0.0 and op_stats["active_frac"] > 0.5
    l_diff.backward()
    assert s_diff.grad is not None and s_diff.grad.abs().max().item() > 0.0

    # RLTT + SAPO + Dr.GRPO + LUFFY
    g = 4
    old_lp = -torch.rand(g, t) - 0.5
    ref_lp = old_lp - 0.01 * torch.randn(g, t)
    p1_lp = (old_lp + 0.02 * torch.randn(g, t)).detach().requires_grad_(True)
    p2_lp = (old_lp + 0.02 * torch.randn(g, t)).detach().requires_grad_(True)
    rewards_t2 = torch.tensor([1.0, 1.0, 0.0, 0.0])
    rewards_t1_mean = torch.tensor([0.25, 0.75, 0.5, 0.0])
    mask = torch.ones(g, t)
    mask[:, -2:] = 0.0
    is_off = torch.tensor([False, True, False, True])

    rl_loss, rl_stats = rltt_sapo_loss(
        p2_lp,
        old_lp,
        rewards_t2,
        rewards_t1_mean,
        mask,
        pass_logprobs=[p1_lp, p2_lp],
        is_off_policy=is_off,
        tau_pos=1.0,
        tau_neg=1.05,
        luffy_beta=0.1,
        ref_logprobs=ref_lp,
        kl_beta=0.01,
        return_stats=True,
    )
    assert torch.isfinite(rl_loss) and math.isfinite(rl_stats["mean_ratio"])
    rl_loss.backward()
    assert p1_lp.grad is not None and p2_lp.grad is not None
    assert p1_lp.grad[:, :-2].abs().max().item() > 0.0
    assert p2_lp.grad[:, -2:].abs().max().item() == 0.0

    # RLD update-norm regularizer
    s0 = torch.randn(2, 6, 4, 16)
    s0_n = s0 / s0.reshape(2, 6, -1).norm(dim=-1, keepdim=True).unsqueeze(-1)
    # Safe band [0.05, 0.60]: rel update = 0.25 -> exact 0 loss
    s_safe = s0_n + 0.25 * torch.randn_like(s0_n)
    # Normalize exact diff norm to 0.25
    d_safe = s_safe - s0_n
    d_safe = d_safe * (0.25 / d_safe.reshape(2, 6, -1).norm(dim=-1, keepdim=True).unsqueeze(-1))
    assert rld_update_norm_loss([s0_n, s0_n + d_safe], floor=0.05, ceiling=0.60).item() == 0.0
    # Collapse (0.005 < 0.05) and divergence (1.2 > 0.60) both penalized
    s_collapse = (s0_n + d_safe * 0.02).detach().requires_grad_(True)
    l_col = rld_update_norm_loss([s0_n, s_collapse], floor=0.05, ceiling=0.60)
    assert l_col.item() > 0.0
    l_col.backward()
    assert s_collapse.grad is not None and s_collapse.grad.abs().max().item() > 0.0
    s_div = (s0_n + d_safe * 5.0).detach().requires_grad_(True)
    assert rld_update_norm_loss([s0_n, s_div], floor=0.05, ceiling=0.60).item() > 0.0


# ---------------------------------------------------------------------------
# 7. Existing core invariants: Birkhoff, Horizon, Routing, Difficulty CE, Halt, EMA, GSPO
# ---------------------------------------------------------------------------


def test_birkhoff_horizon_routing_and_core_losses():
    torch.manual_seed(99)
    for logits in (
        torch.eye(4) * 4.0,
        torch.zeros(4, 4),
        torch.randn(4, 4) * 0.5,
        torch.randn(4, 4) * 1.0,
    ):
        h = sinkhorn_birkhoff(logits, iters=10)
        assert (h > 0.0).all()
        assert torch.allclose(h.sum(dim=-1), torch.ones(4), atol=1e-4)
        assert torch.allclose(h.sum(dim=-2), torch.ones(4), atol=1e-4)
        assert torch.linalg.matrix_norm(h, ord=2).item() <= 1.0001

    # Horizon differentiation T=2 vs T=3
    _, backbone, adapter, input_ids, _ = _make_small_setup(seed=11, preset="53m")
    with torch.no_grad():
        adapter.entries["p1"].tau_gs_delta.fill_(1.5)
    out_t2 = backbone(input_ids, adapter=adapter, depth=2)
    out_t3 = backbone(input_ids, adapter=adapter, depth=3)
    assert torch.equal(out_t2.pass_states[0], out_t3.pass_states[0])
    assert (out_t2.pass_states[1] - out_t3.pass_states[1]).abs().max().item() > 1e-4

    # Routing diversity reduces Pass-0/Pass-1 overlap in 10 steps
    cfg_r, bb_r, ad_r, ids_r, _ = _make_small_setup(seed=101, preset="53m")
    opt_r = torch.optim.AdamW(ad_r.parameters(), lr=5e-2)
    with torch.no_grad():
        o0 = bb_r(ids_r, adapter=ad_r, depth=2)
        l0 = routing_complementarity_loss(o0.pass_router_logits, target_overlap=0.05).item()
        ov0 = sum(
            compute_topk_expert_overlap(o0.pass_router_logits[0][lid], o0.pass_router_logits[1][lid], top_k=cfg_r.top_k_experts)
            for lid in cfg_r.core_layers
        ) / len(cfg_r.core_layers)
    for _ in range(10):
        opt_r.zero_grad(set_to_none=True)
        o = bb_r(ids_r, adapter=ad_r, depth=2)
        routing_complementarity_loss(o.pass_router_logits, target_overlap=0.05).backward()
        opt_r.step()
    with torch.no_grad():
        o1 = bb_r(ids_r, adapter=ad_r, depth=2)
        l1 = routing_complementarity_loss(o1.pass_router_logits, target_overlap=0.05).item()
        ov1 = sum(
            compute_topk_expert_overlap(o1.pass_router_logits[0][lid], o1.pass_router_logits[1][lid], top_k=cfg_r.top_k_experts)
            for lid in cfg_r.core_layers
        ) / len(cfg_r.core_layers)
    assert l1 < l0 * 0.5 and ov1 < ov0

    # Difficulty-weighted CE, HaltProbe (zero grad to s0), EMA, selective KL, stop guard, jitter, GSPO
    logits = torch.randn(2, 10, 32, requires_grad=True)
    targets = torch.randint(0, 32, (2, 10))
    targets[:, :2] = -100
    t_nll = torch.full((2, 10), 0.05)
    t_nll[:, 6:] = 5.0
    dw = difficulty_weighted_ce_loss(logits, targets, t_nll, gamma=0.75)
    dw.backward()
    assert logits.grad[:, 6:].norm(dim=-1).mean() > logits.grad[:, 2:6].norm(dim=-1).mean() * 1.5

    probe = HaltProbe(hidden=16)
    s0 = torch.randn(2, 10, 4, 16, requires_grad=True)
    hl = halt_probe_loss(probe(s0, detach_input=True), torch.linspace(0, 2, 20).reshape(2, 10), torch.zeros(2, 10))
    hl.backward()
    assert s0.grad is None and probe.proj_w.grad.abs().max().item() > 0.0

    ema = AdapterEMA(ad_r, decay=0.9)
    init_gs = ad_r.entries["p1"].gs.detach().clone()
    with torch.no_grad():
        ad_r.entries["p1"].gs.fill_(10.0)
    ema.update()
    with ema.swap_into(ad_r):
        assert torch.allclose(ad_r.entries["p1"].gs, 0.9 * init_gs + 0.1 * 10.0)
    assert torch.allclose(ad_r.entries["p1"].gs, torch.full_like(ad_r.entries["p1"].gs, 10.0))

    # Selective KL + stop guard + jitter + GSPO sanity
    teacher = torch.zeros(2, 10, 32)
    teacher[:, :5, 0] = 12.0
    _, kstats = selective_entropy_kl_loss(
        logits.detach(),
        teacher,
        entropy_threshold=1.2,
        entropy_temp=0.25,
        return_stats=True,
    )
    assert kstats["low_entropy_mean_weight"] > 0.90 and kstats["high_entropy_mean_weight"] < 0.15
    assert stopping_guard_loss(torch.zeros(1, 4, 32), torch.zeros(1, 4, 32), [1, 2]).item() == 0.0
    assert length_calibration_metrics(torch.zeros(1, 4, 32), torch.zeros(1, 4, 32), [1])["stop_prob_ratio"] > 0.9
    anc = torch.randn(2, 8, 4, 32) * 2.0
    assert torch.equal(apply_activation_jitter(anc, training=False), anc)
    adv = compute_gspo_shaped_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]), t1_outcome_rewards=torch.tensor([0.0, 1.0, 0.0, 0.0]))
    plp = (-torch.rand(4, 8) - 0.5).requires_grad_(True)
    gl = gspo_sequence_loss(plp, plp.detach() - 0.001, adv, torch.ones(4, 8))
    gl.backward()
    assert torch.isfinite(gl) and plp.grad.abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# 8. Export, validate, reload roundtrip & CLI across 53m and 12m presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["12m", "53m"])
def test_v2_export_validate_reload_roundtrip_and_cli(tmp_path: Path, preset: str):
    _, backbone, adapter, input_ids, _ = _make_small_setup(seed=777, preset=preset)
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    export_dir = tmp_path / f"r6_{preset}_bundle"
    manifest = export_v2_bundle(adapter, export_dir, source={"run": f"unit_{preset}", "step": 10})
    assert manifest["format"] == V2_FORMAT
    assert manifest["preset"] == preset
    assert manifest["entry_swiglu"] == (preset != "12m")
    assert manifest["entry_ortho_inj"] == (preset != "12m")
    assert manifest["bora_blocks"] == (1 if preset == "12m" else 4)
    assert manifest["pass_split_b"] == (preset != "12m")
    assert manifest["router_pass_split_b"] == (preset != "12m")
    assert manifest["use_q_temp"] == (preset != "12m")
    assert manifest["use_layerscale_p"] == (preset != "12m")
    assert "halt_sha256" in manifest

    summary = validate_v2_bundle(export_dir)
    assert summary["valid"] is True
    assert summary["total_params"] == adapter.total_parameters()

    reloaded = load_v2_bundle(export_dir)
    for (k1, p1), (k2, p2) in zip(adapter.named_parameters(), reloaded.named_parameters()):
        assert k1 == k2
        assert torch.equal(p1, p2), f"{preset} roundtrip mismatch on {k1}"

    out_orig = backbone(input_ids, adapter=adapter, depth=3)
    out_reload = backbone(input_ids, adapter=reloaded, depth=3)
    assert torch.equal(out_orig.logits, out_reload.logits)

    # Tamper halt.safetensors -> fails halt_sha256
    halt_file = export_dir / "halt.safetensors"
    orig_halt = halt_file.read_bytes()
    tamp = bytearray(orig_halt)
    tamp[-1] ^= 0xFF
    halt_file.write_bytes(bytes(tamp))
    with pytest.raises(ValueError, match="halt_sha256 SHA-256 mismatch"):
        validate_v2_bundle(export_dir)
    halt_file.write_bytes(orig_halt)

    # CLI --make-test-fixture --preset
    cli_dir = tmp_path / f"cli_{preset}"
    assert export_cli_main(["--make-test-fixture", str(cli_dir), "--preset", preset, "--validate", str(cli_dir)]) == 0
    assert json.loads((cli_dir / "loop.json").read_text())["preset"] == preset


# ---------------------------------------------------------------------------
# 9. Synthetic Multi-Hop Generator, Gemini 4 Neon Judge (mocked), Miner & OPDVR Scorer
# ---------------------------------------------------------------------------


def test_synthetic_multihop_generator_verifies_every_row():
    miner = _load_script_module("mine_spark_dataset.py", "mine_spark_dataset")
    rows = miner.generate_synthetic_multihop_rows(6, seed=123)
    assert len(rows) == 6
    sources = {r["source"] for r in rows}
    assert sources == {"synthetic_multihop_vartrack", "synthetic_multihop_ptrchase"}
    for r in rows:
        ok, status = miner.run_python_tests(r["code"], r["tests"], timeout=5.0)
        assert ok is True, f"{r['question_id']} failed: {status}"


def test_gemini_judge_miner_and_opdvr_scorer_mocked_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    miner = _load_script_module("mine_spark_dataset.py", "mine_spark_dataset")
    scorer = _load_script_module("score_opdvr_spark.py", "score_opdvr_spark")

    monkeypatch.setenv("GEMINI_API_KEY", "test-ephemeral-key-not-real")

    # 1. Decontamination check
    bench_prompt = (
        "There are N mochi rice cakes arranged in ascending order of size. "
        "Count the maximum number of simultaneous kagamimochi pairs that can be formed "
        "from the subarray between L and R inclusive."
    )
    exclude_path = tmp_path / "bench_exclude.jsonl"
    exclude_path.write_text(
        json.dumps({"question_id": "bench_1", "question_content": bench_prompt}) + "\n",
        encoding="utf-8",
    )

    # 2. Input prompts:
    # - q_contam: dropped by decontamination
    # - q_bound: 2/4 pass (1 lucky pass rejected by Gemini judge -> 1/4 true pass!) + REDI error span
    # - q_zero_hint: 0/4 initial -> Gemini hint -> on-policy retry passes -> saved WITHOUT hint!
    input_path = tmp_path / "prompts.jsonl"
    prompts = [
        {"question_id": "q_contam", "prompt": bench_prompt, "tests": "assert True"},
        {
            "question_id": "q_bound",
            "prompt": "Write solve_bound(x) returning x + 10.",
            "tests": "assert solve_bound(5) == 15 and solve_bound(-10) == 0",
        },
        {
            "question_id": "q_zero_hint",
            "prompt": "Write solve_hint(x) returning x * 3 + 1.",
            "tests": "assert solve_hint(4) == 13 and solve_hint(0) == 1",
        },
    ]
    input_path.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")

    good_bound = "<think>add ten</think>\n```python\ndef solve_bound(x):\n    return x + 10\n```"
    lucky_bound = "```python\ndef solve_bound(x):\n    return 15 if x == 5 else 0  # LUCKY_HARDCODE\n```"
    bad_bound = "<think>maybe add nine</think>\n```python\ndef solve_bound(x):\n    return x + 9\n```"
    bad_hint = "```python\ndef solve_hint(x):\n    return x * 2\n```"
    good_hint = "<think>triple plus one</think>\n```python\ndef solve_hint(x):\n    return x * 3 + 1\n```"
    secret_hint_text = "SECRET_CONCEPTUAL_HINT_DO_NOT_SAVE"

    gemini_calls: list[dict] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0):
        url = req.full_url
        body = json.loads(req.data.decode("utf-8"))

        # Gemini 4 Neon REST endpoint
        if "generativelanguage.googleapis.com" in url:
            assert "gemini-4-neon:generateContent" in url
            sys_txt = body["systemInstruction"]["parts"][0]["text"]
            usr_txt = body["contents"][0]["parts"][0]["text"]
            gemini_calls.append({"url": url, "sys": sys_txt, "usr": usr_txt})
            if "lucky pass" in sys_txt.lower():
                is_lucky = "LUCKY_HARDCODE" in usr_txt
                payload = {"is_lucky_pass": is_lucky, "reason": "hardcoded" if is_lucky else "clean"}
            elif "first logical/code error span" in sys_txt.lower():
                idx = bad_bound.index("x + 9")
                payload = {
                    "char_start": idx,
                    "char_end": idx + 5,
                    "excerpt": "x + 9",
                    "reason": "off-by-one constant",
                }
            elif "conceptual hint" in sys_txt.lower():
                payload = {"hint": secret_hint_text}
            else:
                payload = {"winner": "A", "score_a": 9.0, "score_b": 4.0, "critique": "A is clearer"}
            resp = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
            return _FakeResp(json.dumps(resp).encode("utf-8"))

        # OPDVR teacher /completions endpoint with real vLLM echo + token_id:N top-K schema
        if url.endswith("/completions") and not url.endswith("/chat/completions"):
            assert body.get("return_tokens_as_token_ids") is True
            ids_in = body["prompt"]
            assert isinstance(ids_in, list) and all(isinstance(x, int) for x in ids_in)
            k = int(body["logprobs"])
            top_list = [None]
            for pos in range(1, len(ids_in)):
                realized = ids_in[pos]
                entry = {f"token_id:{realized}": -0.05}
                for j in range(1, k):
                    entry[f"token_id:{500 + j}"] = -0.1 * (j + 1)
                top_list.append(entry)
            resp = {
                "choices": [
                    {
                        "prompt_token_ids": ids_in,
                        "logprobs": {
                            "top_logprobs": top_list,
                        },
                    }
                ]
            }
            return _FakeResp(json.dumps(resp).encode("utf-8"))

        # Spark OpenAI /chat/completions endpoint (matches live Spark4 return_token_ids schema)
        user_text = body["messages"][-1]["content"]
        if "solve_bound" in user_text:
            chosen = [bad_bound, lucky_bound, bad_bound, good_bound]
        elif "solve_hint" in user_text:
            chosen = (
                [good_hint, bad_hint, bad_hint, bad_hint]
                if secret_hint_text in user_text
                else [bad_hint, bad_hint, bad_hint, bad_hint]
            )
        else:
            chosen = ["Response A with clean derivation", "Response B incomplete"]
        prompt_tids = [0, 128799, 128803, 42, 128804, 128821]
        comp_tids = [2581, 1309, 3287, 1438, 1167, 16, 223, 22, 128822, 22, 1]
        resp = {
            "prompt_token_ids": prompt_tids,
            "choices": [
                {
                    "index": i,
                    "message": {"role": "assistant", "content": c},
                    "finish_reason": "stop",
                    "token_ids": comp_tids,
                }
                for i, c in enumerate(chosen[: int(body.get("n", 1))])
            ],
        }
        return _FakeResp(json.dumps(resp).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    out_path = tmp_path / "mined_r6.jsonl"
    stats = miner.mine_dataset(
        input_jsonl=input_path,
        output_jsonl=out_path,
        server="http://127.0.0.1:8000/v1",
        model="mock-dsv41",
        k=4,
        effort="high",
        workers=1,
        min_pass=1,
        max_pass=2,
        exclude_jsonls=[exclude_path],
        judge_provider="gemini",
        judge_model="gemini-4-neon",
        hint_retry_zero_pass=True,
        synthetic_multihop_ratio=0.35,
    )
    assert stats["contaminated"] == 1
    assert stats["hint_recovered"] == 1
    assert stats["synthetic_added"] >= 1
    assert len(gemini_calls) >= 4

    rows = miner.load_jsonl(out_path)
    by_id = {r["question_id"]: r for r in rows}
    # q_bound kept: lucky pass filtered out -> passed == 1, p_pass_t1 == 0.25, REDI error span exact!
    qb = by_id["q_bound"]
    assert qb["passed"] == 1 and qb["p_pass_t1"] == 0.25
    assert qb["completion"] == good_bound
    assert len(qb["failing_traces"]) == 3
    assert qb["redi_error_span"]["excerpt"] == "x + 9"

    # q_zero_hint recovered via hint, and secret hint text is NOT present in saved row!
    qh = by_id["q_zero_hint"]
    assert qh["hint_assisted"] is True
    assert qh["p_pass_t1"] == 0.0
    assert secret_hint_text not in json.dumps(qh)

    # Non-verifiable pairwise rubric mode
    nv_in = tmp_path / "nv.jsonl"
    nv_in.write_text(json.dumps({"question_id": "nv1", "prompt": "Explain Birkhoff polytope."}) + "\n")
    nv_out = tmp_path / "nv_out.jsonl"
    nv_stats = miner.mine_dataset(
        input_jsonl=nv_in,
        output_jsonl=nv_out,
        server="http://127.0.0.1:8000/v1",
        model="mock-dsv41",
        k=2,
        mode="non_verifiable",
        judge_provider="gemini",
        judge_model="gemini-4-neon",
        workers=1,
    )
    assert nv_stats["kept"] == 1
    nv_row = miner.load_jsonl(nv_out)[0]
    assert nv_row["rubric"]["winner"] == "A"

    # OPDVR Spark scorer writes compact .jsonl + .npz (int32 ids, float16 logprobs)
    op_in = tmp_path / "op_in.jsonl"
    op_in.write_text(json.dumps(prompts[1]) + "\n")
    op_dir = tmp_path / "opdvr_out"
    op_stats = scorer.score_opdvr_shards(
        input_jsonl=op_in,
        output_dir=op_dir,
        student_server="http://127.0.0.1:8000/v1",
        student_model="mock-t2",
        teacher_server="http://127.0.0.1:8001/v1",
        teacher_model="mock-t3",
        top_k=16,
    )
    assert op_stats["scored"] == 1
    npz = np.load(op_dir / "opdvr_shard_0000.npz")
    assert npz["s0_token_ids"].dtype == np.int32
    assert npz["s0_topk_ids"].shape == (11, 16) and npz["s0_topk_ids"].dtype == np.int32
    assert npz["s0_topk_logprobs"].shape == (11, 16) and npz["s0_topk_logprobs"].dtype == np.float16


# ---------------------------------------------------------------------------
# 10. Multi-Language Coding (sql, cpp, ts, rust) & Multi-Domain Verifiers
# ---------------------------------------------------------------------------


def test_multilang_sql_and_cpp_ts_rust_extractors_and_cmd_builders(tmp_path: Path):
    miner = _load_script_module("mine_spark_dataset.py", "mine_spark_dataset")

    # 1. In-memory SQLite verifier (zero external binary)
    sql_tests = {
        "schema": "CREATE TABLE items (id INT, name TEXT, price REAL);",
        "seed": (
            "INSERT INTO items VALUES (1, 'a', 10.0), (2, 'b', 25.5), (3, 'c', 5.0);"
        ),
        "expected_rows": [["b", 25.5], ["a", 10.0]],
        "ordered": True,
    }
    good_sql = "<think>filter price >= 10 desc</think>\n```sql\nSELECT name, price FROM items WHERE price >= 10 ORDER BY price DESC;\n```"
    bad_order_sql = "```sql\nSELECT name, price FROM items WHERE price >= 10 ORDER BY price ASC;\n```"
    syntax_err_sql = "```sql\nSELEC name FROM items;\n```"

    ok, status = miner.run_code_tests(
        miner.extract_code_for_lang(good_sql, "sql"), sql_tests, lang="sql"
    )
    assert ok is True and status == "ok"

    ok_ord, err_ord = miner.run_code_tests(
        miner.extract_code_for_lang(bad_order_sql, "sql"), sql_tests, lang="sql"
    )
    assert ok_ord is False and "sql_mismatch" in err_ord

    ok_syn, err_syn = miner.run_code_tests(
        miner.extract_code_for_lang(syntax_err_sql, "sql"), sql_tests, lang="sql"
    )
    assert ok_syn is False and "sqlite_error" in err_syn

    # Boundary-hard selection with per-row language="sql"
    sql_rec = {
        "question_id": "sql_1",
        "language": "sql",
        "prompt": "Select items with price >= 10 ordered by price desc.",
        "tests": sql_tests,
    }
    out_sql = miner.select_boundary_hard_winner(
        sql_rec, [bad_order_sql, good_sql, syntax_err_sql], min_pass=1, max_pass=2
    )
    assert out_sql.kept is True
    assert out_sql.record is not None
    assert out_sql.record["language"] == "sql"
    assert out_sql.record["passed"] == 1

    # 2. C++ / TS / Rust fenced extraction + exact command builders
    cpp_comp = "<think>use std::cout</think>\n```cpp\n#include <iostream>\nint main(){ std::cout << 42; }\n```"
    ts_comp = "<think>typed fn</think>\n```typescript\nconst x: number = 42;\nconsole.log(x);\n```"
    rs_comp = "<think>ownership</think>\n```rust\nfn main() { println!(\"42\"); }\n```"

    assert "#include <iostream>" in miner.extract_code_for_lang(cpp_comp, "cpp")
    assert "const x: number = 42;" in miner.extract_code_for_lang(ts_comp, "ts")
    assert "println!" in miner.extract_code_for_lang(rs_comp, "rust")

    cpp_cmd = miner.build_cpp_compile_cmd(
        tmp_path / "a.cpp", tmp_path / "a.out", compiler="g++", sanitize=True
    )
    assert cpp_cmd[:4] == ["g++", "-std=c++20", "-O2", "-fsanitize=address,undefined"]
    assert cpp_cmd[-2:] == ["-o", str(tmp_path / "a.out")]

    rs_cmd = miner.build_rust_compile_cmd(
        tmp_path / "a.rs", tmp_path / "a.out", compiler="rustc"
    )
    assert rs_cmd == ["rustc", "-O", str(tmp_path / "a.rs"), "-o", str(tmp_path / "a.out")]

    tc_cmd, run_cmd = miner.build_ts_commands(
        tmp_path / "a.ts", tsc_bin="/usr/bin/tsc", runner_bin="/usr/bin/tsx"
    )
    assert tc_cmd is not None and "--noEmit" in tc_cmd
    assert run_cmd == ["/usr/bin/tsx", str(tmp_path / "a.ts")]


def test_multidomain_math_mc_shuffled_constraints_and_hermes_tool_replay(
    monkeypatch: pytest.MonkeyPatch,
):
    miner = _load_script_module("mine_spark_dataset.py", "mine_spark_dataset")

    # 1. Math verifier (nested \boxed, fraction == decimal, boundary-hard selection)
    assert miner.extract_math_answer("<think>x=1/2</think> Thus \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert miner.verify_math_answer("\\frac{1}{2}", "0.5")[0] is True
    assert miner.verify_math_answer("42.0", "42")[0] is True
    assert miner.verify_math_answer("41", "42")[0] is False

    math_out = miner.select_boundary_hard_winner(
        {"question_id": "m1", "prompt": "Compute 1/4 + 1/4.", "answer": "0.5"},
        [
            "<think>wrong</think>\\boxed{1}",
            "<think>right</think>\\boxed{\\frac{1}{2}}",
            "<think>wrong</think>Answer: 0.25",
        ],
        mode="math",
        min_pass=1,
        max_pass=2,
    )
    assert math_out.kept is True and math_out.record is not None
    assert math_out.record["mode"] == "math" and math_out.record["passed"] == 1

    # 2. Shuffled multiple-choice verifier (passes ONLY if consistent across all permutations)
    mc_rec = {
        "question_id": "mc1",
        "question": "Which matrix set is the convex hull of permutation matrices?",
        "options": ["Symmetric", "Birkhoff polytope", "Hankel", "Nilpotent"],
        "answer": "B",
    }
    perms = miner.build_shuffled_mc_prompts(mc_rec, num_perms=3, seed=7)
    assert len(perms) == 3
    exp_letters = [exp for _, exp, _ in perms]
    valid_letters = perms[0][2]
    # Consistent solver answers the mapped letter on every permutation -> PASS
    consistent_comps = [f"<think>check</think>Final Answer: \\boxed{{{L}}}" for L in exp_letters]
    assert miner.verify_mc_shuffled(consistent_comps, exp_letters, valid_letters)[0] is True
    # Position-biased solver always outputs A -> FAIL
    biased_comps = ["\\boxed{A}"] * len(perms)
    if len(set(exp_letters)) > 1 or exp_letters[0] != "A":
        assert miner.verify_mc_shuffled(biased_comps, exp_letters, valid_letters)[0] is False

    # 3. Multi-constraint verifier (IFEval-hard / structured outputs)
    constraints = {
        "min_words": 2,
        "max_words": 30,
        "required_keys": ["status", "score"],
        "json_schema": {
            "type": "object",
            "required": ["status", "score"],
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": ["ok", "fail"]},
                "score": {"type": "integer", "minimum": 0, "maximum": 100},
            },
        },
        "forbidden_substrings": ["TODO", "sorry"],
        "regex_match": [r'"status"\s*:\s*"ok"'],
    }
    good_struct = '<think>format json</think>\n```json\n{"status": "ok", "score": 95}\n```'
    bad_struct = 'Sorry, TODO: ```json\n{"status": "maybe", "score": 150, "extra": 1}\n```'
    ok_c, fails_ok = miner.verify_constraints(good_struct, constraints)
    assert ok_c is True and fails_ok == []
    ok_b, fails_b = miner.verify_constraints(bad_struct, constraints)
    assert ok_b is False
    assert any("forbidden_substring" in f for f in fails_b)
    assert any("not in enum" in f for f in fails_b)
    assert any("unexpected keys" in f for f in fails_b)

    # 4. Hermes multi-turn tool replay conversion + strict schema validation + Gemini judge
    hermes_record = {
        "question_id": "hermes_1",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run_sql",
                    "description": "Run a read-only SQL query.",
                    "parameters": {
                        "type": "object",
                        "required": ["query", "limit"],
                        "additionalProperties": False,
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer", "minimum": 1},
                        },
                    },
                },
            }
        ],
        "conversations": [
            {"from": "system", "value": "You are a helpful SQL agent."},
            {"from": "human", "value": "List top 5 orders."},
            {
                "from": "gpt",
                "value": '<think>inspect tables</think>\n<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT name FROM sqlite_master", "limit": 10}}\n</tool_call>',
            },
            {
                "from": "tool",
                "value": '<tool_response>\n{"tables": ["orders"]}\n</tool_response>',
            },
            {
                "from": "gpt",
                "value": '<think>query orders</think>\n<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT * FROM orders", "limit": 5}}\n</tool_call>',
            },
        ],
    }

    msgs, tools, ref_msg = miner.convert_hermes_to_openai_messages(hermes_record)
    # Truncated right before the final assistant tool-call turn (4 prefix messages)
    assert len(msgs) == 4
    assert msgs[2]["role"] == "assistant" and msgs[2]["tool_calls"][0]["function"]["name"] == "run_sql"
    assert msgs[3]["role"] == "tool" and msgs[3]["tool_call_id"] == msgs[2]["tool_calls"][0]["id"]
    assert ref_msg is not None and ref_msg["tool_calls"][0]["function"]["name"] == "run_sql"

    valid_cand_1 = '<think>top 5 by amount</think>\n<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT * FROM orders ORDER BY amount DESC", "limit": 5}}\n</tool_call>'
    valid_cand_2 = '<think>unsorted</think>\n<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT * FROM orders", "limit": 5}}\n</tool_call>'
    invalid_cand = '<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT 1", "limit": "five"}}\n</tool_call>'

    tc_ok, _ = miner.extract_tool_call(valid_cand_1)
    assert miner.validate_tool_call_schema(tc_ok, tools)[0] is True
    tc_bad, _ = miner.extract_tool_call(invalid_cand)
    ok_bad, bad_reason = miner.validate_tool_call_schema(tc_bad, tools)
    assert ok_bad is False and "expected type integer" in bad_reason

    # Mocked Gemini 4 Neon judge selects (best_action, bad_action) + REDI error span
    monkeypatch.setenv("GEMINI_API_KEY", "test-ephemeral-key-not-real")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_judge_urlopen(req: urllib.request.Request, timeout: float = 30.0):
        body = json.loads(req.data.decode("utf-8"))
        sys_txt = body["systemInstruction"]["parts"][0]["text"].lower()
        if "next-turn tool-calling actions" in sys_txt:
            payload = {"best_idx": 0, "bad_idx": 1, "reason": "includes ORDER BY amount DESC"}
        else:
            payload = {"char_start": 0, "char_end": 12, "excerpt": '"limit": "five"', "reason": "wrong type"}
        resp = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
        return _FakeResp(json.dumps(resp).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_judge_urlopen)
    judge = miner.JudgeClient(provider="gemini", model="gemini-4-neon")
    h_out = miner.select_hermes_tool_replay(
        hermes_record,
        [valid_cand_1, valid_cand_2, invalid_cand],
        messages=msgs,
        tools=tools,
        judge=judge,
    )
    assert h_out.kept is True and h_out.record is not None
    assert h_out.record["tool_call"]["name"] == "run_sql"
    assert h_out.record["failing_completion"] == invalid_cand
    assert h_out.record["redi_error_span"] is not None
    assert h_out.record["passed"] == 2 and h_out.record["k"] == 3


# ---------------------------------------------------------------------------
# 11. Audit Fixes (A-L, RL truncation, live Spark4 schema, bootstrap CIs)
# ---------------------------------------------------------------------------


def test_audit_fixes_exact_tokens_teacher_span_rloo_verify_and_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scorer = _load_script_module("score_opdvr_spark.py", "score_opdvr_spark")
    miner = _load_script_module("mine_spark_dataset.py", "mine_spark_dataset")
    summarizer = _load_script_module("summarize_loop_eval.py", "summarize_loop_eval")

    # 1. Exact live-captured Spark4 /v1/chat/completions response schema
    live_spark_resp = {
        "id": "chatcmpl-live",
        "prompt_token_ids": [0, 128799, 128803, 3085, 128804, 128821],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "4", "reasoning": "We need 4."},
                "finish_reason": "stop",
                "token_ids": [2581, 1309, 223, 22, 16, 128822, 22, 1],
                "logprobs": {
                    "content": [
                        {"token": "token_id:2581", "logprob": -0.001},
                        {"token": "token_id:1309", "logprob": -0.002},
                        {"token": "token_id:223", "logprob": -0.294},
                        {"token": "token_id:22", "logprob": -1.075},
                        {"token": "token_id:16", "logprob": -0.0001},
                        {"token": "token_id:128822", "logprob": -0.510},
                        {"token": "token_id:22", "logprob": -0.0001},
                        {"token": "token_id:1", "logprob": -0.0001},
                    ]
                },
            }
        ],
    }

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    shift_teacher = {"shifted": False}

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0):
        url = req.full_url
        body = json.loads(req.data.decode("utf-8"))
        if url.endswith("/chat/completions"):
            assert body["temperature"] == 1.0
            assert body["return_token_ids"] is True
            assert body["return_tokens_as_token_ids"] is True
            return _FakeResp(json.dumps(live_spark_resp).encode("utf-8"))
        if url.endswith("/completions"):
            ids_in = body["prompt"]
            k = int(body["logprobs"])
            top_list = [None]
            for pos in range(1, len(ids_in)):
                # If shifted=True, put wrong token IDs to prove alignment guard catches it
                tid = 99999 if shift_teacher["shifted"] else ids_in[pos]
                entry = {f"token_id:{tid}": -0.05}
                for j in range(1, k):
                    entry[f"token_id:{600 + j}"] = -0.2 * j
                top_list.append(entry)
            return _FakeResp(
                json.dumps({"choices": [{"prompt_token_ids": ids_in, "logprobs": {"top_logprobs": top_list}}]}).encode()
            )
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # Rollout preserves exact prompt_token_ids, completion_token_ids (with </think> & EOS), and old_logp
    samp = scorer.sample_rollout_exact(server="http://127.0.0.1:8888/v1", model="deepseek-v4.1-flash", prompt="2+2?")
    assert samp["prompt_token_ids"] == [0, 128799, 128803, 3085, 128804, 128821]
    assert samp["completion_token_ids"] == [2581, 1309, 223, 22, 16, 128822, 22, 1]
    assert len(samp["old_logp"]) == 8 and samp["think_end_rel"] == 5 and samp["finish_reason"] == "stop"

    # Non-token_id string raises ValueError (no silent salted hash)
    with pytest.raises(ValueError):
        scorer.parse_token_id_str("hello_world")

    # D: top_k=64 rejected (> Spark limit 32)
    rollout_file = tmp_path / "rollouts.jsonl"
    rollout_file.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "rollout_idx": 0,
                "prompt": "2+2?",
                "completion": "4",
                "prompt_token_ids": samp["prompt_token_ids"],
                "completion_token_ids": samp["completion_token_ids"] + [99, 100],
                "finish_reason": "stop",
                "verified_pass": True,
                "verify_status": "pass",
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="32"):
        scorer.run_teacher_stage(
            rollouts_jsonl=rollout_file,
            output_dir=tmp_path / "t_badk",
            teacher_server="http://127.0.0.1:8888/v1",
            teacher_model="m",
            top_k=64,
        )

    # C: aligned teacher succeeds with hit_rate == 1.0; shifted teacher errors out
    ok_stats = scorer.run_teacher_stage(
        rollouts_jsonl=rollout_file,
        output_dir=tmp_path / "t_ok",
        teacher_server="http://127.0.0.1:8888/v1",
        teacher_model="m",
        top_k=32,
        workers=1,
    )
    assert ok_stats["scored"] == 1 and ok_stats["mean_realized_hit_rate"] == 1.0
    shift_teacher["shifted"] = True
    bad_stats = scorer.run_teacher_stage(
        rollouts_jsonl=rollout_file,
        output_dir=tmp_path / "t_shift",
        teacher_server="http://127.0.0.1:8888/v1",
        teacher_model="m",
        top_k=32,
        workers=1,
    )
    assert bad_stats["scored"] == 0 and bad_stats["errors"] == 1

    # J: _verify_rollout handles SQL and rejects unverifiable rows (never reward 1.0!)
    ok_unv, st_unv = scorer._verify_rollout({"prompt": "open ended question"}, "anything")
    assert ok_unv is False and st_unv == "unverifiable"
    ok_sql, st_sql = scorer._verify_rollout(
        {"language": "sql", "tests": {"schema": "CREATE TABLE t(x INT);", "seed": "INSERT INTO t VALUES (7);", "expected_rows": [[7]]}},
        "```sql\nSELECT x FROM t;\n```",
    )
    assert ok_sql is True and st_sql == "ok"

    # G + truncation: RLOO shrinkage keeps r_t1 active (4/4 pass vs r_t1=0 -> +0.333), drops length-truncated & unverifiable
    rl_in = tmp_path / "rl_rollouts.jsonl"
    p_ids = [0, 128799, 128804, 128821]
    c_ids = [10, 11, 12, 13, 14, 15, 16, 17, 128822, 18, 1]
    rl_rows = [
        {"question_id": "hard1", "rollout_idx": i, "prompt": "p", "completion": "ok", "prompt_token_ids": p_ids,
         "completion_token_ids": c_ids, "old_logp": [-0.5] * len(c_ids), "finish_reason": "stop",
         "verified_pass": True, "verify_status": "pass", "p_pass_t1": 0.0}
        for i in range(4)
    ] + [
        # Truncated rollout should be dropped
        {"question_id": "trunc1", "rollout_idx": 0, "prompt": "p", "completion": "cut", "prompt_token_ids": p_ids,
         "completion_token_ids": c_ids, "old_logp": [-0.5] * len(c_ids), "finish_reason": "length",
         "verified_pass": False, "verify_status": "wrong", "p_pass_t1": 0.5},
        # Unverifiable rollout should be dropped
        {"question_id": "unv1", "rollout_idx": 0, "prompt": "p", "completion": "x", "prompt_token_ids": p_ids,
         "completion_token_ids": c_ids, "finish_reason": "stop", "verified_pass": False, "verify_status": "unverifiable"},
    ]
    rl_in.write_text("\n".join(json.dumps(r) for r in rl_rows) + "\n")
    rl_stats = scorer.build_rltt_dataset(
        rollouts_jsonl=rl_in,
        t1_baseline_jsonl=None,
        output_dir=tmp_path / "rl_out",
        tokenizer_server="http://127.0.0.1:8888/v1",
        tokenizer_model="m",
        length_bonus=0.0,
        rloo_shrinkage_kappa=1.5,
    )
    assert rl_stats["packed"] == 4
    assert rl_stats["dropped_truncated"] == 1
    assert rl_stats["dropped_unverifiable"] == 1
    packed_rl = miner.load_jsonl(tmp_path / "rl_out" / "rows_rltt.jsonl")
    assert all(abs(r["advantage"] - (1.0 / 3.0)) < 1e-5 for r in packed_rl)
    assert all(r["think_end"] == 4 + 8 for r in packed_rl)

    # L: miner fails fast on TimeoutError (1 call, not 4!) and records 0/k in save_zero_pass_jsonl
    call_cnt = {"n": 0}

    def _timeout_urlopen(req: urllib.request.Request, timeout: float = 30.0):
        call_cnt["n"] += 1
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _timeout_urlopen)
    with pytest.raises(TimeoutError):
        miner.sample_completions_openai(
            server="http://127.0.0.1:8888/v1", model="m", prompt="hi", k=1, request_timeout=1.0
        )
    assert call_cnt["n"] == 1

    # K + M: summarize_loop_eval computes paired bootstrap 95% CIs and compares EMA vs raw
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    arms = {
        "T2_gates0": [0.40, 0.42, 0.38, 0.41],
        "T2_anc": [0.39, 0.40, 0.37, 0.39],
        "T2_w0.00": [0.36, 0.37, 0.35, 0.36],
        "T3_w0.00": [0.355, 0.365, 0.345, 0.355],
        "raw_T2_w0.00": [0.35, 0.36, 0.34, 0.35],
        "raw_T3_w0.00": [0.34, 0.35, 0.33, 0.34],
    }
    (ev_dir / "summary.json").write_text(json.dumps({"arms": {k: {} for k in arms}}))
    meta = {f"i{j}": {"source": "coding", "think_tokens": 300, "n_tokens": 100} for j in range(4)}
    meta_p = ev_dir / "meta.json"
    meta_p.write_text(json.dumps(meta))
    for name, vals in arms.items():
        (ev_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"id": f"i{j}", "nll": v, "n": 100}) for j, v in enumerate(vals)) + "\n"
        )
    s_out = summarizer.summarize_eval_dir(ev_dir, meta_p)
    assert s_out["recommended_weights"] == "raw"
    assert s_out["paired_bootstrap_95ci"]["t3_over_t2"]["ci_lo"] > 0.0
    assert s_out["paired_bootstrap_95ci"]["raw_over_ema_t3"]["ci_lo"] > 0.0
    assert len(s_out["worst_state_gain_rows"]) == 4


def test_phase1_review_fixes_math_luffy_rltt_sandbox_and_w2_roundtrip(tmp_path: Path, monkeypatch):
    """Regression suite covering all Phase 1 fixes from both independent code reviews."""
    import io
    import urllib.request
    import numpy as np

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import mine_luffy_order_stats as luffy_miner  # noqa: E402
    import mine_spark_dataset as miner  # noqa: E402
    import score_opdvr_spark as scorer  # noqa: E402
    import summarize_loop_eval as summarizer  # noqa: E402

    # 1. Math verifier unpacks (ok, reason) tuple: wrong answer 0 vs 42 MUST return False!
    ok_wrong, why_wrong = scorer._verify_rollout({"expected_answer": "42"}, "The answer is \\boxed{0}.")
    assert ok_wrong is False and "mismatch" in why_wrong
    ok_right, why_right = scorer._verify_rollout({"expected_answer": "42"}, "Therefore \\boxed{42}.")
    assert ok_right is True and why_right in ("exact_match", "numeric_match")

    # 2. Miner default temperature is 1.0 and sandboxed Python verification succeeds
    parsed = miner.build_arg_parser().parse_args(
        ["--input-jsonl", "in.jsonl", "--output-jsonl", "out.jsonl", "--model", "deepseek-v4.1-flash"]
    )
    assert parsed.temperature == 1.0
    ok_py, st_py = miner.run_python_tests("def f(x):\n    return x + 1\n", "assert f(41) == 42\n", timeout=3.0)
    assert ok_py is True and st_py == "ok"

    # 3. sample_rollout_exact pins sampler params & propagates rollout_passes; LUFFY miner uses exact IDs
    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    call_idx = {"n": 0}
    seen_payloads: list[dict] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0):
        body = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(body)
        if req.full_url.endswith("/chat/completions"):
            call_idx["n"] += 1
            # 1st call: length-truncated (must be ignored by LUFFY miner); 2nd: longer pass; 3rd: shorter pass
            if call_idx["n"] == 1:
                c_tids = [10, 11, 12, 13]
                resp = {
                    "prompt_token_ids": [0, 100, 128821],
                    "choices": [{
                        "message": {"content": "\\boxed{42}", "reasoning": "cut"},
                        "finish_reason": "length",
                        "token_ids": c_tids,
                    }],
                }
            elif call_idx["n"] == 2:
                c_tids = [20, 21, 22, 23, 24, 128822, 42, 1]
                resp = {
                    "prompt_token_ids": [0, 100, 128821],
                    "choices": [{
                        "message": {"content": "\\boxed{42}", "reasoning": "long reasoning"},
                        "finish_reason": "stop",
                        "token_ids": c_tids,
                    }],
                }
            else:
                c_tids = [30, 128822, 42, 1]
                resp = {
                    "prompt_token_ids": [0, 100, 128821],
                    "choices": [{
                        "message": {"content": "\\boxed{42}", "reasoning": "short"},
                        "finish_reason": "stop",
                        "token_ids": c_tids,
                    }],
                }
            return _FakeResp(json.dumps(resp).encode("utf-8"))
        if req.full_url.endswith("/completions"):
            ids_in = body["prompt"]
            k = int(body["logprobs"])
            # 75% realized-in-top-K (legitimate high-entropy T=1.0 rollout): must pass 0.50 floor
            top_list: list = [None]
            for pos in range(1, len(ids_in)):
                tid = ids_in[pos] if (pos % 4 != 0) else 88888
                entry = {f"token_id:{tid}": -0.1}
                for j in range(1, k):
                    entry[f"token_id:{700 + j}"] = -0.3 * j
                top_list.append(entry)
            return _FakeResp(
                json.dumps({"choices": [{"prompt_token_ids": ids_in, "logprobs": {"top_logprobs": top_list}}]}).encode()
            )
        raise AssertionError(f"unexpected URL {req.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    luffy_in = tmp_path / "luffy_in.jsonl"
    luffy_in.write_text(json.dumps({"question_id": "m1", "prompt": "6*7?", "expected_answer": "42", "p_pass_t1": 0.25}) + "\n")
    luffy_out = tmp_path / "luffy_out.jsonl"
    l_stats = luffy_miner.mine_order_stats_luffy(
        input_jsonl=luffy_in,
        output_jsonl=luffy_out,
        server="http://127.0.0.1:8888/v1",
        model="m",
        m_target=2,
        n_max=3,
        wave_size=3,
        workers=1,
        rollout_passes=2,
        rollout_ckpt="step-150",
        rollout_weights="raw",
    )
    assert l_stats["kept"] == 1
    assert seen_payloads[0]["temperature"] == 1.0
    assert seen_payloads[0]["top_p"] == 1.0
    assert seen_payloads[0]["top_k"] == -1
    assert seen_payloads[0]["min_p"] == 0.0
    assert seen_payloads[0]["repetition_penalty"] == 1.0
    mined_luffy = miner.load_jsonl(luffy_out)
    assert len(mined_luffy) == 1
    assert mined_luffy[0]["completion_token_ids"] == [30, 128822, 42, 1]
    assert mined_luffy[0]["rollout_passes"] == 2
    assert mined_luffy[0]["min_tokens"] == 4

    # 4. Teacher stage allows valid 75% hit-rate high-entropy rollouts and drops length-truncated rollouts
    t_in = tmp_path / "t_rollouts.jsonl"
    p_ids = [0, 100, 128821]
    c_ids = [10, 11, 12, 13, 14, 15, 16, 17, 128822, 42, 1]
    t_in.write_text(
        "\n".join([
            json.dumps({
                "question_id": "ok1", "rollout_idx": 0, "prompt": "p", "completion": "c",
                "prompt_token_ids": p_ids, "completion_token_ids": c_ids, "finish_reason": "stop",
            }),
            json.dumps({
                "question_id": "cut1", "rollout_idx": 0, "prompt": "p", "completion": "c",
                "prompt_token_ids": p_ids, "completion_token_ids": c_ids, "finish_reason": "length",
            }),
        ]) + "\n"
    )
    t_stats = scorer.run_teacher_stage(
        rollouts_jsonl=t_in, output_dir=tmp_path / "t_hi_ent",
        teacher_server="http://127.0.0.1:8888/v1", teacher_model="m", top_k=32, workers=1,
    )
    assert t_stats["scored"] == 1 and t_stats["dropped_truncated"] == 1 and t_stats["errors"] == 0

    # 5. RLTT: fails on missing T=1 baseline; accepts multi-file baselines; rejects text-only LUFFY;
    #    preserves rollout_passes; --keep-truncated slices old_logp cleanly instead of crashing
    b_hard = tmp_path / "base_hard.jsonl"
    b_zero = tmp_path / "base_zero.jsonl"
    b_hard.write_text(json.dumps({"question_id": "q_miss_luffy", "p_pass_t1": 0.25, "completion": "text_only", "passed": 1}) + "\n")
    b_zero.write_text(json.dumps({"question_id": "q_zero", "p_pass_t1": 0.0}) + "\n")

    rl_missing = tmp_path / "rl_missing_t1.jsonl"
    rl_missing.write_text(
        json.dumps({
            "question_id": "no_baseline", "rollout_idx": 0, "prompt": "p", "completion": "c",
            "prompt_token_ids": p_ids, "completion_token_ids": c_ids, "old_logp": [-0.3] * len(c_ids),
            "finish_reason": "stop", "verified_pass": True, "verify_status": "ok", "rollout_passes": 2,
        }) + "\n"
    )
    with pytest.raises(ValueError, match="missing T=1 baseline"):
        scorer.build_rltt_dataset(
            rollouts_jsonl=rl_missing, t1_baseline_jsonl=[b_hard, b_zero],
            output_dir=tmp_path / "rl_fail1", tokenizer_server="http://127.0.0.1:8888/v1", tokenizer_model="m",
        )

    bad_luffy = tmp_path / "bad_luffy.jsonl"
    bad_luffy.write_text(json.dumps({"question_id": "q_zero", "prompt": "p", "completion": "text_only_no_ids"}) + "\n")
    rl_ok = tmp_path / "rl_ok.jsonl"
    rl_ok.write_text(
        "\n".join([
            json.dumps({
                "question_id": "q_zero", "rollout_idx": 0, "prompt": "p", "completion": "c",
                "prompt_token_ids": p_ids, "completion_token_ids": c_ids, "old_logp": [-0.4] * len(c_ids),
                "finish_reason": "stop", "verified_pass": False, "verify_status": "wrong",
                "rollout_passes": 2, "rollout_ckpt": "step-150", "rollout_weights": "raw",
            }),
            json.dumps({
                "question_id": "q_zero", "rollout_idx": 1, "prompt": "p", "completion": "c",
                "prompt_token_ids": p_ids, "completion_token_ids": c_ids, "old_logp": [-0.2] * len(c_ids),
                "finish_reason": "stop", "verified_pass": True, "verify_status": "ok",
                "rollout_passes": 2, "rollout_ckpt": "step-150", "rollout_weights": "raw",
            }),
        ]) + "\n"
    )
    with pytest.raises(ValueError, match="missing exact prompt_token_ids"):
        scorer.build_rltt_dataset(
            rollouts_jsonl=rl_ok, t1_baseline_jsonl=[b_hard, b_zero], luffy_jsonl=bad_luffy,
            output_dir=tmp_path / "rl_fail2", tokenizer_server="http://127.0.0.1:8888/v1", tokenizer_model="m",
        )

    # Multi-file baseline + --keep-truncated (max_seq_len=12 slices 14-tok row -> n=9 and slices old_logp[:9])
    rl_keep_stats = scorer.build_rltt_dataset(
        rollouts_jsonl=rl_ok, t1_baseline_jsonl=[b_hard, b_zero],
        output_dir=tmp_path / "rl_keep", tokenizer_server="http://127.0.0.1:8888/v1", tokenizer_model="m",
        max_seq_len=12, drop_truncated=False,
    )
    assert rl_keep_stats["packed"] == 2 and rl_keep_stats["luffy_added"] == 0
    packed_keep = miner.load_jsonl(tmp_path / "rl_keep" / "rows_rltt.jsonl")
    assert all(r["rollout_passes"] == 2 and r["rollout_weights"] == "raw" for r in packed_keep)
    shard_keep = np.load(tmp_path / "rl_keep" / "rltt_shard_0000.npz")
    assert shard_keep["r0_old_logp"].shape == (9,)

    # 6. summarize_loop_eval picks weights at target_depth (T=2 favors raw even when T=3 favors ema)
    ev2 = tmp_path / "ev_t2"
    ev2.mkdir()
    arms2 = {
        "T2_gates0": [0.45, 0.46, 0.44, 0.45],
        "T2_anc": [0.43, 0.44, 0.42, 0.43],
        "T2_w0.00": [0.40, 0.41, 0.39, 0.40],
        "raw_T2_w0.00": [0.38, 0.39, 0.37, 0.38],  # Raw better at T=2
        "T3_w0.00": [0.39, 0.40, 0.38, 0.39],
        "raw_T3_w0.00": [0.41, 0.42, 0.40, 0.41],  # EMA better at T=3
    }
    (ev2 / "summary.json").write_text(json.dumps({"arms": {k: {} for k in arms2}}))
    for name, vals in arms2.items():
        (ev2 / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"id": f"i{j}", "nll": v, "n": 50}) for j, v in enumerate(vals)) + "\n"
        )
    res_t2 = summarizer.summarize_eval_dir(ev2, target_depth=2)
    res_t3 = summarizer.summarize_eval_dir(ev2, target_depth=3)
    assert res_t2["recommended_weights"] == "raw" and res_t2["recommended_weights_significant"] is True
    assert res_t3["recommended_weights"] == "ema" and res_t3["recommended_weights_significant"] is True

    # 7. R6Config + export_v2_bundle + load_v2_bundle round-trip on campaign w2/wq_b + GoRA + frozen coda layout
    w2_cfg = R6Config(
        preset="53m",
        num_layers=8,
        core_start=4,
        core_end=6,
        coda_end=7,  # L7 frozen (mirrors L38..39 frozen in r6_v2_coda2)
        passes=3,
        hidden=32,
        hc_mult=2,
        num_heads=4,
        num_routed_experts=8,
        top_k_experts=2,
        wq_a_out=16,
        wq_b_out=32,
        wkv_out=16,
        wo_b_in=16,
        shexp_inter=24,
        entry_rank=8,
        lora_rank=4,
        lora_ranks={4: 4, 5: 8, 6: 8},
        targets=("wq_a", "wkv", "wq_b", "wo_b", "w2"),
        bora_blocks=2,
        pass_split_b=True,
        use_router_bias=True,
        use_router_lora=True,
        router_lora_rank=4,
        router_pass_split_b=True,
        loop_mlp_dim=8,
        use_q_temp=True,
        use_layerscale_p=True,
        use_iter_adaln=True,
        use_tau_lora_scale=True,
        use_mhc_deltas=True,
        mhc_mix_dim=8,
        indexer_layers=(4,),
        indexer_lora_rank=4,
        indexer_weights_out=8,
    )
    w2_adapter = R6LoopAdapter(w2_cfg)
    w2_dir = tmp_path / "export_w2"
    export_v2_bundle(w2_adapter, w2_dir)
    reloaded = load_v2_bundle(w2_dir)
    assert reloaded.cfg.targets == ("wq_a", "wkv", "wq_b", "wo_b", "w2")
    assert reloaded.cfg.coda_layers == [6]
    assert reloaded.cfg.shexp_inter == 24
    assert reloaded.cfg.wq_b_out == 32
    assert reloaded.cfg.lora_ranks == {4: 4, 5: 8, 6: 8}

    # 8. Stage 2 & 3 shell runners pass --model-dir & --keys to produce_mxfp4_boundary20.py and default Stage 3 to T=2
    s2_txt = (repo_root / "scripts" / "pod_run_stage2_opdvr.sh").read_text(encoding="utf-8")
    s3_txt = (repo_root / "scripts" / "pod_run_stage3_rltt.sh").read_text(encoding="utf-8")
    for txt in (s2_txt, s3_txt):
        assert "--model-dir" in txt and "--keys" in txt
        assert "VAL_ROWS_JSONL" in txt and "RET_ROWS_JSONL" in txt
    assert 'MAX_TRAIN_PASSES="${MAX_TRAIN_PASSES:-2}"' in s3_txt
    assert 'DEPTH_CURRICULUM="${DEPTH_CURRICULUM:-0:2=1.0}"' in s3_txt


def test_phase3_eval_split_compare_and_spec_metrics(tmp_path: Path):
    """Verify disjoint stratified split, paired bootstrap comparison, and Eagle3 metric delta parsing."""
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import eval_phase3_serving as p3  # noqa: E402

    # 1. Eagle3 speculative-decoding metric delta parsing
    before = {
        "vllm:spec_decode_num_drafts_total": 100.0,
        "vllm:spec_decode_num_draft_tokens_total": 300.0,
        "vllm:spec_decode_num_accepted_tokens_total": 180.0,
        "vllm:generation_tokens_total": 500.0,
    }
    after = {
        "vllm:spec_decode_num_drafts_total": 200.0,
        "vllm:spec_decode_num_draft_tokens_total": 600.0,
        "vllm:spec_decode_num_accepted_tokens_total": 390.0,
        "vllm:generation_tokens_total": 810.0,
    }
    delta = p3.summarize_spec_metrics_delta(before, after)
    assert abs(delta["acceptance_rate"] - 0.7) < 1e-6
    assert abs(delta["mean_accepted_per_step"] - 3.1) < 1e-6

    # 2. Disjoint stratified split across coding & math buckets
    pool_c = tmp_path / "coding_unseen.jsonl"
    base_c = tmp_path / "coding_t1.jsonl"
    pool_rows = [{"question_id": f"c_{i}", "prompt": f"Solve problem {i}", "tests": "assert True"} for i in range(18)]
    base_rows = [
        {"question_id": f"c_{i}", "p_pass_t1": 0.0 if i < 6 else (0.5 if i < 12 else 1.0)}
        for i in range(18)
    ]
    pool_c.write_text("\n".join(json.dumps(r) for r in pool_rows) + "\n")
    base_c.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n")

    split_dir = tmp_path / "split"
    rec = p3.run_split(prompt_pools=[pool_c], baseline_files=[base_c], out_dir=split_dir, eval_per_stratum=2, seed=42)
    assert rec["held_out_eval"] == 6 and rec["rl_train"] == 12
    ev_ids = {r["question_id"] for r in p3.load_jsonl(split_dir / "held_out_eval.jsonl")}
    tr_ids = {r["question_id"] for r in p3.load_jsonl(split_dir / "rl_train_prompts.jsonl")}
    assert not (ev_ids & tr_ids)

    # 3. Paired prompt-level bootstrap comparison
    cmp_dir = tmp_path / "cmp"
    cmp_dir.mkdir()
    (cmp_dir / "t1_high.jsonl").write_text(
        "\n".join(
            json.dumps({
                "question_id": f"c_{i}", "sample_idx": 0, "domain": "coding", "t1_bucket": "hard1_3of4",
                "verified_pass": i % 2 == 0, "finish_reason": "stop", "completion_tokens": 500, "wall_s": 5.0,
            })
            for i in range(6)
        ) + "\n"
    )
    (cmp_dir / "t2_raw_high.jsonl").write_text(
        "\n".join(
            json.dumps({
                "question_id": f"c_{i}", "sample_idx": 0, "domain": "coding", "t1_bucket": "hard1_3of4",
                "verified_pass": True, "finish_reason": "stop", "completion_tokens": 450, "wall_s": 6.0,
            })
            for i in range(6)
        ) + "\n"
    )
    cmp_res = p3.run_compare(eval_dir=cmp_dir, ref_arm="t1_high")
    assert cmp_res["arms"]["t2_raw_high"]["pass_at_1"] == 1.0
    assert cmp_res["arms"]["t1_high"]["pass_at_1"] == 0.5
    assert cmp_res["paired_vs_ref"]["t2_raw_high_vs_t1_high"]["prompt_wins"] == 3
    assert cmp_res["paired_vs_ref"]["t2_raw_high_vs_t1_high"]["pass_at_1_delta_ci"]["ci_lo"] > 0.0
