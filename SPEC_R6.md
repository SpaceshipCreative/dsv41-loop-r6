# R6 (`sushi-dsv41-loop-v2`) Architecture & Training Specification (`53m` / `41m` / `12m`)

## 1. Presets & Exact Parameter Budgets (`sushi-dsv41-loop-v2`)

All three presets share the exact kernel-safe 5-site target list (`wq_a`, `wkv`, `wo_b`, `shexp_w1`, `shexp_w3` — **zero** `wo_a`, `wq_b`, `shexp_w2`, **zero** kernel de-fusion on `spark-ds41f`) and backwards-compatible `sushi-dsv41-loop-v2` on-disk schema (`entry.safetensors`, `halt.safetensors`, `core/adapter.safetensors`, `coda/adapter.safetensors`, `loop.json`).

DeepSeek-V4.1 geometry: `hidden = 5120`, `hc_mult = 4`, `mhc_mix_dim = 24`, `num_heads = 64`, `num_routed_experts = 384`, `core = [24, 36)` (12 layers), `coda = [36, 37, 38, 39]` (4 layers), `indexer_layers = (24, 28, 32)` (3 layers, `64` index heads), `passes = 3`.

| Component | `R5-A@300` (`v1`) | `R6-12m` (`v2`) | `R6-41m` (`v2`) | `R6-53m` (`v2`, default) |
| --- | ---: | ---: | ---: | ---: |
| `WorkspaceEntryV2` (`p1`, `p2`) | `4,014,080` (`r=128`) | `1,085,480` (`r=32`) | `3,379,240` (`r=64`, SwiGLU) | `3,379,240` (`r=64`, SwiGLU) |
| Joint `HaltProbe` (`halt.safetensors`) | `0` | `5,121` | `5,121` | `5,121` |
| Core Stem LoRA/BoRA (`L24..35`) | `23,543,808` (8 sites) | `6,430,720` (`r=8/24`, `b=1`) | `16,599,040` (`r=16/48`, `b=4`, split-B) | `16,599,040` (`r=16/48`, `b=4`, split-B) |
| Coda Stem LoRA/BoRA (`L36..39`) | `7,847,936` (8 sites) | `3,858,432` (`r=24`, `b=1`) | `7,732,224` (`r=48`, `b=4`) | `7,732,224` (`r=48`, `b=4`) |
| Kernel-defusing sites (`wo_a`, `wq_b`, `shexp_w2`) | `21,102,592` | **`0`** | **`0`** | **`0`** |
| MoE Router Bias (`p1/p2` core + single coda) | `0` | `10,752` | `10,752` | `10,752` |
| MoE Router LoRA (`L24..35`) | `0` | `528,384` (`r=8`) | `1,695,744` (`r=24`, split-B) | `1,695,744` (`r=24`, split-B) |
| Sparse Indexer `weights_proj` LoRA (`L24, 28, 32`) | `0` | `124,416` (`r=8`) | `248,832` (`r=16`) | `248,832` (`r=16`) |
| Pass-1+ `LoopSwiGLU` side-branch (`L24..35`) | `0` | `0` (`d_mid=0`) | `11,796,480` (`d_mid=64`) | `23,592,960` (`d_mid=128`) |
| Per-Pass `Q-Temp` (`[64]`, `L24..35`) | `0` | `0` | `1,536` | `1,536` |
| Per-Pass `LayerScale_p` (`[2]`, `L24..35`) | `0` | `0` | `48` | `48` |
| Per-Layer `mHC` Stream-Mix Deltas (`L24..39`) | `0` | `864` | `864` | `864` |
| Multiplicative `IterAdaLN` (`L24..39`) | `0` | `163,840` | `163,840` | `163,840` |
| Horizon `tau_lora_scale` (`L24..35`) | `0` | `24` | `24` | `24` |
| **Core Adapter Total (`core/adapter.safetensors`)** | `23,543,808` | `7,216,288` | `30,474,072` | `42,270,552` |
| **Coda Adapter Total (`coda/adapter.safetensors`)** | `7,847,936` | `3,901,144` | `7,775,312` | `7,775,312` |
| **Grand Total** | **`35,405,824`** | **`12,208,033`** | **`41,633,745`** | **`53,430,225`** |

---

## 2. Exact Mathematical Specification & Safetensors Keys

All loop adapter computation executes in `FP32` and casts back to activation dtype.

### 2.1 `WorkspaceEntryV2` (`entry.safetensors`)

Per pass `q = 1..passes-1`:
- Keys: `entry.p{q}.{gs, a, b, h_loop, norm_s, norm_a, pre_beta, tau_gs_delta}`, plus optional SwiGLU `entry.p{q}.a_up` (`[2*D, r]`, init $\mathcal{N}(0, 1/(2D))$ when `entry_swiglu=True`).
- Normalization & Birkhoff $B_4$ mixing:
  $$n_s = \frac{s}{\text{rms}(s)} \odot \text{norm}_s, \qquad n_a = \frac{a}{\text{rms}(a)} \odot \text{norm}_a, \qquad \hat{s} = n_s \frac{\text{rms}(a)}{\text{rms}(n_s)}$$
  $$H_{\text{loop}} = \text{Sinkhorn}_{10}(h_{\text{loop}}) \in B_4, \qquad s_{\text{mixed}} = H_{\text{loop}}\,\hat{s}$$
- Low-rank delta (`concat = [n_s || n_a]`):
  - `entry_swiglu=True`: $\Delta = \bigl(\text{SiLU}(\text{concat}\, A) \odot (\text{concat}\, A_{\text{up}})\bigr)\, B$
  - `entry_swiglu=False`: $\Delta = (\text{concat}\, A)\, B$
- Horizon-conditioned RLT gate ($\tau = p / \max(1, T - 1)$, $b_{\text{gs}} = -3.0$):
  $$\alpha = \sigma(g_s + b_{\text{gs}} + \tau \, \Delta g_s^{(\tau)})$$
  - `entry_ortho_inj=True`: $s_{\text{orth}} = s_{\text{mixed}} - \frac{\langle s_{\text{mixed}}, a \rangle}{\|a\|_2^2 + \epsilon} a$, $\quad x_{\text{in}} = a + \alpha \odot s_{\text{orth}} + \Delta$
  - `entry_ortho_inj=False`: $x_{\text{in}} = a + \alpha \odot (s_{\text{mixed}} - a) + \Delta$
- Pre-mix residual: $\beta = \sigma(\text{pre\_beta})$, $\text{pre\_in} = (1 - \beta)\odot a_{\text{pre}} + \beta \odot s_{\text{pre}}$.

### 2.2 BoRA (`bora_blocks = b`) + HydraLoRA Pass-Split `B_p`

- Core (`L24..35`) when `pass_split_b=True`: shared `blocks.{L}.{prefix}.lora_a` (`[in, r]`), pass-specific `blocks.{L}.{prefix}.p{q}.lora_b` (`[r, out]`, zero-init), and when `b > 1`, `blocks.{L}.{prefix}.p{q}.bora_sigma` (`[b, b, r]`, init `eye(b)[:, :, None]` broadcast to `[b, b, r]`).
- Coda (`L36..39`) or `pass_split_b=False`: `blocks.{L}.{prefix}.lora_a`, `blocks.{L}.{prefix}.lora_b`, optional `blocks.{L}.{prefix}.bora_sigma` (`[b, b, r]`).
- Exact BoRA einsum (`x: [T, b, in//b]`, `A: [b, in//b, r]`, `B: [b, r, out//b]` via `B_raw.view(r, b, out//b).transpose(0, 1)`, `sigma: [b, b, r]`):
  $$h = \text{einsum}(\text{"tju,juk->tjk"}, x, A), \quad z = \text{einsum}(\text{"ijk,tjk->tik"}, \sigma, h), \quad y = \text{einsum}(\text{"tik,ikv->tiv"}, z, B).\text{reshape}(T, \text{out})$$

### 2.3 Pass-Split Router LoRA, `LoopSwiGLU`, `Q-Temp`, `LayerScale_p`, `mHC`, `IterAdaLN`, `HaltProbe`

- **Pass-split `router_lora`:** core shared `blocks.{L}.ffn.gate.lora_a` (`[D, r_r]`) + `blocks.{L}.ffn.gate.p{q}.lora_b` (`[r_r, E]`) when `router_pass_split_b=True`.
- **Pass-1+ `LoopSwiGLU` (`L24..35`, `loop_mlp_dim > 0`):** parallel to `shared_expert` on normalized `ffn_in`:
  `blocks.{L}.loop_mlp.{w_gate [D, d_mid], w_up [D, d_mid], w_down [d_mid, D]}` (`w_gate`, `w_up` $\sim \mathcal{N}(0, 1/D)$, `w_down = 0`), active only when `pass_idx >= 1`:
  $$\text{ffn\_out} \mathrel{+}= \bigl(\text{SiLU}(\text{ffn\_in}\, W_{\text{gate}}) \odot (\text{ffn\_in}\, W_{\text{up}})\bigr)\, W_{\text{down}}$$
- **Per-Pass `Q-Temp` (`L24..35`):** `blocks.{L}.attn.p{q}.q_temp` (`[num_heads]`, zero-init), scales Q heads by `(1.0 + q_temp)` on Pass `p >= 1`.
- **Per-Pass `LayerScale_p` (`L24..35`):** `blocks.{L}.p{q}.layerscale` (`[2]`, zero-init `(attn_ls, ffn_ls)`), scales `attn_out` by `1 + attn_ls` and `ffn_out` by `1 + ffn_ls` before mHC post-merge on Pass `p >= 1`.
- **Multiplicative `IterAdaLN` (`L24..39`):** $w_{\text{eff}} = w_{\text{base}} \odot (1 + \Delta w)$.
- **Per-Layer `mHC` Stream-Mix Deltas (`L24..39`):** `blocks.{L}.mhc.{attn,ffn}_{base,scale}_delta` (`[24]` / `[3]`, zero-init).
- **Sparse Indexer LoRA (`L24, L28, L32`):** `blocks.{L}.attn.indexer.weights_proj.lora_{a|b}` (`[5120, r_i]`, `[r_i, 64]`).
- **Joint `HaltProbe` (`halt.safetensors`):** `halt.proj_w` (`[5120, 1]`), `halt.proj_b` (`[1]`) on detached `s_0.mean(dim=-2)`, verified via `halt_sha256` in `loop.json`.
- **Adaptive LoopCD-Hidden (`adaptive_loop_cd_hidden`):** scales contrast $\omega$ by state velocity and $(1 - p_{\text{halt}})$ with Pass-2 oscillation damping when $\cos(s_p - s_{p-1}, s_{p-1} - s_{p-2}) < 0$.

---

## 3. Three-Stage Training & Data Pipeline (`~$119` RunPod Budget)

1. **Stage 0 — Spark Best-of-N Mining + Decontamination (`scripts/mine_spark_dataset.py`):**
   - Retains BOTH passing and failing `T=1` traces (`1 <= passed <= k//2`) + `p_pass_t1`.
   - Decontaminates against LiveCodeBench v6 (8-gram Jaccard `>= 0.5` + 13-gram exact match).
   - Optional judge (`--judge-provider gemini|openai`, default model `gemini-4-neon`, key from `GEMINI_API_KEY`): REDI first-error-span pinpointing, lucky-pass false-positive filtering, conceptual-hint on-policy retry for `0/k` hard prompts (hint dropped in saved row), and non-verifiable pairwise rubric scoring.
   - Mixes `12%` pure-CPU synthetic multi-hop variable-tracking & pointer-chasing priming rows.
2. **Stage 1 — SFT + REDI + LoRA-Muon + FAMO (`sft_redi`, `~$52`):**
   - `LoRAMuonOptimizer` (5-step Newton-Schulz on LoRA/BoRA `(A, B)` pairs + split weight decay + Muon on 2D `WorkspaceEntry`/`LoopSwiGLU` + AdamW on 1D params).
   - `FAMOLossBalancer` dynamically balances `deep_supervision_loss`, `difficulty_weighted_ce_loss`, `redi_critical_token_loss`, `selective_entropy_kl_loss`, `stopping_guard_loss`, `routing_complementarity_loss`, `rld_update_norm_loss`, and `halt_probe_loss`.
   - `allocate_gora_ranks` supports gradient-sensitivity rank reallocation under fixed budget; `AdapterEMA(decay=0.985)` tracks smooth eval/export weights.
3. **Stage 1.5 — Spark Cross-Loop `OPDVR` (`opdvr`, `~$22`):**
   - `scripts/score_opdvr_spark.py` generates `T=2` student rollouts, verifies them, queries sparse top-K (`K=64`) teacher logprobs from `T=3` / `T=2+LoopCD-Logits`, and writes `.jsonl` + `.npz` shards for `opdvr_cross_loop_loss`.
4. **Stage 2 — Counterfactual `RLTT + SAPO + Dr.GRPO + LUFFY` (`rltt_sapo`, `~$45`):**
   - `rltt_sapo_loss` combines counterfactual depth advantage `R(T=2) - R_bar(T=1)` (Dr.GRPO mean-only normalization), trajectory credit across passes, SAPO asymmetric sigmoid trust-region gate (`tau_pos=1.0`, `tau_neg=1.05`), and LUFFY off-policy reshaping (`p_theta / (p_theta + beta)`).
