# `dsv41-loop-r6` — R6-53M / 41M / 12M Recurrent-Depth MoE Loop Adapter (`sushi-dsv41-loop-v2`)

Reference PyTorch architecture, training objectives, `LoRAMuon` / `FAMO` / `GoRA` / `AdapterEMA` optimization utilities, Spark Best-of-N miner + `OPDVR` scorer, `sushi-dsv41-loop-v2` exporter/validator, and unit test suite targeting DeepSeek-V4.1 and `spark-ds41f`.

See [SPEC_R6.md](SPEC_R6.md) for full equations, exact parameter tables, safetensors keys, and the 3-stage RunPod training workflow.

## Presets (All Zero Kernel De-Fusion)

| Preset | Total Params | `entry_rank` / SwiGLU / OrthoInj | Core/Coda Ranks | BoRA / Split-B | `LoopSwiGLU` `d_mid` | Router LoRA | Indexer LoRA | `Q-Temp` / `LayerScale_p` |
| --- | ---: | --- | --- | --- | ---: | --- | ---: | --- |
| **`53m`** (default) | **`53,430,225`** | `64` / Yes / Yes | `16` / `48` | `b=4` / Yes | `128` | `r=24` (split-B) | `r=16` | Yes / Yes |
| **`41m`** | **`41,633,745`** | `64` / Yes / Yes | `16` / `48` | `b=4` / Yes | `64` | `r=24` (split-B) | `r=16` | Yes / Yes |
| **`12m`** | **`12,208,033`** | `32` / No / No | `8` / `24` | `b=1` / No | `0` | `r=8` (shared-B) | `r=8` | No / No |

## Layout

- `r6_loop/config.py` — `R6Config.from_preset("53m"|"41m"|"12m")`, `synthetic_small`, `count_r6_parameters`, `count_r5_baseline_parameters`.
- `r6_loop/model.py` — `WorkspaceEntryV2` (SwiGLU + OrthoInj + Birkhoff $B_4$), `DepthWeightedLoRALayer` (`bora_lora_delta` + pass-split `B_p`), `PassConditionedRouterAdapter`, `LoopSwiGLU`, `MHCStreamMixDelta`, `IterAdaLN`, `HaltProbe`, `adaptive_loop_cd_hidden`, `R6LoopAdapter`, `SyntheticLoopBackbone`.
- `r6_loop/losses.py` — `deep_supervision_loss`, `difficulty_weighted_ce_loss`, `halt_probe_loss`, `redi_critical_token_loss`, `opdvr_cross_loop_loss`, `rltt_sapo_loss`, `rld_update_norm_loss`, `selective_entropy_kl_loss`, `stopping_guard_loss`, `routing_complementarity_loss`, `apply_activation_jitter`, `gspo_sequence_loss`.
- `r6_loop/optim.py` — `LoRAMuonOptimizer` (5-step Newton-Schulz + split WD + Muon + AdamW), `FAMOLossBalancer`, `allocate_gora_ranks`, `build_r6_param_groups`, `AdapterEMA`.
- `r6_loop/export_v2.py` — `export_v2_bundle`, `load_v2_bundle`, `validate_v2_bundle`, and `--make-test-fixture --preset 53m|41m|12m` CLI.
- `scripts/mine_spark_dataset.py` — Best-of-N hard-boundary multi-language (`--lang python|cpp|ts|rust|sql`) & multi-domain (`--mode coding|math|mc_shuffled|constraints|hermes_tool_replay|non_verifiable`) miner retaining passing + failing `T=1` traces, LiveCodeBench v6 decontamination, Gemini 4 Neon judge hooks, hint-assisted retry, and synthetic multi-hop priming generator.
- `scripts/score_opdvr_spark.py` — Generates verified `T=2` student rollouts and queries top-K (`K=64`) `T=3`/`LoopCD-Logits` teacher logprobs into `.jsonl`+`.npz` shards.
- `scripts/train_r6_mxfp4.sh` — 3-stage RunPod launcher (`--preset 53m|41m|12m --stage all|sft_redi|opdvr|rltt_sapo`).
- `tests/test_r6.py` — Comprehensive `pytest` suite verifying every preset, equation, optimizer, loss, export roundtrip, and miner/judge workflow.

## Quickstart

```bash
# Run full unit test suite
pytest -v

# Generate and validate a v2 fixture for any preset (53m | 41m | 12m)
python3 -m r6_loop.export_v2 --make-test-fixture /tmp/r6_53m --preset 53m --validate /tmp/r6_53m

# Dry-run the 3-stage RunPod workflow
DRY_RUN=1 bash scripts/train_r6_mxfp4.sh --preset 53m --stage all
```
