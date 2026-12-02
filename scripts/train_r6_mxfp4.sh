#!/usr/bin/env bash
# Ready-to-run R6 (sushi-dsv41-loop-v2) 3-stage RunPod workflow (~$119 budget):
#   Stage 1   (sft_redi):  Boundary-hard SFT + REDI critical-token negative REINFORCE +
#                          LoRA-Muon + FAMO + RLD + HaltProbe + AdapterEMA
#   Stage 1.5 (opdvr):     Cross-loop On-Policy Distillation vs Spark T=3/LoopCD top-K shards
#   Stage 2   (rltt_sapo): RLTT + SAPO + Dr.GRPO + LUFFY counterfactual depth RL
#
# Usage:
#   DRY_RUN=1 bash scripts/train_r6_mxfp4.sh --preset 53m --stage all
#   bash scripts/train_r6_mxfp4.sh --preset 41m --stage sft_redi

set -euo pipefail

PRESET="53m"
STAGE="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="${2:?--preset requires 53m|41m|12m}"
      shift 2
      ;;
    --stage)
      STAGE="${2:?--stage requires all|sft_redi|opdvr|rltt_sapo}"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "${PRESET}" in
  53m)
    ENTRY_RANK=64
    ENTRY_SWIGLU=1
    ENTRY_ORTHO_INJ=1
    LORA_RANKS="24-31:16,32-39:48"
    BORA_BLOCKS=4
    PASS_SPLIT_B=1
    ROUTER_LORA_RANK=24
    ROUTER_PASS_SPLIT_B=1
    INDEXER_LORA_RANK=16
    LOOP_MLP_DIM=128
    USE_Q_TEMP=1
    USE_LAYERSCALE_P=1
    PARAM_COUNT="53,430,225"
    ;;
  41m)
    ENTRY_RANK=64
    ENTRY_SWIGLU=1
    ENTRY_ORTHO_INJ=1
    LORA_RANKS="24-31:16,32-39:48"
    BORA_BLOCKS=4
    PASS_SPLIT_B=1
    ROUTER_LORA_RANK=24
    ROUTER_PASS_SPLIT_B=1
    INDEXER_LORA_RANK=16
    LOOP_MLP_DIM=64
    USE_Q_TEMP=1
    USE_LAYERSCALE_P=1
    PARAM_COUNT="41,633,745"
    ;;
  12m)
    ENTRY_RANK=32
    ENTRY_SWIGLU=0
    ENTRY_ORTHO_INJ=0
    LORA_RANKS="24-31:8,32-39:24"
    BORA_BLOCKS=1
    PASS_SPLIT_B=0
    ROUTER_LORA_RANK=8
    ROUTER_PASS_SPLIT_B=0
    INDEXER_LORA_RANK=8
    LOOP_MLP_DIM=0
    USE_Q_TEMP=0
    USE_LAYERSCALE_P=0
    PARAM_COUNT="12,208,033"
    ;;
  *)
    echo "Unsupported --preset '${PRESET}' (expected 53m|41m|12m)" >&2
    exit 2
    ;;
esac

case "${STAGE}" in
  all|sft_redi|opdvr|rltt_sapo) ;;
  *)
    echo "Unsupported --stage '${STAGE}' (expected all|sft_redi|opdvr|rltt_sapo)" >&2
    exit 2
    ;;
esac

# --- Paths (override via environment variables) ---
TRAINER_REPO="${TRAINER_REPO:-$HOME/mlx-stq-trainer}"
MXFP4_PRELUDE_DIR="${MXFP4_PRELUDE_DIR:-/data/dsv41/boundary20_mxfp4_80pct}"
STQ_PRELUDE_DIR="${STQ_PRELUDE_DIR:-/data/dsv41/boundary20_stq_20pct}"
OPDVR_SHARDS_DIR="${OPDVR_SHARDS_DIR:-/data/dsv41/opdvr_spark_shards}"
RLVR_PROMPTS_JSONL="${RLVR_PROMPTS_JSONL:-/data/dsv41/r6_boundary_hard.jsonl}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-/data/models/deepseek-v4.1-mxfp4}"
RUN_NAME="${RUN_NAME:-r6_${PRESET}_mxfp4_v2}"
OUT_DIR="${OUT_DIR:-/data/runs/${RUN_NAME}}"
EXPORT_DIR="${EXPORT_DIR:-${OUT_DIR}/export_sushi_v2}"
R6_PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- Shared architecture flags ---
TARGETS="wq_a,wkv,wo_b,shexp_w1,shexp_w3"
INDEXER_LAYERS="24,28,32"
ARCH_ARGS=(
  --loop-format "sushi-dsv41-loop-v2"
  --preset "${PRESET}"
  --core-start 24
  --core-end 36
  --passes 3
  --entry-rank "${ENTRY_RANK}"
  --entry-gate-mode "rlt"
  --entry-gs-bias "-3.0"
  --entry-sinkhorn-iters 10
  --entry-swiglu "${ENTRY_SWIGLU}"
  --entry-ortho-inj "${ENTRY_ORTHO_INJ}"
  --targets "${TARGETS}"
  --lora-ranks "${LORA_RANKS}"
  --lora-scale "2.0"
  --bora-blocks "${BORA_BLOCKS}"
  --pass-split-b "${PASS_SPLIT_B}"
  --use-router-bias
  --per-pass-router-bias
  --use-router-lora
  --router-lora-rank "${ROUTER_LORA_RANK}"
  --router-pass-split-b "${ROUTER_PASS_SPLIT_B}"
  --loop-mlp-dim "${LOOP_MLP_DIM}"
  --use-q-temp "${USE_Q_TEMP}"
  --use-layerscale-p "${USE_LAYERSCALE_P}"
  --num-heads 64
  --use-mhc-deltas
  --indexer-layers "${INDEXER_LAYERS}"
  --indexer-lora-rank "${INDEXER_LORA_RANK}"
  --use-halt-probe
  --use-iter-adaln
  --use-tau-lora-scale
)

DRY_RUN="${DRY_RUN:-0}"

echo "=== R6-${PRESET} (sushi-dsv41-loop-v2, ${PARAM_COUNT} params) 3-Stage RunPod Plan (~\$119) ==="
echo "  Preset / Stage:    ${PRESET} / ${STAGE}"
echo "  Base model:        ${BASE_MODEL_DIR}"
echo "  Prelude 80/20:     ${MXFP4_PRELUDE_DIR} + ${STQ_PRELUDE_DIR}"
echo "  Targets (0 defuse):${TARGETS} (BoRA=${BORA_BLOCKS}, pass_split_b=${PASS_SPLIT_B}, loop_mlp=${LOOP_MLP_DIM})"
echo "  Depth-wgt ranks:   ${LORA_RANKS} (router_r=${ROUTER_LORA_RANK}, indexer_r=${INDEXER_LORA_RANK})"
echo "  Optimizer:         LoRAMuon (NS-5) + FAMO + AdapterEMA(0.985)"
echo "  Export dir:        ${EXPORT_DIR}"

CMD_STAGE1=(
  python3 -m exl3_mlx.loop_sft
  --model-dir "${BASE_MODEL_DIR}"
  --prelude-shards "${MXFP4_PRELUDE_DIR}:0.80" "${STQ_PRELUDE_DIR}:0.20"
  --output-dir "${OUT_DIR}/stage1_sft_redi"
  "${ARCH_ARGS[@]}"
  --optimizer "lora_muon"
  --use-famo
  --steps "${STAGE1_STEPS:-650}"
  --warmup-steps 35
  --grad-accum 16
  --lr-lora-a "3e-5"
  --lr-lora-b "3e-4"
  --lr-muon-2d "3e-4"
  --lr-adamw-1d "1e-3"
  --redi-neg-alpha "0.15"
  --rld-floor "0.05"
  --rld-ceiling "0.60"
  --difficulty-ce-gamma "0.75"
  --halt-loss-weight "0.05"
  --halt-target-loop-frac "0.35"
  --selective-kl-weight "0.15"
  --stopping-guard-weight "0.10"
  --router-diversity-weight "0.02"
  --s0-jitter-prob "0.25"
  --s0-jitter-rel-std "0.015"
  --ema-decay "0.985"
)

CMD_STAGE15=(
  python3 -m exl3_mlx.loop_opdvr
  --model-dir "${BASE_MODEL_DIR}"
  --init-from "${OUT_DIR}/stage1_sft_redi"
  --opdvr-shards "${OPDVR_SHARDS_DIR}"
  --output-dir "${OUT_DIR}/stage15_opdvr"
  "${ARCH_ARGS[@]}"
  --optimizer "lora_muon"
  --steps "${STAGE15_STEPS:-150}"
  --opdvr-top-k 64
  --opdvr-margin "0.0"
  --ema-decay "0.985"
)

CMD_STAGE2=(
  python3 -m exl3_mlx.loop_rltt_sapo
  --model-dir "${BASE_MODEL_DIR}"
  --init-from "${OUT_DIR}/stage15_opdvr"
  --prompts-jsonl "${RLVR_PROMPTS_JSONL}"
  --output-dir "${OUT_DIR}/stage2_rltt_sapo"
  "${ARCH_ARGS[@]}"
  --optimizer "lora_muon"
  --steps "${STAGE2_STEPS:-180}"
  --sapo-tau-pos "1.0"
  --sapo-tau-neg "1.05"
  --luffy-beta "0.1"
  --kl-beta "0.01"
  --export-v2-dir "${EXPORT_DIR}"
)

CMD_VALIDATE=(
  python3 -m r6_loop.export_v2 --validate "${EXPORT_DIR}"
)

run_step() {
  local label="$1"
  shift
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo ""
    echo "[DRY_RUN=1] ${label}:"
    printf '  %q' "$@"
    echo ""
  else
    "$@"
  fi
}

if [[ "${DRY_RUN}" == "0" ]]; then
  export PYTHONPATH="${R6_PKG_DIR}:${TRAINER_REPO}:${PYTHONPATH:-}"
  mkdir -p "${OUT_DIR}" "${EXPORT_DIR}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "sft_redi" ]]; then
  run_step "Stage 1 — SFT + REDI + LoRA-Muon + FAMO (~\$52)" "${CMD_STAGE1[@]}"
fi
if [[ "${STAGE}" == "all" || "${STAGE}" == "opdvr" ]]; then
  run_step "Stage 1.5 — OPDVR Cross-Loop Reverse-KL (~\$22)" "${CMD_STAGE15[@]}"
fi
if [[ "${STAGE}" == "all" || "${STAGE}" == "rltt_sapo" ]]; then
  run_step "Stage 2 — RLTT + SAPO + Dr.GRPO + LUFFY (~\$45)" "${CMD_STAGE2[@]}"
  run_step "Post-Export v2 Validation" "${CMD_VALIDATE[@]}"
fi
