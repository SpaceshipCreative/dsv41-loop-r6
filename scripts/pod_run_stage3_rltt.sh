#!/usr/bin/env bash
# Turnkey RunPod Round 3 (RLTT + SAPO + Dr.GRPO + LUFFY) runner for r6-v2-coda2.
# Fixes applied:
#   - Constant Dr.GRPO normalization length (--dr-grpo-norm-len 4096, no length bias)
#   - Intermediate RL heads disabled (no --deep-sup-weights in RLTT)
#   - Exact step-0 LoopModel old_logp recompute (--recompute-old-logp, zero vLLM/MLX drift)
#   - RLOO shrinkage baseline (--rloo-shrinkage-kappa 1.5) + warmup EMA (--ema-warmup)
#   - Optional retention replay anchors (RET_ROWS_JSONL, --ret-frac 0.15)
set -euo pipefail

export PYTHONPATH=/workspace/mlx-stq-trainer/src
PY=/workspace/.venv/bin/python

PACK_DIR="${PACK_DIR:-/workspace/dsv41_mxfp4}"
DATA_DIR="${DATA_DIR:-/workspace/rltt_data}"
B20_DIR="${B20_DIR:-/workspace/b20_rltt_entries}"
RET_ROWS_JSONL="${RET_ROWS_JSONL:-}"
RET_B20_DIR="${RET_B20_DIR:-/workspace/b20_mxfp4_entries}"
RET_FRAC="${RET_FRAC:-0.15}"
INIT_CKPT="${INIT_CKPT:?INIT_CKPT must point to Round 2 Cycle 2 ckpt/step-XXXXXX or loop dir}"
INIT_USE_EMA="${INIT_USE_EMA:-1}"
OUT_DIR="${OUT_DIR:-/workspace/runs/r6_v2_coda2_rltt_sapo}"
STEPS="${STEPS:-85}"
ROWS_PER_STEP="${ROWS_PER_STEP:-4}"
PASS_TOKENS="${PASS_TOKENS:-6144}"
SAPO_TAU_POS="${SAPO_TAU_POS:-1.0}"
SAPO_TAU_NEG="${SAPO_TAU_NEG:-1.05}"
LUFFY_BETA="${LUFFY_BETA:-0.1}"
DR_GRPO_NORM_LEN="${DR_GRPO_NORM_LEN:-4096}"
RLOO_KAPPA="${RLOO_KAPPA:-1.5}"
LAM_KL="${LAM_KL:-0.02}"
LR="${LR:-1e-4}"
LORA_LR="${LORA_LR:-1.5e-5}"
PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-35}"

cat > /workspace/JOB.json << EOF
{"job": "r6-v2-coda2-rltt-sapo", "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "out_dir": "${OUT_DIR}", "steps": ${STEPS}}
EOF

if [ ! -f /usr/local/cuda/include/cuda_fp4.h ]; then
  CUDA_INC="$("${PY}" -c 'import nvidia.cuda_runtime as m, pathlib; print(pathlib.Path(m.__file__).parent / "include")')"
  cp -f "${CUDA_INC}"/cuda_fp8* "${CUDA_INC}"/cuda_fp4* "${CUDA_INC}"/cuda_bf16* "${CUDA_INC}"/cuda_fp16* /usr/local/cuda/include/ 2>/dev/null || true
fi

mkdir -p "${PACK_DIR}"
"${PY}" - << PY
import concurrent.futures
from pathlib import Path
from huggingface_hub import hf_hub_download

repo = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
dst = Path("${PACK_DIR}")
files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"] + [
    f"model-{i:05d}-of-00048.safetensors" for i in range(23, 44)
]
missing = [f for f in files if not (dst / f).is_file()]
print(f"[rltt] consumer shards missing: {len(missing)}/{len(files)}", flush=True)
if missing:
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda fn: hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst)), missing))
PY

ROWS_CLEAN="${DATA_DIR}/rows_rltt.clean.jsonl"
if [ ! -f "${DATA_DIR}/rows_rltt.clean.decontam.json" ]; then
  "${PY}" /workspace/mlx-stq-trainer/tools/loop_decontam.py \
    --tokenizer "${PACK_DIR}/tokenizer.json" \
    --rows "${DATA_DIR}/rows_rltt.jsonl" \
    --lcb /workspace/problems_lcb60_plus.jsonl \
    --out-rows "${ROWS_CLEAN}"
fi

if [ ! -d "${B20_DIR}" ] || [ -z "$(ls -A "${B20_DIR}" 2>/dev/null || true)" ]; then
  EXL3_QUERY_CHUNK=128 "${PY}" /workspace/mlx-stq-trainer/tools/produce_mxfp4_boundary20.py \
    --rows-npz "${DATA_DIR}/rows_rltt.npz" \
    --out "${B20_DIR}" \
    --cleanup-prefix-shards
fi

export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-${PIN_LAYERS}}"
export EXL3_QMM_TOKEN_CHUNK="${EXL3_QMM_TOKEN_CHUNK:-2048}"
export EXL3_QMM_CONCAT_ROWS="${EXL3_QMM_CONCAT_ROWS:-0}"
export EXL3_QUERY_CHUNK="${EXL3_QUERY_CHUNK:-128}"
export EXL3_TOKEN_CHUNK="${EXL3_TOKEN_CHUNK:-4096}"
export EXL3_EXPERT_CHUNK="${EXL3_EXPERT_CHUNK:-32}"
export EXL3_HEAD_CHUNK="${EXL3_HEAD_CHUNK:-256}"
export EXL3_KEEP_ATTN_SIDE="${EXL3_KEEP_ATTN_SIDE:-0}"

ENTRIES_ARG="${B20_DIR}"
ROWS_ARGS=(--rows "${ROWS_CLEAN}")
if [ -n "${RET_ROWS_JSONL}" ] && [ -f "${RET_ROWS_JSONL}" ]; then
  ROWS_ARGS+=(--rows "${RET_ROWS_JSONL}")
  if [ -d "${RET_B20_DIR}" ] && [ "${RET_B20_DIR}" != "${B20_DIR}" ]; then
    ENTRIES_ARG="${B20_DIR},${RET_B20_DIR}"
  fi
fi

NPZ_ARGS=()
for f in "${DATA_DIR}"/rltt_shard_*.npz; do
  [ -f "$f" ] && NPZ_ARGS+=(--opdvr-npz "$f")
done

INIT_EXTRA=()
if [ "${INIT_USE_EMA}" = "1" ]; then
  INIT_EXTRA+=(--init-ema)
fi

"${PY}" /workspace/mlx-stq-trainer/tools/loop_sft_train.py \
  --pack "${PACK_DIR}" \
  --entries "${ENTRIES_ARG}" \
  "${ROWS_ARGS[@]}" \
  --out "${OUT_DIR}" \
  --init-from "${INIT_CKPT}" \
  "${INIT_EXTRA[@]}" \
  "${NPZ_ARGS[@]}" \
  --stage rltt_sapo \
  --ret-frac "${RET_FRAC}" \
  --sapo-tau-pos "${SAPO_TAU_POS}" \
  --sapo-tau-neg "${SAPO_TAU_NEG}" \
  --luffy-beta "${LUFFY_BETA}" \
  --dr-grpo-norm-len "${DR_GRPO_NORM_LEN}" \
  --rloo-shrinkage-kappa "${RLOO_KAPPA}" \
  --recompute-old-logp \
  --optimizer lora_muon \
  --steps "${STEPS}" \
  --rows-per-step "${ROWS_PER_STEP}" \
  --rows-per-pass "${ROWS_PER_STEP}" \
  --pass-tokens "${PASS_TOKENS}" \
  --max-train-passes 3 \
  --depth-curriculum "0:2=0.5,3=0.5" \
  --lam-kl "${LAM_KL}" \
  --lam-stop 0.10 \
  --stop-ce-mask-below 250 \
  --lam-rld 0.03 \
  --rld-floor 0.05 \
  --rld-ceiling 0.55 \
  --ema-decay 0.985 \
  --ema-warmup \
  --lr "${LR}" \
  --gate-lr-mult 6.0 \
  --lora-lr "${LORA_LR}" \
  --lora-b-lr-mult 10.0 \
  --router-lr 5e-4 \
  --gate-clip 0.5 \
  --ckpt-every "${STEPS}" \
  --val-every "${STEPS}" \
  --val-rows 16 \
  --independent-cursors \
  --no-power-check

FINAL_CKPT="$(ls -1d "${OUT_DIR}"/ckpt/step-* | sort | tail -n 1)"
"${PY}" /workspace/mlx-stq-trainer/tools/loop_export_sushi.py "${FINAL_CKPT}" --out "${OUT_DIR}/export_sushi_v2_ema" --ema
"${PY}" /workspace/mlx-stq-trainer/tools/loop_export_sushi.py "${FINAL_CKPT}" --out "${OUT_DIR}/export_sushi_v2_raw"
if "${PY}" -c "import torch" 2>/dev/null; then
  PYTHONPATH=/workspace/dsv41-loop-r6 "${PY}" -m r6_loop.export_v2 --validate "${OUT_DIR}/export_sushi_v2_ema"
  PYTHONPATH=/workspace/dsv41-loop-r6 "${PY}" -m r6_loop.export_v2 --validate "${OUT_DIR}/export_sushi_v2_raw"
else
  echo "[stage3] skipping torch-based r6_loop.export_v2 --validate (torch not installed; loop_export_sushi.py already validated via X.check())"
fi
echo "=== STAGE 3 RLTT+SAPO COMPLETE: ${OUT_DIR} ==="
