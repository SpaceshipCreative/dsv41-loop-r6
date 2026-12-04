#!/usr/bin/env bash
# Turnkey RunPod RLTT + SAPO + Dr.GRPO + LUFFY runner for r6-v2-coda2 (defaults to T=2-only).
# Fixes applied:
#   - Fresh-pod bootstrap (repos + venv + mlx[cuda12]) if missing
#   - Mandatory gold held-out validation (VAL_ROWS_JSONL passed first; never validates on rollouts)
#   - Mandatory retention anchors (RET_ROWS_JSONL, unless ALLOW_NO_RET=1)
#   - Required --model-dir and --keys passed to produce_mxfp4_boundary20.py
#   - Pure T=2-only training by default (--max-train-passes 2 --depth-curriculum 0:2=1.0), matching T=2 rollouts
#   - Raw warm-start default (INIT_USE_EMA=0) + warmup EMA (--ema-warmup)
#   - Constant Dr.GRPO normalization length (--dr-grpo-norm-len 4096) + RLOO shrinkage (kappa=1.5)
#   - Toggleable --recompute-old-logp (skip via RECOMPUTE_OLD_LOGP=0 when Spark/MLX parity probe passes)
set -euo pipefail

export PYTHONPATH=/workspace/mlx-stq-trainer/src
TRAINER_BRANCH="${TRAINER_BRANCH:-r6-53m}"
TRAINER_COMMIT="${TRAINER_COMMIT:?set TRAINER_COMMIT to the mlx-stq-trainer commit that carries the pre-spend fixes}"
EVAL_BENCH_JSONL="${EVAL_BENCH_JSONL:-/workspace/held_out_eval.bench.jsonl}"

PACK_DIR="${PACK_DIR:-/workspace/dsv41_mxfp4}"
DATA_DIR="${DATA_DIR:-/workspace/rltt_data}"
B20_DIR="${B20_DIR:-/workspace/b20_rltt_entries}"
VAL_ROWS_JSONL="${VAL_ROWS_JSONL:-}"
VAL_B20_DIR="${VAL_B20_DIR:-/workspace/b20_mxfp4_entries}"
VAL_ROWS="${VAL_ROWS:-32}"
ALLOW_ROLLOUT_VAL="${ALLOW_ROLLOUT_VAL:-0}"
RET_ROWS_JSONL="${RET_ROWS_JSONL:-}"
RET_B20_DIR="${RET_B20_DIR:-/workspace/b20_mxfp4_entries}"
RET_FRAC="${RET_FRAC:-0.15}"
ALLOW_NO_RET="${ALLOW_NO_RET:-0}"
INIT_CKPT="${INIT_CKPT:?INIT_CKPT must point to previous ckpt/step-XXXXXX or loop dir}"
INIT_USE_EMA="${INIT_USE_EMA:-0}"
OUT_DIR="${OUT_DIR:-/workspace/runs/r6_v2_coda2_rltt_sapo}"
STEPS="${STEPS:-85}"
ROWS_PER_STEP="${ROWS_PER_STEP:-4}"
PASS_TOKENS="${PASS_TOKENS:-8192}"
MAX_TRAIN_PASSES="${MAX_TRAIN_PASSES:-2}"
DEPTH_CURRICULUM="${DEPTH_CURRICULUM:-0:2=1.0}"
RECOMPUTE_OLD_LOGP="${RECOMPUTE_OLD_LOGP:-1}"
SAPO_TAU_POS="${SAPO_TAU_POS:-1.0}"
SAPO_TAU_NEG="${SAPO_TAU_NEG:-1.05}"
LUFFY_BETA="${LUFFY_BETA:-0.1}"
DR_GRPO_NORM_LEN="${DR_GRPO_NORM_LEN:-4096}"
RLOO_KAPPA="${RLOO_KAPPA:-1.5}"
LAM_KL="${LAM_KL:-0.02}"
KL_WINDOW="${KL_WINDOW:-256}"
KL_STRIDE="${KL_STRIDE:-64}"
GUARD_EOS="${GUARD_EOS:-1}"
LR="${LR:-1e-4}"
LORA_LR="${LORA_LR:-1.5e-5}"
PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-35}"
FAST_SPEC_BATCH="${FAST_SPEC_BATCH:-0}"

if [ -z "${VAL_ROWS_JSONL}" ] && [ "${ALLOW_ROLLOUT_VAL}" != "1" ]; then
  echo "ERROR: VAL_ROWS_JSONL must point to a gold held-out validation JSONL (set ALLOW_ROLLOUT_VAL=1 to override)." >&2
  exit 1
fi
if [ -z "${RET_ROWS_JSONL}" ] && [ "${ALLOW_NO_RET}" != "1" ]; then
  echo "ERROR: RET_ROWS_JSONL must point to retention anchors JSONL (set ALLOW_NO_RET=1 to disable retention)." >&2
  exit 1
fi
if [ ! -s "${EVAL_BENCH_JSONL}" ]; then
  echo "ERROR: EVAL_BENCH_JSONL not found or empty: ${EVAL_BENCH_JSONL}" >&2
  exit 1
fi

# 0. Fresh-pod bootstrap (repos + venv + mlx[cuda12]) if not already present
mkdir -p /workspace
if [ ! -d /workspace/mlx-stq-trainer ]; then
  git clone --branch "${TRAINER_BRANCH}" --single-branch https://github.com/SpaceshipCreative/mlx-stq-trainer.git /workspace/mlx-stq-trainer
else
  git -C /workspace/mlx-stq-trainer fetch origin "${TRAINER_BRANCH}"
fi
git -C /workspace/mlx-stq-trainer checkout --detach "${TRAINER_COMMIT}"
if [ ! -d /workspace/dsv41-loop-r6 ]; then
  git clone --branch main --single-branch https://github.com/SpaceshipCreative/dsv41-loop-r6.git /workspace/dsv41-loop-r6
fi
if [ ! -x /workspace/.venv/bin/python ]; then
  python3 -m venv /workspace/.venv
  /workspace/.venv/bin/python -m pip install --upgrade pip -q
  /workspace/.venv/bin/python -m pip install -q "mlx[cuda12]" "nvidia-cuda-runtime-cu12>=12.9,<13" huggingface_hub hf_transfer tokenizers safetensors numpy pyarrow
fi
PY=/workspace/.venv/bin/python
export HF_HUB_ENABLE_HF_TRANSFER=1

cat > /workspace/JOB.json << EOF
{"job": "r6-v2-coda2-rltt-sapo", "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "out_dir": "${OUT_DIR}", "steps": ${STEPS}, "trainer_commit": "$(git -C /workspace/mlx-stq-trainer rev-parse HEAD)", "dsv41_loop_r6_commit": "$(git -C /workspace/dsv41-loop-r6 rev-parse HEAD)"}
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
    --bench-jsonl "${EVAL_BENCH_JSONL}" \
    --out-rows "${ROWS_CLEAN}"
fi

if [ ! -d "${B20_DIR}" ] || [ -z "$(ls -A "${B20_DIR}" 2>/dev/null || true)" ]; then
  EXL3_QUERY_CHUNK=128 "${PY}" /workspace/mlx-stq-trainer/tools/produce_mxfp4_boundary20.py \
    --model-dir "${PACK_DIR}" \
    --rows-npz "${DATA_DIR}/rows_rltt.npz" \
    --keys "${DATA_DIR}/keys.txt" \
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
export EXL3_HEAD_ASYNC="${EXL3_HEAD_ASYNC:-0}"
export EXL3_KEEP_ATTN_SIDE="${EXL3_KEEP_ATTN_SIDE:-0}"

ENTRIES_ARG="${B20_DIR}"
ROWS_ARGS=()
if [ -n "${VAL_ROWS_JSONL}" ]; then
  if [ ! -f "${VAL_ROWS_JSONL}" ]; then
    echo "ERROR: VAL_ROWS_JSONL not found: ${VAL_ROWS_JSONL}" >&2
    exit 1
  fi
  ROWS_ARGS+=(--rows "${VAL_ROWS_JSONL}")
  if [ -d "${VAL_B20_DIR}" ] && [[ ",${ENTRIES_ARG}," != *",${VAL_B20_DIR},"* ]]; then
    ENTRIES_ARG="${ENTRIES_ARG},${VAL_B20_DIR}"
  fi
fi
ROWS_ARGS+=(--rows "${ROWS_CLEAN}")
if [ -n "${RET_ROWS_JSONL}" ] && [ "${RET_ROWS_JSONL}" != "${VAL_ROWS_JSONL}" ]; then  # the same file is loaded once
  if [ ! -f "${RET_ROWS_JSONL}" ]; then
    echo "ERROR: RET_ROWS_JSONL not found: ${RET_ROWS_JSONL}" >&2
    exit 1
  fi
  ROWS_ARGS+=(--rows "${RET_ROWS_JSONL}")
  if [ -d "${RET_B20_DIR}" ] && [[ ",${ENTRIES_ARG}," != *",${RET_B20_DIR},"* ]]; then
    ENTRIES_ARG="${ENTRIES_ARG},${RET_B20_DIR}"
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

RECOMPUTE_EXTRA=()
if [ "${RECOMPUTE_OLD_LOGP}" = "1" ]; then
  RECOMPUTE_EXTRA+=(--recompute-old-logp)
fi

SPEED_EXTRA=()
if [ "${FAST_SPEC_BATCH}" = "1" ]; then
  SPEED_EXTRA+=(--fast-spec-batch)
fi

GUARD_EOS_EXTRA=()
if [ "${GUARD_EOS}" = "1" ]; then
  GUARD_EOS_EXTRA+=(--guard-eos)
fi

"${PY}" /workspace/mlx-stq-trainer/tools/loop_sft_train.py \
  --pack "${PACK_DIR}" \
  --entries "${ENTRIES_ARG}" \
  "${ROWS_ARGS[@]}" \
  --out "${OUT_DIR}" \
  --init-from "${INIT_CKPT}" \
  "${INIT_EXTRA[@]}" \
  "${NPZ_ARGS[@]}" \
  "${RECOMPUTE_EXTRA[@]}" \
  "${SPEED_EXTRA[@]}" \
  --stage rltt_sapo \
  --ret-frac "${RET_FRAC}" \
  --sapo-tau-pos "${SAPO_TAU_POS}" \
  --sapo-tau-neg "${SAPO_TAU_NEG}" \
  --luffy-beta "${LUFFY_BETA}" \
  --dr-grpo-norm-len "${DR_GRPO_NORM_LEN}" \
  --rloo-shrinkage-kappa "${RLOO_KAPPA}" \
  --optimizer lora_muon \
  --steps "${STEPS}" \
  --rows-per-step "${ROWS_PER_STEP}" \
  --rows-per-pass "${ROWS_PER_STEP}" \
  --pass-tokens "${PASS_TOKENS}" \
  --max-train-passes "${MAX_TRAIN_PASSES}" \
  --depth-curriculum "${DEPTH_CURRICULUM}" \
  --lam-kl "${LAM_KL}" \
  --kl-window "${KL_WINDOW}" \
  --kl-stride "${KL_STRIDE}" \
  --lam-stop 0.10 \
  --stop-ce-mask-below 250 \
  "${GUARD_EOS_EXTRA[@]}" \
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
  --val-rows "${VAL_ROWS}" \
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
