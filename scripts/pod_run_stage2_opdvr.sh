#!/usr/bin/env bash
# Turnkey RunPod Round 2 (OPDVR cross-loop distillation) runner for r6-v2-coda2.
# Bootstraps a fresh pod if needed, warm-starts from Round 1 weights, enforces gold held-out
# validation (VAL_ROWS_JSONL passed first so rollouts are never used as val) and retention anchors
# (RET_ROWS_JSONL, unless ALLOW_NO_RET=1), builds MXFP4 b20 cache with required --model-dir/--keys,
# uses --ema-warmup, and exports EMA + raw sushi-dsv41-loop-v2 bundles.
set -euo pipefail

export PYTHONPATH=/workspace/mlx-stq-trainer/src
TRAINER_BRANCH="${TRAINER_BRANCH:-r6-53m}"

PACK_DIR="${PACK_DIR:-/workspace/dsv41_mxfp4}"
DATA_DIR="${DATA_DIR:-/workspace/opdvr_data}"
B20_DIR="${B20_DIR:-/workspace/b20_opdvr_entries}"
VAL_ROWS_JSONL="${VAL_ROWS_JSONL:-}"
VAL_B20_DIR="${VAL_B20_DIR:-/workspace/b20_mxfp4_entries}"
VAL_ROWS="${VAL_ROWS:-16}"
ALLOW_ROLLOUT_VAL="${ALLOW_ROLLOUT_VAL:-0}"
RET_ROWS_JSONL="${RET_ROWS_JSONL:-}"
RET_B20_DIR="${RET_B20_DIR:-/workspace/b20_mxfp4_entries}"
RET_FRAC="${RET_FRAC:-0.20}"
ALLOW_NO_RET="${ALLOW_NO_RET:-0}"
INIT_CKPT="${INIT_CKPT:?INIT_CKPT must point to previous ckpt/step-XXXXXX or loop dir}"
INIT_USE_EMA="${INIT_USE_EMA:-0}"
OUT_DIR="${OUT_DIR:-/workspace/runs/r6_v2_coda2_opdvr_c1}"
STEPS="${STEPS:-85}"
ROWS_PER_STEP="${ROWS_PER_STEP:-6}"
PASS_TOKENS="${PASS_TOKENS:-8192}"
OPDVR_LAM="${OPDVR_LAM:-1.0}"
LAM_KL="${LAM_KL:-0.05}"
KL_TOPK="${KL_TOPK:-32}"
LR="${LR:-1.5e-4}"
LORA_LR="${LORA_LR:-2e-5}"
PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-36}"
FAST_SPEC_BATCH="${FAST_SPEC_BATCH:-0}"

if [ -z "${VAL_ROWS_JSONL}" ] && [ "${ALLOW_ROLLOUT_VAL}" != "1" ]; then
  echo "ERROR: VAL_ROWS_JSONL must point to a gold held-out validation JSONL (set ALLOW_ROLLOUT_VAL=1 to override)." >&2
  exit 1
fi
if [ -z "${RET_ROWS_JSONL}" ] && [ "${ALLOW_NO_RET}" != "1" ]; then
  echo "ERROR: RET_ROWS_JSONL must point to retention anchors JSONL (set ALLOW_NO_RET=1 to disable retention)." >&2
  exit 1
fi

# 0. Fresh-pod bootstrap (repos + venv + mlx[cuda12]) if not already present
mkdir -p /workspace
if [ ! -d /workspace/mlx-stq-trainer ]; then
  git clone --branch "${TRAINER_BRANCH}" --single-branch https://github.com/SpaceshipCreative/mlx-stq-trainer.git /workspace/mlx-stq-trainer
fi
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
{"job": "r6-v2-coda2-opdvr", "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "out_dir": "${OUT_DIR}", "steps": ${STEPS}}
EOF

# 1. Ensure CUDA 12.9 fp4/fp8 headers are synced into /usr/local/cuda/include for MLX NVRTC
if [ ! -f /usr/local/cuda/include/cuda_fp4.h ]; then
  CUDA_INC="$("${PY}" -c 'import nvidia.cuda_runtime as m, pathlib; print(pathlib.Path(m.__file__).parent / "include")')"
  cp -f "${CUDA_INC}"/cuda_fp8* "${CUDA_INC}"/cuda_fp4* "${CUDA_INC}"/cuda_bf16* "${CUDA_INC}"/cuda_fp16* /usr/local/cuda/include/ 2>/dev/null || true
fi

# 2. Download tokenizer + config + 21 consumer shards (L20..39) if not already present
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
print(f"[opdvr] consumer shards missing: {len(missing)}/{len(files)}", flush=True)
if missing:
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda fn: hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst)), missing))
PY

# 3. Decontaminate rows_opdvr.jsonl if receipt missing
ROWS_CLEAN="${DATA_DIR}/rows_opdvr.clean.jsonl"
if [ ! -f "${DATA_DIR}/rows_opdvr.clean.decontam.json" ]; then
  "${PY}" /workspace/mlx-stq-trainer/tools/loop_decontam.py \
    --tokenizer "${PACK_DIR}/tokenizer.json" \
    --rows "${DATA_DIR}/rows_opdvr.jsonl" \
    --lcb /workspace/problems_lcb60_plus.jsonl \
    --out-rows "${ROWS_CLEAN}"
fi

# 4. Build official KLD=0.000 MXFP4 boundary-20 entries for fresh rollouts (if not present)
if [ ! -d "${B20_DIR}" ] || [ -z "$(ls -A "${B20_DIR}" 2>/dev/null || true)" ]; then
  EXL3_QUERY_CHUNK=128 "${PY}" /workspace/mlx-stq-trainer/tools/produce_mxfp4_boundary20.py \
    --model-dir "${PACK_DIR}" \
    --rows-npz "${DATA_DIR}/rows_opdvr.npz" \
    --keys "${DATA_DIR}/keys.txt" \
    --out "${B20_DIR}" \
    --cleanup-prefix-shards
fi

# 5. Run fast T=2-only OPDVR training (precomputed Spark K=32 teacher OR MLX on-the-fly T=3 teacher)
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
if [ -n "${RET_ROWS_JSONL}" ]; then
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
for f in "${DATA_DIR}"/opdvr_shard_*.npz; do
  [ -f "$f" ] && NPZ_ARGS+=(--opdvr-npz "$f")
done

INIT_EXTRA=()
if [ "${INIT_USE_EMA}" = "1" ]; then
  INIT_EXTRA+=(--init-ema)
fi

SPEED_EXTRA=()
if [ "${FAST_SPEC_BATCH}" = "1" ]; then
  SPEED_EXTRA+=(--fast-spec-batch)
fi

"${PY}" /workspace/mlx-stq-trainer/tools/loop_sft_train.py \
  --pack "${PACK_DIR}" \
  --entries "${ENTRIES_ARG}" \
  "${ROWS_ARGS[@]}" \
  --out "${OUT_DIR}" \
  --init-from "${INIT_CKPT}" \
  "${INIT_EXTRA[@]}" \
  "${NPZ_ARGS[@]}" \
  "${SPEED_EXTRA[@]}" \
  --stage opdvr \
  --opdvr-lam "${OPDVR_LAM}" \
  --ret-frac "${RET_FRAC}" \
  --optimizer lora_muon \
  --steps "${STEPS}" \
  --rows-per-step "${ROWS_PER_STEP}" \
  --rows-per-pass "${ROWS_PER_STEP}" \
  --pass-tokens "${PASS_TOKENS}" \
  --max-train-passes 2 \
  --t2-prob 1.0 \
  --lam-kl "${LAM_KL}" \
  --kl-topk "${KL_TOPK}" \
  --lam-stop 0.10 \
  --stop-ce-mask-below 250 \
  --lam-rld 0.03 \
  --rld-floor 0.05 \
  --rld-ceiling 0.55 \
  --lam-router-div 0.01 \
  --ema-decay 0.985 \
  --ema-warmup \
  --lr "${LR}" \
  --gate-lr-mult 8.0 \
  --lora-lr "${LORA_LR}" \
  --lora-b-lr-mult 10.0 \
  --router-lr 5e-4 \
  --gate-clip 0.5 \
  --ckpt-every "${STEPS}" \
  --val-every "${STEPS}" \
  --val-rows "${VAL_ROWS}" \
  --independent-cursors \
  --no-power-check

# 6. Export EMA + raw bundles and validate
FINAL_CKPT="$(ls -1d "${OUT_DIR}"/ckpt/step-* | sort | tail -n 1)"
"${PY}" /workspace/mlx-stq-trainer/tools/loop_export_sushi.py "${FINAL_CKPT}" --out "${OUT_DIR}/export_sushi_v2_ema" --ema
"${PY}" /workspace/mlx-stq-trainer/tools/loop_export_sushi.py "${FINAL_CKPT}" --out "${OUT_DIR}/export_sushi_v2_raw"
if "${PY}" -c "import torch" 2>/dev/null; then
  PYTHONPATH=/workspace/dsv41-loop-r6 "${PY}" -m r6_loop.export_v2 --validate "${OUT_DIR}/export_sushi_v2_ema"
  PYTHONPATH=/workspace/dsv41-loop-r6 "${PY}" -m r6_loop.export_v2 --validate "${OUT_DIR}/export_sushi_v2_raw"
else
  echo "[stage2] skipping torch-based r6_loop.export_v2 --validate (torch not installed; loop_export_sushi.py already validated via X.check())"
fi
echo "=== STAGE 2 OPDVR COMPLETE: ${OUT_DIR} ==="
