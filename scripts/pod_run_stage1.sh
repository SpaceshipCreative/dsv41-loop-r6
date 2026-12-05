#!/usr/bin/env bash
# End-to-end RunPod Stage-1 R6-53M SFT script (runs ON the RunPod GPU pod).
#
# Expected inputs staged before running:
#   PREBUILT_ROWS_DIR                         (rows.jsonl, rows.npz, keys.txt, manifest.json from
#                                              scripts/score_opdvr_spark.py --stage sft: exact-token rows)
#   /workspace/held_out_eval.bench.jsonl      (held-out eval prompts in loop_decontam --bench-jsonl format)
#   /workspace/problems_lcb60_plus.jsonl      (LCBv6 decontamination exclusion list)
#   TRAINER_COMMIT                            (the mlx-stq-trainer commit to run; nothing is taken from a branch tip)
#   HF_TOKEN env var (or ~/.cache/huggingface/token)
# ALLOW_CONVERTER=1 runs the old text converter on /workspace/mined_stage0/*.jsonl instead of PREBUILT_ROWS_DIR.
# TIME_STEPS=3 runs three steps, prints the projected run time and stops before any checkpoint.

set -euo pipefail

PRESET="${PRESET:-53m}"
RUN_NAME="${RUN_NAME:-r6_v2_coda2_s1b}"
TRAINER_BRANCH="${TRAINER_BRANCH:-r6-53m}"
TRAINER_COMMIT="${TRAINER_COMMIT:?set TRAINER_COMMIT to the mlx-stq-trainer commit that carries the pre-spend fixes}"
PREBUILT_ROWS_DIR="${PREBUILT_ROWS_DIR:-}"
ALLOW_CONVERTER="${ALLOW_CONVERTER:-0}"
EVAL_BENCH_JSONL="${EVAL_BENCH_JSONL:-/workspace/held_out_eval.bench.jsonl}"
SEED="${SEED:-0}"
TARGETS="${TARGETS:-wq_a,wkv,wq_b,wo_b,w2}"
STEPS="${STEPS:-150}"
TIME_STEPS="${TIME_STEPS:-0}"
CKPT_EVERY="${CKPT_EVERY:-50}"
# One validation is five forward runs per held-out row (T=1, 2, 3 and two T=2 ablations), so by default it runs at
# step 0 and at the end only; VAL_EVERY=50 restores Round 1's cadence. VAL_ROWS must be the same in the Stage 3 and
# sweep scripts: it decides which prompts are held out.
VAL_EVERY="${VAL_EVERY:-50}"
VAL_ROWS="${VAL_ROWS:-32}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
ROWS_PER_STEP="${ROWS_PER_STEP:-4}"
PASS_TOKENS="${PASS_TOKENS:-8192}"
PHASE_A_STEPS="${PHASE_A_STEPS:-30}"
PHASE_A_GATE_LR_MULT="${PHASE_A_GATE_LR_MULT:-60.0}"
FREEZE_CODA_LAYERS="${FREEZE_CODA_LAYERS:-38,39}"
GATE_LR_MULT="${GATE_LR_MULT:-40.0}"
ENTRY_AUX_LR_MULT="${ENTRY_AUX_LR_MULT:-3.0}"
ENTRY_GS_BIAS="${ENTRY_GS_BIAS:--2.0}"
# The spec stays three-pass so the bundle keeps the shape Round 1's had (known to export, validate and serve);
# the curriculum trains depth 2 only.
MAX_TRAIN_PASSES="${MAX_TRAIN_PASSES:-3}"
DEPTH_CURRICULUM="${DEPTH_CURRICULUM:-0:2=1.0}"
DEEP_SUP_WEIGHTS="${DEEP_SUP_WEIGHTS:-}"
DIFF_CE_GAMMA="${DIFF_CE_GAMMA:-0}"
KL_WINDOW="${KL_WINDOW:-256}"
KL_STRIDE="${KL_STRIDE:-64}"
STOP_CE_MASK_BELOW="${STOP_CE_MASK_BELOW:-250}"
GUARD_EOS="${GUARD_EOS:-1}"
ANCHOR_DROPOUT="${ANCHOR_DROPOUT:-0.25}"
USE_FAMO="${USE_FAMO:-0}"
WARMUP_FRAC="${WARMUP_FRAC:-0.05}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
EMA_WARMUP="${EMA_WARMUP:-1}"
HF_REPO="${HF_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"

if [[ -z "${PREBUILT_ROWS_DIR}" && "${ALLOW_CONVERTER}" != "1" ]]; then
  echo "ERROR: set PREBUILT_ROWS_DIR to the output of 'score_opdvr_spark.py --stage sft' (ALLOW_CONVERTER=1 runs the old text converter)." >&2
  exit 1
fi
if [[ "${PREBUILT_ROWS_DIR%/}" == "/workspace/loopdata" ]]; then
  echo "ERROR: stage the prebuilt rows anywhere but /workspace/loopdata (step 5 rebuilds that directory)." >&2
  exit 1
fi
if [[ ! -s "${EVAL_BENCH_JSONL}" ]]; then
  echo "ERROR: EVAL_BENCH_JSONL not found or empty: ${EVAL_BENCH_JSONL}" >&2
  exit 1
fi

# 1. Write /workspace/JOB.json immediately (watchdog safety)
cat > /workspace/JOB.json <<EOF
{
  "job": "${RUN_NAME}",
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "preset": "${PRESET}",
  "steps": ${STEPS}
}
EOF

# 2. Inspect hardware & container cgroup RAM (never trust free -g)
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
CGROUP_MEM="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo unknown)"
echo "=== RunPod Hardware: ${GPU_NAME} (${VRAM_MB} MiB VRAM), cgroup memory.max=${CGROUP_MEM} ==="
df -h /workspace

if (( VRAM_MB >= 220000 )); then
  export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-all}"
  export EXL3_KEEP_ATTN_SIDE="${EXL3_KEEP_ATTN_SIDE:-1}"
elif (( VRAM_MB >= 175000 )); then
  export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-all}"
  export EXL3_KEEP_ATTN_SIDE="${EXL3_KEEP_ATTN_SIDE:-0}"
elif (( VRAM_MB >= 135000 )); then
  export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-35}"
  export EXL3_KEEP_ATTN_SIDE="${EXL3_KEEP_ATTN_SIDE:-0}"
else
  export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-28}"
  export EXL3_KEEP_ATTN_SIDE="${EXL3_KEEP_ATTN_SIDE:-0}"
fi

export EXL3_QUERY_CHUNK="${EXL3_QUERY_CHUNK:-128}"
export EXL3_TOKEN_CHUNK="${EXL3_TOKEN_CHUNK:-4096}"
export EXL3_EXPERT_CHUNK="${EXL3_EXPERT_CHUNK:-32}"
export EXL3_HEAD_CHUNK="${EXL3_HEAD_CHUNK:-256}"
export EXL3_QMM_TOKEN_CHUNK="${EXL3_QMM_TOKEN_CHUNK:-2048}"
export EXL3_QMM_CONCAT_ROWS="${EXL3_QMM_CONCAT_ROWS:-0}"
echo "=== CUDA Config: PIN=${EXL3_QMM_PIN_LAYERS} KEEP_ATTN_SIDE=${EXL3_KEEP_ATTN_SIDE} QC=${EXL3_QUERY_CHUNK} TC=${EXL3_TOKEN_CHUNK} HC=${EXL3_HEAD_CHUNK} ==="

# 3. Setup Python environment + repos
cd /workspace
if [[ ! -d /workspace/mlx-stq-trainer ]]; then
  git clone --branch "${TRAINER_BRANCH}" --single-branch https://github.com/SpaceshipCreative/mlx-stq-trainer.git /workspace/mlx-stq-trainer
else
  git -C /workspace/mlx-stq-trainer fetch origin "${TRAINER_BRANCH}"
fi
git -C /workspace/mlx-stq-trainer checkout --detach "${TRAINER_COMMIT}"
if [[ ! -d /workspace/dsv41-loop-r6 ]]; then
  git clone --branch main --single-branch https://github.com/SpaceshipCreative/dsv41-loop-r6.git /workspace/dsv41-loop-r6
else
  git -C /workspace/dsv41-loop-r6 pull --ff-only origin main
fi
TRAINER_SHA="$(git -C /workspace/mlx-stq-trainer rev-parse HEAD)"
R6_SHA="$(git -C /workspace/dsv41-loop-r6 rev-parse HEAD)"
mkdir -p /workspace/runs
cat > "/workspace/runs/${RUN_NAME}.provenance.json" <<EOF
{"run": "${RUN_NAME}", "trainer_branch": "${TRAINER_BRANCH}", "trainer_commit": "${TRAINER_SHA}", "dsv41_loop_r6_commit": "${R6_SHA}", "seed": ${SEED}, "prebuilt_rows_dir": "${PREBUILT_ROWS_DIR}"}
EOF
echo "=== ${RUN_NAME}: trainer ${TRAINER_BRANCH}@${TRAINER_SHA}, dsv41-loop-r6@${R6_SHA}, seed ${SEED} ==="

if [[ ! -x /workspace/.venv/bin/python ]]; then
  python3 -m venv /workspace/.venv
fi
PY="/workspace/.venv/bin/python"
"${PY}" -m pip install --upgrade pip -q
"${PY}" -m pip install -q "mlx[cuda12]" "nvidia-cuda-runtime-cu12>=12.9,<13" huggingface_hub hf_transfer tokenizers safetensors numpy pyarrow
INC_DIR="/workspace/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/include"
if [[ -d "${INC_DIR}" && -d /usr/local/cuda/include ]]; then
  cp -f "${INC_DIR}"/cuda_fp8* "${INC_DIR}"/cuda_fp4* "${INC_DIR}"/cuda_bf16* "${INC_DIR}"/cuda_fp16* /usr/local/cuda/include/ 2>/dev/null || true
fi
export HF_HUB_ENABLE_HF_TRANSFER=1

# 4. Download tokenizer + config for row building
mkdir -p /workspace/dsv41_mxfp4
"${PY}" - <<PYEOF
from huggingface_hub import hf_hub_download
for fn in ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"]:
    try:
        hf_hub_download(repo_id="${HF_REPO}", filename=fn, local_dir="/workspace/dsv41_mxfp4")
    except Exception as e:
        print("skip optional:", fn, e)
PYEOF

# 5. Stage the exact-token rows (or convert Stage-0 mined JSONLs) + decontamination receipt (idempotent)
# Rows staged by an earlier launch are reused only if they are these rows (manifest.json carries rows_sha256);
# anything else in /workspace/loopdata, such as Round 1's rows, is rebuilt.
if [[ -z "${PREBUILT_ROWS_DIR}" || ! -f /workspace/loopdata/rows.clean.decontam.json ]] \
  || ! cmp -s "${PREBUILT_ROWS_DIR}/manifest.json" /workspace/loopdata/manifest.json; then
  rm -rf /workspace/loopdata
  if [[ -n "${PREBUILT_ROWS_DIR}" ]]; then
  mkdir -p /workspace/loopdata
  cp "${PREBUILT_ROWS_DIR}"/rows.jsonl "${PREBUILT_ROWS_DIR}"/rows.npz "${PREBUILT_ROWS_DIR}"/keys.txt "${PREBUILT_ROWS_DIR}"/manifest.json /workspace/loopdata/
  else
  MINED_ARGS=()
  for f in /workspace/mined_stage0/*.jsonl; do
    base="$(basename "$f")"
    if [[ "$base" == "retention_anchors.jsonl" ]]; then
      continue
    fi
    if [[ -s "$f" ]]; then
      MINED_ARGS+=(--mined "$f")
    fi
  done
  RET_ARGS=()
  if [[ -s /workspace/mined_stage0/retention_anchors.jsonl ]]; then
    RET_ARGS+=(--ret /workspace/mined_stage0/retention_anchors.jsonl)
  fi

  "${PY}" /workspace/mlx-stq-trainer/tools/convert_mined_to_loop_rows.py \
    --tokenizer /workspace/dsv41_mxfp4/tokenizer.json \
    "${MINED_ARGS[@]}" \
    "${RET_ARGS[@]}" \
    --out /workspace/loopdata \
    --max-tokens "${MAX_TOKENS}" \
    --redi-ratio 0.25 \
    --seed 42
  fi

  "${PY}" /workspace/mlx-stq-trainer/tools/loop_decontam.py \
    --tokenizer /workspace/dsv41_mxfp4/tokenizer.json \
    --rows /workspace/loopdata/rows.jsonl \
    --keys /workspace/loopdata/keys.txt \
    --lcb /workspace/problems_lcb60_plus.jsonl \
    --bench-jsonl "${EVAL_BENCH_JSONL}" \
    --out-rows /workspace/loopdata/rows.clean.jsonl \
    --out-keys /workspace/loopdata/keys.clean.txt
else
  echo "=== Reusing existing verified /workspace/loopdata/rows.clean.jsonl ==="
fi

# 6. Produce official MXFP4 boundary-20 entries (layers 0..19, KLD=0.000, deleting L0..19 shards as we go!)
"${PY}" /workspace/mlx-stq-trainer/tools/produce_mxfp4_boundary20.py \
  --model-dir /workspace/dsv41_mxfp4 \
  --hf-repo "${HF_REPO}" \
  --rows-npz /workspace/loopdata/rows.npz \
  --keys /workspace/loopdata/keys.clean.txt \
  --out /workspace/b20_mxfp4_entries \
  --run-id "r6-${PRESET}-b20" \
  --group-tokens 16384 \
  --cleanup-prefix-shards

# 7. Download the 21 consumer shards (layers 20..39 + head/norm, 139 GiB, ~2 min)
"${PY}" - <<PYEOF
import concurrent.futures, time
from huggingface_hub import hf_hub_download
t0 = time.perf_counter()
files = [f"model-{i:05d}-of-00048.safetensors" for i in range(23, 44)]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(lambda fn: hf_hub_download(repo_id="${HF_REPO}", filename=fn, local_dir="/workspace/dsv41_mxfp4"), files))
print(f"[hf-dl] 21 consumer shards ready in {time.perf_counter() - t0:.1f}s", flush=True)
PYEOF

# 8. Launch Stage 1 R6-53M SFT (LoRA-Muon + FAMO + GoRA + RLD + HaltProbe + EMA)
OUT_DIR="/workspace/runs/${RUN_NAME}"
mkdir -p /workspace/runs
RESUME_ARGS=()
if [[ -d "${OUT_DIR}/ckpt" ]]; then
  LAST_CKPT="$(ls -1d "${OUT_DIR}"/ckpt/step-* 2>/dev/null | sort | tail -n1 || true)"
  if [[ -n "${LAST_CKPT}" ]]; then
    RESUME_ARGS=(--resume "${LAST_CKPT}")
  else
    rm -rf "${OUT_DIR}"
  fi
else
  rm -rf "${OUT_DIR}"
fi
EMA_WARMUP_ARGS=()
if [[ "${EMA_WARMUP}" = "1" ]]; then
  EMA_WARMUP_ARGS=(--ema-warmup)
fi
FAMO_ARGS=()
if [[ "${USE_FAMO}" = "1" ]]; then
  FAMO_ARGS=(--famo)
fi
GUARD_EOS_ARGS=()
if [[ "${GUARD_EOS}" = "1" ]]; then
  GUARD_EOS_ARGS=(--guard-eos)
fi
TIME_ARGS=()
if [[ "${TIME_STEPS}" != "0" ]]; then
  TIME_ARGS=(--time-steps "${TIME_STEPS}")
fi
PYTHONPATH=/workspace/mlx-stq-trainer/src "${PY}" /workspace/mlx-stq-trainer/tools/loop_sft_train.py \
  --pack /workspace/dsv41_mxfp4 \
  --entries /workspace/b20_mxfp4_entries \
  --rows /workspace/loopdata/rows.clean.jsonl \
  --out "${OUT_DIR}" \
  "${RESUME_ARGS[@]}" \
  --preset "${PRESET}" \
  --targets "${TARGETS}" \
  --seed "${SEED}" \
  --stage sft \
  --optimizer lora_muon \
  "${FAMO_ARGS[@]}" \
  --gora-probe-steps 4 \
  --steps "${STEPS}" \
  --rows-per-step "${ROWS_PER_STEP}" \
  --rows-per-pass "${ROWS_PER_STEP}" \
  --pass-tokens "${PASS_TOKENS}" \
  --max-train-passes "${MAX_TRAIN_PASSES}" \
  --depth-curriculum "${DEPTH_CURRICULUM}" \
  --phase-a-steps "${PHASE_A_STEPS}" \
  --phase-a-gate-lr-mult "${PHASE_A_GATE_LR_MULT}" \
  --entry-gs-bias "${ENTRY_GS_BIAS}" \
  --entry-aux-lr-mult "${ENTRY_AUX_LR_MULT}" \
  --anchor-dropout "${ANCHOR_DROPOUT}" \
  --freeze-coda-layers "${FREEZE_CODA_LAYERS}" \
  --deep-sup-weights "${DEEP_SUP_WEIGHTS}" \
  --diff-ce-gamma "${DIFF_CE_GAMMA}" \
  --lam-redi 0.15 \
  --lam-rld 0.05 --rld-floor 0.05 --rld-ceiling 0.55 \
  --lam-kl 0.15 --sel-kl-high-ent-mult 0.1 --kl-window "${KL_WINDOW}" --kl-stride "${KL_STRIDE}" \
  --lam-stop 0.10 --stop-ce-mask-below "${STOP_CE_MASK_BELOW}" "${GUARD_EOS_ARGS[@]}" \
  --lam-router-div 0.02 \
  --lam-halt 0.05 \
  --s0-jitter-prob 0.25 --s0-jitter-std 0.015 \
  --ema-decay 0.985 \
  "${EMA_WARMUP_ARGS[@]}" \
  --lr 3e-4 --gate-lr-mult "${GATE_LR_MULT}" --lora-lr 3e-5 --lora-b-lr-mult 10.0 --router-lr 1e-3 --gate-clip 0.5 \
  --warmup-frac "${WARMUP_FRAC}" --min-lr-ratio "${MIN_LR_RATIO}" \
  --ckpt-every "${CKPT_EVERY}" \
  --val-every "${VAL_EVERY}" \
  --val-rows "${VAL_ROWS}" \
  --independent-cursors \
  --no-power-check \
  "${TIME_ARGS[@]}" \
  2>&1 | tee -a "/workspace/runs/${RUN_NAME}_stdout.log"

if [[ "${TIME_STEPS}" != "0" ]]; then
  cat "${OUT_DIR}/timing.json"
  echo "=== TIMING ONLY (TIME_STEPS=${TIME_STEPS}): nothing was trained to keep; re-run without TIME_STEPS ==="
  exit 0
fi

# Keep what the run trained on next to its checkpoints, so one backup of OUT_DIR carries all of it.
mkdir -p "${OUT_DIR}/data"
cp /workspace/loopdata/manifest.json /workspace/loopdata/rows.clean.jsonl \
  /workspace/loopdata/rows.clean.decontam.json "${OUT_DIR}/data/"
cp "/workspace/runs/${RUN_NAME}.provenance.json" "${OUT_DIR}/"

# 9. Export sushi-dsv41-loop-v2 bundles (EMA + raw) & validate
FINAL_CKPT="$(ls -1d "${OUT_DIR}"/ckpt/step-* | sort | tail -n1)"
EXPORT_EMA="${OUT_DIR}/export_sushi_v2_ema"
EXPORT_RAW="${OUT_DIR}/export_sushi_v2_raw"
PYTHONPATH=/workspace/mlx-stq-trainer/src "${PY}" /workspace/mlx-stq-trainer/tools/loop_export_sushi.py \
  "${FINAL_CKPT}" \
  --out "${EXPORT_EMA}" \
  --ema
PYTHONPATH=/workspace/mlx-stq-trainer/src "${PY}" /workspace/mlx-stq-trainer/tools/loop_export_sushi.py \
  "${FINAL_CKPT}" \
  --out "${EXPORT_RAW}"

if "${PY}" -c "import torch" 2>/dev/null; then
  PYTHONPATH=/workspace/dsv41-loop-r6 "${PY}" -m r6_loop.export_v2 --validate "${EXPORT_EMA}"
  PYTHONPATH=/workspace/dsv41-loop-r6 "${PY}" -m r6_loop.export_v2 --validate "${EXPORT_RAW}"
else
  echo "[stage1] skipping torch-based r6_loop.export_v2 --validate (torch not installed; loop_export_sushi.py already validated via X.check())"
fi
echo "=== STAGE 1 COMPLETE (${RUN_NAME}): ${EXPORT_EMA} & ${EXPORT_RAW} ==="
