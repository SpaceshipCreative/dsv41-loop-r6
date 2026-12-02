#!/usr/bin/env bash
# Stage-0 Multi-Domain Spark T=1 Mining + Gemini-4-Neon Judge Campaign (runs on Hermes VM).
#
# Safety:
#   - Targets live 4x DGX Spark endpoint (http://100.112.77.98:8888/v1) from Hermes VM.
#   - Concurrency strictly bounded (<= 20 sequences, well inside max-num-seqs=32 and 16 GiB KV).
#   - Fully resumable (--resume): writes incrementally per prompt + tracks .seen.txt.
#   - Auto-captures 4/4 easy passes as HaltProbe retention anchors (--save-retention-jsonl).

set -euo pipefail

CAMPAIGN_DIR="${CAMPAIGN_DIR:-$HOME/r6-campaign}"
POOLS_DIR="${POOLS_DIR:-$CAMPAIGN_DIR/data/pools}"
MINED_DIR="${MINED_DIR:-$CAMPAIGN_DIR/data/mined}"
LOG_DIR="${LOG_DIR:-$CAMPAIGN_DIR/logs}"
PYTHON="${PYTHON:-$CAMPAIGN_DIR/.venv/bin/python}"
MINER="${MINER:-$CAMPAIGN_DIR/dsv41-loop-r6/scripts/mine_spark_dataset.py}"
EXCLUDE_JSONL="${EXCLUDE_JSONL:-$CAMPAIGN_DIR/dsv41-loop-eval/dsv41-loop-friend-eval-kit/bench_data/problems_lcb60_plus.jsonl}"

SERVER="${SERVER:-https://openrouter.ai/api/v1}"
MODEL="${MODEL:-deepseek/deepseek-v4.1-flash-1017}"
JUDGE_PROVIDER="${JUDGE_PROVIDER:-openai}"
JUDGE_API_BASE="${JUDGE_API_BASE:-https://openrouter.ai/api/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-google/gemini-4-neon}"
JUDGE_EFFORT="${JUDGE_EFFORT:-low}"
WORKERS="${WORKERS:-16}"

export PATH="$CAMPAIGN_DIR/node_tools/node_modules/.bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export TS_TYPE_ROOTS="$CAMPAIGN_DIR/node_tools/node_modules/@types"

if [[ -f "$HOME/.hermes/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$HOME/.hermes/.env" 2>/dev/null || true
  set +a
fi

if [[ -z "${OPENAI_API_KEY:-}" && -n "${OPENROUTER_API_KEY:-}" ]]; then
  export OPENAI_API_KEY="${OPENROUTER_API_KEY}"
fi

API_KEY="${API_KEY:-${OPENAI_API_KEY:-EMPTY}}"

mkdir -p "${MINED_DIR}" "${LOG_DIR}"
RET_JSONL="${MINED_DIR}/retention_anchors.jsonl"

COMMON_ARGS=(
  --server "${SERVER}"
  --model "${MODEL}"
  --api-key "${API_KEY}"
  --exclude-jsonl "${EXCLUDE_JSONL}"
  --judge-provider "${JUDGE_PROVIDER}"
  --judge-api-base "${JUDGE_API_BASE}"
  --judge-model "${JUDGE_MODEL}"
  --judge-reasoning-effort "${JUDGE_EFFORT}"
  --no-lucky-pass-check
  --resume
  --log-every 10
)

run_domain() {
  local name="$1"
  shift
  echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting Stage-0 domain: ${name} (model=${MODEL}, judge=${JUDGE_MODEL}) ===" | tee -a "${LOG_DIR}/stage0_master.log"
  "${PYTHON}" "${MINER}" "${COMMON_ARGS[@]}" "$@" 2>&1 | tee -a "${LOG_DIR}/stage0_${name}.log"
}

# 1. Multi-language coding (28%: Python 60%, C++20 15%, TS 15%, Rust 5%, SQL 5%)
run_domain "coding" \
  --input-jsonl "${POOLS_DIR}/coding_all.jsonl" \
  --output-jsonl "${MINED_DIR}/coding.jsonl" \
  --save-retention-jsonl "${RET_JSONL}" \
  --mode coding --k 4 --min-pass 1 --max-pass 3 \
  --max-tokens 4096 --effort low --workers "${WORKERS}" \
  --hint-retry-zero-pass --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_CODING:-350}"

# 2. Math (18%: DAPO-Math-17k, OpenR1-Math-220k, Omni-MATH)
run_domain "math" \
  --input-jsonl "${POOLS_DIR}/math.jsonl" \
  --output-jsonl "${MINED_DIR}/math.jsonl" \
  --save-retention-jsonl "${RET_JSONL}" \
  --mode math --k 4 --min-pass 1 --max-pass 3 \
  --max-tokens 4096 --effort low --workers "${WORKERS}" \
  --hint-retry-zero-pass --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_MATH:-225}"

# 3. Graduate STEM / Law / Med / Logic (14%: SuperGPQA, MMLU-Pro, 3-perm shuffled MC)
run_domain "stem_mc" \
  --input-jsonl "${POOLS_DIR}/stem_mc.jsonl" \
  --output-jsonl "${MINED_DIR}/stem_mc.jsonl" \
  --save-retention-jsonl "${RET_JSONL}" \
  --mode mc_shuffled --mc-perms "${STEM_MC_PERMS:-3}" --k 4 --min-pass 1 --max-pass 3 \
  --max-tokens 3072 --effort low --workers 10 \
  --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_STEM:-175}"

# 4a. Hermes Agent Tool Replay (7%, judged by Gemini 4 Neon)
run_domain "hermes_tool" \
  --input-jsonl "${POOLS_DIR}/hermes_tool.jsonl" \
  --output-jsonl "${MINED_DIR}/hermes_tool.jsonl" \
  --mode hermes_tool_replay --k 4 \
  --max-tokens 3072 --effort low --workers "${WORKERS}" \
  --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_HERMES:-90}"

# 4b. Strict Constraints / IFEval-hard (4%)
run_domain "constraints" \
  --input-jsonl "${POOLS_DIR}/constraints.jsonl" \
  --output-jsonl "${MINED_DIR}/constraints.jsonl" \
  --save-retention-jsonl "${RET_JSONL}" \
  --mode constraints --k 4 --min-pass 1 --max-pass 3 \
  --max-tokens 3072 --effort low --workers "${WORKERS}" \
  --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_CONSTRAINTS:-50}"

# 5. Long-context (6k-24k tok) multi-hop synthesis (LongBench-v2)
run_domain "longctx_mc" \
  --input-jsonl "${POOLS_DIR}/longctx_mc.jsonl" \
  --output-jsonl "${MINED_DIR}/longctx_mc.jsonl" \
  --mode mc_shuffled --mc-perms 2 --k 4 --min-pass 1 --max-pass 3 \
  --max-tokens 2048 --effort low --workers 8 \
  --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_LONGCTX:-80}"

# 6. Gemini-4-Neon Rubric Open-Ended Reasoning & Code Audit (10%)
run_domain "nonverifiable" \
  --input-jsonl "${POOLS_DIR}/nonverifiable.jsonl" \
  --output-jsonl "${MINED_DIR}/nonverifiable.jsonl" \
  --mode non_verifiable --k 2 \
  --max-tokens 3072 --effort low --workers "${WORKERS}" \
  --synthetic-multihop-ratio 0.0 \
  --max-kept "${TARGET_NONVER:-125}"

# 7. Pure-CPU Synthetic Silent Multi-Hop Priming (12% of total)
"${PYTHON}" - <<PYEOF
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.expanduser("${CAMPAIGN_DIR}/dsv41-loop-r6/scripts"))
import mine_spark_dataset as M

n_synth = int(os.environ.get("TARGET_SYNTH", "200"))
rows = M.generate_synthetic_multihop_rows(n_synth, seed=42)
out = Path("${MINED_DIR}/synthetic_multihop.jsonl")
with out.open("w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"synthetic_multihop_written": len(rows), "path": str(out)}))
PYEOF

echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] Stage-0 Wave 1 COMPLETE ===" | tee -a "${LOG_DIR}/stage0_master.log"
wc -l "${MINED_DIR}"/*.jsonl | tee -a "${LOG_DIR}/stage0_master.log"
