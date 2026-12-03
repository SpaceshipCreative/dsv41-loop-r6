#!/usr/bin/env bash
# Fast offline LoopCD-Hidden (omega) & depth sweep via mlx-stq-trainer/tools/loop_eval.py
# Run on a warm H200 right after a stage's final checkpoint (~5-6 min, ~$0.35) before pod teardown.
set -euo pipefail

export PYTHONPATH=/workspace/mlx-stq-trainer/src
PY=/workspace/.venv/bin/python

CKPT_DIR="${1:?Usage: pod_offline_omega_sweep.sh <ckpt/step-XXXXXX> [out_dir]}"
OUT_DIR="${2:-${CKPT_DIR}/omega_sweep}"
PACK_DIR="${PACK_DIR:-/workspace/dsv41_mxfp4}"
ENTRIES_DIR="${ENTRIES_DIR:-/workspace/b20_mxfp4_entries}"
ROWS_JSONL="${ROWS_JSONL:-/workspace/loopdata/rows.genuine.clean.jsonl}"
N_ITEMS="${N_ITEMS:-32}"
USE_EMA="${USE_EMA:-1}"

export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-35}"
export EXL3_QMM_TOKEN_CHUNK=2048
export EXL3_QUERY_CHUNK=128
export EXL3_TOKEN_CHUNK=4096
export EXL3_EXPERT_CHUNK=32
export EXL3_HEAD_CHUNK=256

mkdir -p "${OUT_DIR}"

# Build a stratified held-out items.jsonl (first N_ITEMS supervised rows + Hermes tool rows)
"${PY}" - << PY
import json
from pathlib import Path

rows_path = Path("${ROWS_JSONL}")
out_items = Path("${OUT_DIR}/items.jsonl")
out_meta = Path("${OUT_DIR}/items_meta.json")
recs = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
sup = [r for r in recs if r.get("kind", "sup") == "sup"]

# Held-out val rows come from the front of sup[:16]; add up to N_ITEMS stratified across domains
picked = list(sup[:16])
seen_ids = {r.get("id") for r in picked}
for want_src in ("hermes_tool", "coding", "math", "mc_shuffled", "constraints", "non_verifiable"):
    for r in sup[16:]:
        if len(picked) >= int("${N_ITEMS}"):
            break
        if r.get("source") == want_src and r.get("id") not in seen_ids:
            picked.append(r)
            seen_ids.add(r.get("id"))
            if sum(1 for x in picked if x.get("source") == want_src) >= 6:
                break

items = []
meta = {}
for idx, r in enumerate(picked):
    iid = str(r.get("id") or f"item_{idx}")
    has_mask = r.get("loss_mask") is not None
    it = {
        "id": iid,
        "task": "nll_mask" if has_mask else "nll",
        "input_ids": r["input_ids"],
        "loss_start": int(r["loss_start"]),
    }
    if has_mask:
        it["loss_mask"] = r["loss_mask"]
    items.append(it)
    meta[iid] = {
        "source": r.get("source", "unknown"),
        "mode": r.get("mode", "unknown"),
        "think_tokens": int(r.get("think_tokens") or 0),
        "n_tokens": len(r["input_ids"]) - int(r["loss_start"]),
    }

out_items.write_text("\n".join(json.dumps(x) for x in items) + "\n")
out_meta.write_text(json.dumps(meta, indent=2) + "\n")
print(f"[omega_sweep] built {len(items)} items in {out_items}", flush=True)
PY

# Point loop_eval.py at loop_ema when USE_EMA=1 and loop_ema exists
EVAL_CKPT="${CKPT_DIR}"
if [ "${USE_EMA}" = "1" ] && [ -d "${CKPT_DIR}/loop_ema" ]; then
  EVAL_CKPT="${OUT_DIR}/ckpt_ema_view"
  rm -rf "${EVAL_CKPT}"
  mkdir -p "${EVAL_CKPT}"
  ln -s "$(realpath "${CKPT_DIR}/loop_ema")" "${EVAL_CKPT}/loop"
fi

"${PY}" /workspace/mlx-stq-trainer/tools/loop_eval.py \
  --pack "${PACK_DIR}" \
  --entries "${ENTRIES_DIR}" \
  --items "${OUT_DIR}/items.jsonl" \
  --out "${OUT_DIR}" \
  --batch 4 \
  --batch-tokens 6144 \
  --arm "base=base" \
  --arm "T2_gates0=loop0:${EVAL_CKPT}@2" \
  --arm "T2_anc=loopanc:${EVAL_CKPT}@2" \
  --arm "T2_w0.00=loop:${EVAL_CKPT}@2" \
  --arm "T2_w0.15=loopcd:${EVAL_CKPT}@2:0.15:prev" \
  --arm "T2_w0.20=loopcd:${EVAL_CKPT}@2:0.20:prev" \
  --arm "T2_w0.25=loopcd:${EVAL_CKPT}@2:0.25:prev" \
  --arm "T2_w0.30=loopcd:${EVAL_CKPT}@2:0.30:prev" \
  --arm "T3_w0.00=loop:${EVAL_CKPT}@3" \
  --control "T2_gates0"

"${PY}" /workspace/dsv41-loop-r6/scripts/summarize_loop_eval.py \
  --eval-dir "${OUT_DIR}" \
  --meta-json "${OUT_DIR}/items_meta.json" \
  --out-json "${OUT_DIR}/omega_sweep_summary.json"
