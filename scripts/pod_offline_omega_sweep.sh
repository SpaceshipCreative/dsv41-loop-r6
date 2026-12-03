#!/usr/bin/env bash
# Offline LoopCD-Hidden (omega), depth (T=1..4), and EMA vs raw sweep via mlx-stq-trainer/tools/loop_eval.py
# Evaluates 64-128 stratified held-out items with paired bootstrap 95% CIs before pod teardown.
set -euo pipefail

export PYTHONPATH=/workspace/mlx-stq-trainer/src
PY=/workspace/.venv/bin/python

CKPT_DIR="${1:?Usage: pod_offline_omega_sweep.sh <ckpt/step-XXXXXX> [out_dir]}"
OUT_DIR="${2:-${CKPT_DIR}/omega_sweep}"
PACK_DIR="${PACK_DIR:-/workspace/dsv41_mxfp4}"
ENTRIES_DIR="${ENTRIES_DIR:-/workspace/b20_mxfp4_entries}"
ROWS_JSONL="${ROWS_JSONL:-/workspace/loopdata/rows.genuine.clean.jsonl}"
N_ITEMS="${N_ITEMS:-64}"
SWEEP_BOTH_EMA_RAW="${SWEEP_BOTH_EMA_RAW:-1}"
INCLUDE_T4="${INCLUDE_T4:-1}"

export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-35}"
export EXL3_QMM_TOKEN_CHUNK=2048
export EXL3_QUERY_CHUNK=128
export EXL3_TOKEN_CHUNK=4096
export EXL3_EXPERT_CHUNK=32
export EXL3_HEAD_CHUNK=256

mkdir -p "${OUT_DIR}"

# Build a stratified held-out items.jsonl (starts with canonical val sup[:16], then fills evenly across domains)
"${PY}" - << PY
import json
from collections import defaultdict
from pathlib import Path

rows_path = Path("${ROWS_JSONL}")
out_items = Path("${OUT_DIR}/items.jsonl")
out_meta = Path("${OUT_DIR}/items_meta.json")
n_target = int("${N_ITEMS}")
recs = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
sup = [r for r in recs if r.get("kind", "sup") == "sup"]

# Always start with the exact 16 held-out val rows (sup[:16]), then round-robin unseen rows across domains
picked = list(sup[:16])
seen_ids = {r.get("id") for r in picked}
by_src = defaultdict(list)
for r in sup[16:]:
    if r.get("id") not in seen_ids:
        by_src[str(r.get("source", "other"))].append(r)

src_order = sorted(by_src.keys())
idx_map = {s: 0 for s in src_order}
while len(picked) < n_target and src_order:
    progressed = False
    for s in src_order:
        if len(picked) >= n_target:
            break
        if idx_map[s] < len(by_src[s]):
            r = by_src[s][idx_map[s]]
            idx_map[s] += 1
            picked.append(r)
            seen_ids.add(r.get("id"))
            progressed = True
    if not progressed:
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
counts = defaultdict(int)
for m in meta.values():
    counts[m["source"]] += 1
print(f"[omega_sweep] built {len(items)} items: {dict(counts)}", flush=True)
PY

# Prepare EMA view if loop_ema exists
EMA_CKPT="${CKPT_DIR}"
HAS_EMA=0
if [ -d "${CKPT_DIR}/loop_ema" ]; then
  HAS_EMA=1
  EMA_CKPT="${OUT_DIR}/ckpt_ema_view"
  rm -rf "${EMA_CKPT}"
  mkdir -p "${EMA_CKPT}"
  ln -s "$(realpath "${CKPT_DIR}/loop_ema")" "${EMA_CKPT}/loop"
fi

ARM_ARGS=(
  --arm "base=base"
  --arm "T2_gates0=loop0:${EMA_CKPT}@2"
  --arm "T2_anc=loopanc:${EMA_CKPT}@2"
  --arm "T2_w0.00=loop:${EMA_CKPT}@2"
  --arm "T2_w0.15=loopcd:${EMA_CKPT}@2:0.15:prev"
  --arm "T2_w0.20=loopcd:${EMA_CKPT}@2:0.20:prev"
  --arm "T2_w0.25=loopcd:${EMA_CKPT}@2:0.25:prev"
  --arm "T2_w0.30=loopcd:${EMA_CKPT}@2:0.30:prev"
  --arm "T3_w0.00=loop:${EMA_CKPT}@3"
)

if [ "${INCLUDE_T4}" = "1" ]; then
  ARM_ARGS+=(--arm "T4_w0.00=loop:${EMA_CKPT}@4")
fi

if [ "${SWEEP_BOTH_EMA_RAW}" = "1" ] && [ "${HAS_EMA}" = "1" ]; then
  ARM_ARGS+=(
    --arm "raw_T2_anc=loopanc:${CKPT_DIR}@2"
    --arm "raw_T2_w0.00=loop:${CKPT_DIR}@2"
    --arm "raw_T3_w0.00=loop:${CKPT_DIR}@3"
  )
fi

"${PY}" /workspace/mlx-stq-trainer/tools/loop_eval.py \
  --pack "${PACK_DIR}" \
  --entries "${ENTRIES_DIR}" \
  --items "${OUT_DIR}/items.jsonl" \
  --out "${OUT_DIR}" \
  --batch 4 \
  --batch-tokens 6144 \
  "${ARM_ARGS[@]}" \
  --control "T2_gates0"

"${PY}" /workspace/dsv41-loop-r6/scripts/summarize_loop_eval.py \
  --eval-dir "${OUT_DIR}" \
  --meta-json "${OUT_DIR}/items_meta.json" \
  --out-json "${OUT_DIR}/omega_sweep_summary.json"
