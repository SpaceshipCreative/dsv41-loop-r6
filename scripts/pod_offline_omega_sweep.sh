#!/usr/bin/env bash
# Offline depth (T=1..3), EMA vs raw, and optional LoopCD-Hidden (omega) sweep via loop_eval.py.
# Strictly evaluates held-out rows (EVAL_ROWS_JSONL, or sup[:VAL_ROWS] only — never silently
# draws from the training pool sup[VAL_ROWS:]) and preserves loss_mask / segments (kind="nll_mask").
set -euo pipefail

export PYTHONPATH=/workspace/mlx-stq-trainer/src
PY=/workspace/.venv/bin/python

CKPT_DIR="${1:?Usage: pod_offline_omega_sweep.sh <ckpt/step-XXXXXX> [out_dir]}"
OUT_DIR="${2:-${CKPT_DIR}/omega_sweep}"
PACK_DIR="${PACK_DIR:-/workspace/dsv41_mxfp4}"
ENTRIES_DIR="${ENTRIES_DIR:-/workspace/b20_mxfp4_entries}"
EVAL_ROWS_JSONL="${EVAL_ROWS_JSONL:-}"
ROWS_JSONL="${ROWS_JSONL:-/workspace/loopdata/rows.genuine.clean.jsonl}"
VAL_ROWS="${VAL_ROWS:-16}"
N_ITEMS="${N_ITEMS:-64}"
ALLOW_TRAIN_POOL_SWEEP="${ALLOW_TRAIN_POOL_SWEEP:-0}"
SWEEP_BOTH_EMA_RAW="${SWEEP_BOTH_EMA_RAW:-1}"
INCLUDE_T4="${INCLUDE_T4:-0}"
INCLUDE_OMEGA="${INCLUDE_OMEGA:-0}"
TARGET_DEPTH="${TARGET_DEPTH:-2}"

export EXL3_QMM_PIN_LAYERS="${EXL3_QMM_PIN_LAYERS:-24-35}"
export EXL3_QMM_TOKEN_CHUNK="${EXL3_QMM_TOKEN_CHUNK:-2048}"
export EXL3_QMM_CONCAT_ROWS="${EXL3_QMM_CONCAT_ROWS:-0}"
export EXL3_QUERY_CHUNK="${EXL3_QUERY_CHUNK:-128}"
export EXL3_TOKEN_CHUNK="${EXL3_TOKEN_CHUNK:-4096}"
export EXL3_EXPERT_CHUNK="${EXL3_EXPERT_CHUNK:-32}"
export EXL3_HEAD_CHUNK="${EXL3_HEAD_CHUNK:-256}"
export EXL3_HEAD_ASYNC="${EXL3_HEAD_ASYNC:-0}"

mkdir -p "${OUT_DIR}"

# Build strictly held-out items.jsonl preserving loss_mask / segments (nll_mask)
"${PY}" - << PY
import json
from collections import defaultdict
from pathlib import Path

eval_rows_env = "${EVAL_ROWS_JSONL}".strip()
rows_path = Path(eval_rows_env) if eval_rows_env else Path("${ROWS_JSONL}")
out_items = Path("${OUT_DIR}/items.jsonl")
out_meta = Path("${OUT_DIR}/items_meta.json")
n_target = int("${N_ITEMS}")
val_rows = int("${VAL_ROWS}")
allow_train_pool = "${ALLOW_TRAIN_POOL_SWEEP}" == "1"

recs = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
# Exclude ret rows and redi_only (failed-trace penalty) rows from positive NLL evaluation
sup = [r for r in recs if r.get("kind", "sup") == "sup" and not bool(r.get("redi_only", False))]

if eval_rows_env:
    # Dedicated held-out evaluation file: all rows are excluded from training
    pool = sup
    if len(pool) <= n_target:
        picked = list(pool)
    else:
        by_src = defaultdict(list)
        for r in pool:
            by_src[str(r.get("source", "other"))].append(r)
        picked = []
        src_order = sorted(by_src.keys())
        idx_map = {s: 0 for s in src_order}
        while len(picked) < n_target and src_order:
            progressed = False
            for s in src_order:
                if len(picked) >= n_target:
                    break
                if idx_map[s] < len(by_src[s]):
                    picked.append(by_src[s][idx_map[s]])
                    idx_map[s] += 1
                    progressed = True
            if not progressed:
                break
elif allow_train_pool:
    # Explicit opt-in only: canonical val sup[:val_rows] + round-robin from sup[val_rows:]
    picked = list(sup[:val_rows])
    seen_ids = {r.get("id") for r in picked}
    by_src = defaultdict(list)
    for r in sup[val_rows:]:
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
else:
    # Strictly exclude training pool sup[val_rows:] when no separate EVAL_ROWS_JSONL is provided
    picked = list(sup[:val_rows])
    if n_target > val_rows:
        print(
            f"[omega_sweep] INFO: EVAL_ROWS_JSONL not set; restricting sweep strictly to held-out "
            f"sup[:{val_rows}] ({len(picked)} rows) to prevent training-pool contamination.",
            flush=True,
        )

items = []
meta = {}
for idx, r in enumerate(picked):
    iid = str(r.get("id") or f"item_{idx}")
    has_mask = r.get("loss_mask") is not None
    it = {
        "id": iid,
        "kind": "nll_mask" if has_mask else "nll",
        "task": str(r.get("source", "val")),
        "input_ids": r["input_ids"],
        "loss_start": int(r["loss_start"]),
    }
    if has_mask:
        it["loss_mask"] = r["loss_mask"]
        it["segments"] = r.get("segments") or [[0, len(r["input_ids"]), "content"]]
    items.append(it)
    n_tok = (
        int(sum(1 for x in r["loss_mask"][int(r["loss_start"]):] if x))
        if has_mask
        else len(r["input_ids"]) - int(r["loss_start"])
    )
    meta[iid] = {
        "source": r.get("source", "unknown"),
        "mode": r.get("mode", "unknown"),
        "has_mask": bool(has_mask),
        "think_tokens": int(r.get("think_tokens") or 0),
        "n_tokens": n_tok,
    }

out_items.write_text("\n".join(json.dumps(x) for x in items) + "\n")
out_meta.write_text(json.dumps(meta, indent=2) + "\n")
counts = defaultdict(int)
for m in meta.values():
    counts[m["source"]] += 1
print(f"[omega_sweep] built {len(items)} held-out items (masked={sum(m['has_mask'] for m in meta.values())}): {dict(counts)}", flush=True)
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
  --arm "T3_w0.00=loop:${EMA_CKPT}@3"
)

if [ "${INCLUDE_OMEGA}" = "1" ]; then
  ARM_ARGS+=(
    --arm "T2_w0.15=loopcd:${EMA_CKPT}@2:0.15:prev"
    --arm "T2_w0.20=loopcd:${EMA_CKPT}@2:0.20:prev"
    --arm "T2_w0.25=loopcd:${EMA_CKPT}@2:0.25:prev"
    --arm "T2_w0.30=loopcd:${EMA_CKPT}@2:0.30:prev"
  )
fi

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
  --target-depth "${TARGET_DEPTH}" \
  --out-json "${OUT_DIR}/omega_sweep_summary.json"
