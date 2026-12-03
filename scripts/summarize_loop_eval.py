#!/usr/bin/env python3
"""Summarize loop_eval.py outputs by segment (long-CoT, direct/short, Hermes toolcall) and recommend optimal omega."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _load_arm_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_eval_dir(eval_dir: Path, meta_json: Path | None = None) -> dict[str, Any]:
    summary_path = eval_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing {summary_path}")
    summ = json.loads(summary_path.read_text(encoding="utf-8"))
    meta: dict[str, dict[str, Any]] = {}
    if meta_json and meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))

    arm_names = list(summ.get("arms", {}).keys())
    per_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for name in arm_names:
        arm_file = eval_dir / f"{name}.jsonl"
        if arm_file.is_file():
            per_arm[name] = {str(r["id"]): r for r in _load_arm_rows(arm_file)}

    def _segment_means(rows_by_id: dict[str, dict[str, Any]]) -> dict[str, float | None]:
        buckets: dict[str, list[float]] = {
            "all_row_nll": [],
            "long_cot_250": [],
            "direct_short": [],
            "hermes_tool": [],
            "coding": [],
            "math": [],
        }
        tok_num = 0.0
        tok_den = 0.0
        for iid, rec in rows_by_id.items():
            nll = rec.get("nll")
            if nll is None:
                continue
            val = float(nll)
            buckets["all_row_nll"].append(val)
            m = meta.get(iid, {})
            ntok = int(rec.get("n") or m.get("n_tokens") or 1)
            tok_num += val * ntok
            tok_den += ntok
            src = str(m.get("source", ""))
            think_tok = int(m.get("think_tokens") or 0)
            if think_tok >= 250:
                buckets["long_cot_250"].append(val)
            else:
                buckets["direct_short"].append(val)
            if "hermes" in src:
                buckets["hermes_tool"].append(val)
            elif "coding" in src:
                buckets["coding"].append(val)
            elif "math" in src:
                buckets["math"].append(val)
        out: dict[str, float | None] = {
            k: (round(float(np.mean(v)), 5) if v else None) for k, v in buckets.items()
        }
        out["all_tok_nll"] = round(tok_num / tok_den, 5) if tok_den > 0 else None
        return out

    table = {name: _segment_means(per_arm[name]) for name in arm_names if name in per_arm}

    # Select best T=2 omega arm by aggregate row NLL (tie-breaking on token NLL)
    t2_candidates = [
        (name, table[name]["all_row_nll"], table[name]["all_tok_nll"])
        for name in arm_names
        if name.startswith("T2_w") and name in table and table[name]["all_row_nll"] is not None
    ]
    best_t2_arm = None
    best_omega = 0.0
    if t2_candidates:
        t2_candidates.sort(key=lambda x: (x[1], x[2] if x[2] is not None else 999.0))
        best_t2_arm = t2_candidates[0][0]
        try:
            best_omega = float(best_t2_arm.split("T2_w", 1)[1])
        except ValueError:
            best_omega = 0.0

    # Calibrate T=3 vs T=2 win rates across long_cot_250 vs direct_short for HaltProbe
    t3_vs_t2: dict[str, Any] = {}
    if "T2_w0.00" in per_arm and "T3_w0.00" in per_arm:
        for seg_name, pred in (
            ("long_cot_250", lambda m: int(m.get("think_tokens") or 0) >= 250),
            ("direct_short", lambda m: int(m.get("think_tokens") or 0) < 250),
        ):
            wins, total, deltas = 0, 0, []
            for iid, r2 in per_arm["T2_w0.00"].items():
                r3 = per_arm["T3_w0.00"].get(iid)
                if r3 is None or r2.get("nll") is None or r3.get("nll") is None:
                    continue
                if not pred(meta.get(iid, {})):
                    continue
                d = float(r2["nll"]) - float(r3["nll"])
                deltas.append(d)
                total += 1
                if d > 0:
                    wins += 1
            t3_vs_t2[seg_name] = {
                "t3_wins": wins,
                "total": total,
                "mean_gain": round(float(np.mean(deltas)), 5) if deltas else None,
            }

    g0_nll = table.get("T2_gates0", {}).get("all_row_nll")
    anc_nll = table.get("T2_anc", {}).get("all_row_nll")
    t2_nll = table.get("T2_w0.00", {}).get("all_row_nll")
    best_nll = table.get(best_t2_arm or "", {}).get("all_row_nll")

    return {
        "best_t2_arm": best_t2_arm,
        "recommended_omega": best_omega,
        "loop_gain_t2_w0": round(g0_nll - t2_nll, 5) if (g0_nll is not None and t2_nll is not None) else None,
        "loop_gain_best_t2": round(g0_nll - best_nll, 5) if (g0_nll is not None and best_nll is not None) else None,
        "state_gain_t2_w0": round(anc_nll - t2_nll, 5) if (anc_nll is not None and t2_nll is not None) else None,
        "t3_vs_t2_by_segment": t3_vs_t2,
        "arms": table,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Segmented summary of loop_eval.py results.")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    result = summarize_eval_dir(args.eval_dir, args.meta_json)
    text = json.dumps(result, indent=2) + "\n"
    if args.out_json:
        args.out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
