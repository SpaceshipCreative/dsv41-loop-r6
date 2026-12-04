#!/usr/bin/env python3
"""Summarize loop_eval.py outputs by segment with paired bootstrap 95% CIs, EMA vs raw check, and omega recommendation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _load_arm_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_bootstrap_ci(
    deltas: Sequence[float], *, n_boot: int = 10000, seed: int = 42, alpha: float = 0.05
) -> dict[str, float | int | None]:
    """Paired bootstrap mean and (1-alpha) confidence interval on per-row deltas (positive = improvement)."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None, "p_pos": None, "win_frac": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "n": int(n),
        "mean": round(float(np.mean(arr)), 5),
        "ci_lo": round(lo, 5),
        "ci_hi": round(hi, 5),
        "p_pos": round(float(np.mean(means > 0.0)), 4),
        "win_frac": round(float(np.mean(arr > 0.0)), 4),
    }


def _paired_deltas(
    arm_a: dict[str, dict[str, Any]] | None,
    arm_b: dict[str, dict[str, Any]] | None,
) -> list[tuple[str, float]]:
    """Return [(id, nll_a - nll_b)] for shared rows (positive means arm_b has lower NLL than arm_a)."""
    if not arm_a or not arm_b:
        return []
    out: list[tuple[str, float]] = []
    for iid, ra in arm_a.items():
        rb = arm_b.get(iid)
        if rb is None or ra.get("nll") is None or rb.get("nll") is None:
            continue
        out.append((iid, float(ra["nll"]) - float(rb["nll"])))
    return out


def summarize_eval_dir(
    eval_dir: Path, meta_json: Path | None = None, *, target_depth: int = 2
) -> dict[str, Any]:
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
        if not arm_file.is_file():
            arm_file = eval_dir / f"results-{name}.jsonl"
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
            "mc_shuffled": [],
            "constraints": [],
            "non_verifiable": [],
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
            for dom_key in ("hermes_tool", "coding", "math", "mc_shuffled", "constraints", "non_verifiable"):
                if dom_key.split("_")[0] in src:
                    buckets[dom_key].append(val)
                    break
        out: dict[str, float | None] = {
            k: (round(float(np.mean(v)), 5) if v else None) for k, v in buckets.items()
        }
        out["all_tok_nll"] = round(tok_num / tok_den, 5) if tok_den > 0 else None
        out["n_rows"] = len(buckets["all_row_nll"])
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

    # Paired bootstrap 95% CIs on key contrasts
    paired_cis: dict[str, Any] = {}
    for label, a_name, b_name in (
        ("loop_gain_t2_w0", "T2_gates0", "T2_w0.00"),
        ("state_gain_t2_w0", "T2_anc", "T2_w0.00"),
        ("t3_over_t2", "T2_w0.00", "T3_w0.00"),
        ("t4_over_t3", "T3_w0.00", "T4_w0.00"),
        ("best_omega_over_t2_w0", "T2_w0.00", best_t2_arm or ""),
        ("raw_over_ema_t2", "T2_w0.00", "raw_T2_w0.00"),
        ("raw_over_ema_t3", "T3_w0.00", "raw_T3_w0.00"),
        ("raw_state_gain_t2", "raw_T2_anc", "raw_T2_w0.00"),
        ("raw_t3_over_t2", "raw_T2_w0.00", "raw_T3_w0.00"),
    ):
        pairs = _paired_deltas(per_arm.get(a_name), per_arm.get(b_name))
        if pairs:
            paired_cis[label] = paired_bootstrap_ci([d for _, d in pairs])

    # Identify top-5 worst outlier rows for state_gain (helps diagnose any bad row group)
    state_outliers: list[dict[str, Any]] = []
    sg_pairs = _paired_deltas(per_arm.get("T2_anc"), per_arm.get("T2_w0.00"))
    if sg_pairs:
        sg_pairs.sort(key=lambda x: x[1])
        for iid, d in sg_pairs[:5]:
            m = meta.get(iid, {})
            state_outliers.append(
                {
                    "id": iid,
                    "state_gain": round(d, 5),
                    "source": m.get("source", "unknown"),
                    "think_tokens": int(m.get("think_tokens") or 0),
                }
            )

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
                "bootstrap": paired_bootstrap_ci(deltas) if deltas else None,
            }

    g0_nll = table.get("T2_gates0", {}).get("all_row_nll")
    anc_nll = table.get("T2_anc", {}).get("all_row_nll")
    t2_nll = table.get("T2_w0.00", {}).get("all_row_nll")
    best_nll = table.get(best_t2_arm or "", {}).get("all_row_nll")

    # Recommend EMA vs raw at the deployment target depth (default T=2) using the paired bootstrap CI
    recommended_weights = "ema"
    recommended_weights_significant = False
    target_key = f"raw_over_ema_t{int(target_depth)}"
    target_ci = paired_cis.get(target_key)
    raw_arm_name = f"raw_T{int(target_depth)}_w0.00"
    ema_arm_name = f"T{int(target_depth)}_w0.00"
    if target_ci and target_ci.get("mean") is not None:
        ci_lo = target_ci.get("ci_lo")
        ci_hi = target_ci.get("ci_hi")
        if ci_lo is not None and ci_lo > 0.0:
            recommended_weights = "raw"
            recommended_weights_significant = True
        elif ci_hi is not None and ci_hi < 0.0:
            recommended_weights = "ema"
            recommended_weights_significant = True
        elif float(target_ci["mean"]) > 0.0:
            recommended_weights = "raw"
    elif raw_arm_name in table and ema_arm_name in table:
        raw_val = table[raw_arm_name].get("all_row_nll")
        ema_val = table[ema_arm_name].get("all_row_nll")
        if raw_val is not None and ema_val is not None and raw_val < ema_val:
            recommended_weights = "raw"

    return {
        "recommended_weights": recommended_weights,
        "recommended_weights_target_depth": int(target_depth),
        "recommended_weights_significant": recommended_weights_significant,
        "recommended_weights_ci": target_ci,
        "best_t2_arm": best_t2_arm,
        "recommended_omega": best_omega,
        "loop_gain_t2_w0": round(g0_nll - t2_nll, 5) if (g0_nll is not None and t2_nll is not None) else None,
        "loop_gain_best_t2": round(g0_nll - best_nll, 5) if (g0_nll is not None and best_nll is not None) else None,
        "state_gain_t2_w0": round(anc_nll - t2_nll, 5) if (anc_nll is not None and t2_nll is not None) else None,
        "paired_bootstrap_95ci": paired_cis,
        "worst_state_gain_rows": state_outliers,
        "t3_vs_t2_by_segment": t3_vs_t2,
        "arms": table,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Segmented summary + paired bootstrap 95% CIs of loop_eval.py results.")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--target-depth", type=int, choices=(2, 3), default=2)
    args = ap.parse_args(argv)

    result = summarize_eval_dir(args.eval_dir, args.meta_json, target_depth=args.target_depth)
    text = json.dumps(result, indent=2) + "\n"
    if args.out_json:
        args.out_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
