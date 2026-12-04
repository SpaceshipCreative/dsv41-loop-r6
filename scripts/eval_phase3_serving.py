#!/usr/bin/env python3
"""Phase 3 ($0 Spark) serving-parity, Eagle3, disjoint split, and paired task-level evaluation harness.

Subcommands (--mode):
  - probe:   Verifies live Spark /v1/models, exact-token /v1/chat/completions (pinned sampler),
             /tokenize prompt-ID parity, echo=True logprobs=32 alignment (TileLang prompt_ids fix),
             and /metrics Eagle3 speculative-decoding acceptance rate + decode tok/s.
  - split:   Merges T=1 mined baselines (hard + easy4of4 + zero0of4) with original prompt test cases
             and creates strictly disjoint, stratified held_out_eval.jsonl vs rl_train_prompts.jsonl
             BEFORE any adapter rollouts are generated.
  - eval:    Runs a resumable task-level evaluation arm on held_out_eval.jsonl using exact-token
             sampling (pinned temperature/top_p/top_k), recording verified pass@1, wall-clock seconds,
             token counts, finish_reason, and vLLM /metrics Eagle3 deltas.
  - compare: Computes paired prompt-level bootstrap 95% CIs across evaluated arms (pass@1, token
             length, wall-clock GPU seconds, tok/s, and Eagle3 acceptance rate).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from mine_spark_dataset import _extract_prompt_text, load_jsonl  # noqa: E402
from score_opdvr_spark import (  # noqa: E402
    _server_root,
    _verify_rollout,
    query_teacher_topk_logprobs,
    sample_rollout_exact,
    tokenize_messages,
)
from summarize_loop_eval import paired_bootstrap_ci  # noqa: E402


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+eE0-9\.]+)$")


def scrape_vllm_metrics(server: str, timeout: float = 15.0) -> dict[str, float]:
    """Scrape vLLM Prometheus /metrics and aggregate key spec-decode / token counters."""
    url = f"{_server_root(server)}/metrics"
    totals: dict[str, float] = defaultdict(float)
    try:
        with urllib.request.urlopen(url, timeout=float(timeout)) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line.strip())
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        if any(
            k in name
            for k in (
                "spec_decode",
                "generation_tokens_total",
                "prompt_tokens_total",
                "e2e_request_latency_seconds",
                "time_per_output_token",
                "num_requests_running",
            )
        ):
            try:
                totals[name] += float(val_s)
            except ValueError:
                pass
    return dict(totals)


def summarize_spec_metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    """Compute speculative-decoding (Eagle3) acceptance rate and mean accepted length from metric deltas."""
    delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in set(before) | set(after)}
    drafts = 0.0
    accepted = 0.0
    draft_toks = 0.0
    for k, v in delta.items():
        if k.endswith("spec_decode_num_drafts_total") or k.endswith("spec_decode_num_drafts"):
            drafts += v
        elif k.endswith("spec_decode_num_accepted_tokens_total") or k.endswith("spec_decode_num_accepted_tokens"):
            accepted += v
        elif k.endswith("spec_decode_num_draft_tokens_total") or k.endswith("spec_decode_num_draft_tokens"):
            draft_toks += v
    gen_toks = sum(v for k, v in delta.items() if k.endswith("generation_tokens_total"))
    out: dict[str, Any] = {
        "delta_generation_tokens": round(gen_toks, 1),
        "delta_drafts": round(drafts, 1),
        "delta_draft_tokens": round(draft_toks, 1),
        "delta_accepted_tokens": round(accepted, 1),
        "acceptance_rate": round(accepted / draft_toks, 4) if draft_toks > 0 else None,
        "mean_accepted_per_step": round(1.0 + accepted / drafts, 4) if drafts > 0 else None,
        "raw_spec_deltas": {k: round(v, 4) for k, v in sorted(delta.items()) if "spec_decode" in k and abs(v) > 0},
    }
    return out


def run_probe(
    *,
    server: str,
    model: str,
    effort: str = "high",
    top_k: int = 32,
    api_key: str = "EMPTY",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run live serving parity checks: exact rollout, /tokenize parity, echo top-32, and Eagle3 burst."""
    models_url = f"{server.rstrip('/')}/models"
    with urllib.request.urlopen(models_url, timeout=30.0) as resp:
        models_body = json.loads(resp.read().decode("utf-8"))

    probe_prompts = [
        "Compute 17 * 23 and put the final integer in \\boxed{}.",
        "Write a Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1).",
        "If a train travels 120 km in 1.5 hours, what is its average speed in km/h? Put the number in \\boxed{}.",
        "In Python, write `is_prime(n: int) -> bool` handling n <= 1 cleanly.",
    ]

    m_before = scrape_vllm_metrics(server)
    samples = []
    t_burst0 = time.perf_counter()
    for idx, prompt in enumerate(probe_prompts):
        t0 = time.perf_counter()
        samp = sample_rollout_exact(
            server=server,
            model=model,
            prompt=prompt,
            temperature=1.0,
            max_tokens=1024,
            effort=effort,
            capture_logprobs=True,
            api_key=api_key,
            request_timeout=300.0,
        )
        dt = time.perf_counter() - t0
        tok_ids_ref = tokenize_messages(
            server=server,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            effort=effort,
            api_key=api_key,
            request_timeout=120.0,
        )
        prompt_exact = samp["prompt_token_ids"] == tok_ids_ref
        p_ids = samp["prompt_token_ids"] or []
        c_ids = samp["completion_token_ids"] or []
        old_lp = samp["old_logp"] or []

        echo_info = None
        if idx == 0 and p_ids and c_ids:
            full_ids = p_ids + c_ids
            ls = len(p_ids)
            echo_ids, topk_ids, topk_lps = query_teacher_topk_logprobs(
                server=server,
                model=model,
                token_ids=full_ids,
                top_k=int(top_k),
                api_key=api_key,
                request_timeout=300.0,
            )
            t_idx_span = topk_ids[ls : len(full_ids)]
            t_lp_span = topk_lps[ls : len(full_ids)]
            realized = echo_ids[ls : len(full_ids)]
            hits = np.any(t_idx_span == realized[:, None], axis=1)
            # Compare rollout old_logp vs echo topk logprob at positions where realized token is in top-K
            diffs = []
            for pos_i in range(len(realized)):
                matches = np.where(t_idx_span[pos_i] == realized[pos_i])[0]
                if len(matches) > 0:
                    diffs.append(abs(float(old_lp[pos_i]) - float(t_lp_span[pos_i, matches[0]])))
            echo_info = {
                "seq_len": len(full_ids),
                "completion_len": len(c_ids),
                "top_k": int(top_k),
                "realized_in_topk_rate": round(float(np.mean(hits)), 4),
                "rollout_vs_echo_mean_abs_diff": round(float(np.mean(diffs)), 6) if diffs else None,
                "rollout_vs_echo_max_abs_diff": round(float(np.max(diffs)), 6) if diffs else None,
            }

        samples.append(
            {
                "idx": idx,
                "prompt_len": len(p_ids),
                "completion_len": len(c_ids),
                "finish_reason": samp["finish_reason"],
                "ends_with_eos": bool(c_ids and c_ids[-1] == 1),
                "tokenize_prompt_exact_match": bool(prompt_exact),
                "old_logp_len_match": len(old_lp) == len(c_ids),
                "think_end_rel": samp["think_end_rel"],
                "wall_s": round(dt, 3),
                "tok_per_s": round(len(c_ids) / max(dt, 1e-6), 2),
                "echo_top32": echo_info,
            }
        )
    burst_s = time.perf_counter() - t_burst0
    m_after = scrape_vllm_metrics(server)
    spec_delta = summarize_spec_metrics_delta(m_before, m_after)

    total_comp_toks = sum(s["completion_len"] for s in samples)
    result = {
        "server": server,
        "model": model,
        "effort": effort,
        "models_reported": [m.get("id") for m in (models_body.get("data") or [])],
        "all_prompt_tokenize_exact": all(s["tokenize_prompt_exact_match"] for s in samples),
        "all_old_logp_exact": all(s["old_logp_len_match"] for s in samples),
        "all_stopped_end_with_eos": all(
            s["ends_with_eos"] for s in samples if s["finish_reason"] == "stop"
        ),
        "burst_wall_s": round(burst_s, 3),
        "burst_completion_tokens": total_comp_toks,
        "burst_tok_per_s": round(total_comp_toks / max(burst_s, 1e-6), 2),
        "spec_decode_metrics": spec_delta,
        "samples": samples,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _bucket_of(p_pass_t1: float) -> str:
    if p_pass_t1 <= 0.0:
        return "zero0of4"
    if p_pass_t1 >= 1.0:
        return "easy4of4"
    return "hard1_3of4"


def run_split(
    *,
    prompt_pools: Sequence[Path],
    baseline_files: Sequence[Path],
    out_dir: Path,
    eval_per_stratum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Build strictly disjoint, stratified held_out_eval.jsonl and rl_train_prompts.jsonl."""
    raw_by_qid: dict[str, dict[str, Any]] = {}
    for pp in prompt_pools:
        domain = "math" if "math" in pp.name.lower() else "coding"
        for idx, rec in enumerate(load_jsonl(pp)):
            qid = str(rec.get("question_id") or rec.get("id") or f"{domain}_{idx}")
            r = dict(rec)
            r["question_id"] = qid
            r.setdefault("domain", domain)
            raw_by_qid[qid] = r

    t1_by_qid: dict[str, dict[str, Any]] = {}
    for bf in baseline_files:
        if not bf.is_file():
            continue
        for rec in load_jsonl(bf):
            qid = str(rec.get("question_id") or rec.get("id") or "")
            if qid and rec.get("p_pass_t1") is not None:
                t1_by_qid[qid] = rec

    merged: list[dict[str, Any]] = []
    for qid, t1_rec in t1_by_qid.items():
        base = raw_by_qid.get(qid)
        if base is None:
            continue
        row = dict(base)
        row["p_pass_t1"] = float(t1_rec["p_pass_t1"])
        row["t1_bucket"] = _bucket_of(row["p_pass_t1"])
        row["prompt_text"] = _extract_prompt_text(row)
        merged.append(row)

    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in merged:
        by_stratum[(str(r["domain"]), str(r["t1_bucket"]))].append(r)

    rng = random.Random(int(seed))
    eval_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    stratum_counts: dict[str, dict[str, int]] = {}
    for key in sorted(by_stratum):
        items = sorted(by_stratum[key], key=lambda x: x["question_id"])
        rng.shuffle(items)
        n_eval = min(int(eval_per_stratum), max(1, len(items) // 3)) if len(items) >= 3 else 0
        eval_rows.extend(items[:n_eval])
        train_rows.extend(items[n_eval:])
        stratum_counts[f"{key[0]}:{key[1]}"] = {
            "total": len(items),
            "held_out_eval": n_eval,
            "rl_train": len(items) - n_eval,
        }

    # Strict disjointness check on both question_id and normalized prompt text
    eval_qids = {r["question_id"] for r in eval_rows}
    train_qids = {r["question_id"] for r in train_rows}
    assert not (eval_qids & train_qids), "question_id overlap between held_out_eval and rl_train!"
    eval_prompts = {r["prompt_text"].strip() for r in eval_rows}
    train_rows_clean = [r for r in train_rows if r["prompt_text"].strip() not in eval_prompts]
    dropped_dup_prompts = len(train_rows) - len(train_rows_clean)

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "held_out_eval.jsonl"
    train_path = out_dir / "rl_train_prompts.jsonl"
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    train_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows_clean) + "\n", encoding="utf-8"
    )
    receipt = {
        "seed": int(seed),
        "eval_per_stratum": int(eval_per_stratum),
        "total_merged_with_t1": len(merged),
        "held_out_eval": len(eval_rows),
        "rl_train": len(train_rows_clean),
        "dropped_duplicate_prompt_text_from_train": dropped_dup_prompts,
        "strata": stratum_counts,
    }
    (out_dir / "split_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_eval_arm(
    *,
    eval_jsonl: Path,
    out_dir: Path,
    arm_name: str,
    server: str,
    model: str,
    k: int = 2,
    workers: int = 2,
    temperature: float = 1.0,
    max_tokens: int = 8192,
    effort: str = "high",
    rollout_passes: int = 2,
    capture_logprobs_first_n: int = 16,
    timeout: float = 5.0,
    request_timeout: float = 900.0,
    resume: bool = True,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """Run one resumable paired evaluation arm on held_out_eval.jsonl with full compute accounting."""
    prompts = load_jsonl(eval_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm_name}.jsonl"
    meta_path = out_dir / f"{arm_name}.meta.json"

    done_pairs: set[tuple[str, int]] = set()
    if resume and out_path.is_file():
        for rec in load_jsonl(out_path):
            done_pairs.add((str(rec["question_id"]), int(rec["sample_idx"])))

    tasks: list[tuple[int, dict[str, Any], int]] = []
    for p_idx, rec in enumerate(prompts):
        qid = str(rec["question_id"])
        for j in range(int(k)):
            if (qid, j) not in done_pairs:
                tasks.append((p_idx, rec, j))

    m_before = scrape_vllm_metrics(server)
    t_arm0 = time.perf_counter()
    lock = threading.Lock()
    stats = {"arm": arm_name, "prompts": len(prompts), "k": int(k), "completed_new": 0, "errors": 0}
    mode = "a" if (resume and out_path.is_file()) else "w"

    with out_path.open(mode, encoding="utf-8") as fh:
        def _work(item: tuple[int, dict[str, Any], int]) -> None:
            p_idx, rec, j = item
            qid = str(rec["question_id"])
            prompt_text = _extract_prompt_text(rec)
            want_lp = (p_idx < int(capture_logprobs_first_n)) and (j == 0)
            try:
                t0 = time.perf_counter()
                samp = sample_rollout_exact(
                    server=server,
                    model=model,
                    prompt=prompt_text,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    effort=effort,
                    rollout_passes=rollout_passes,
                    capture_logprobs=want_lp,
                    api_key=api_key,
                    request_timeout=request_timeout,
                )
                wall_s = time.perf_counter() - t0
                passed, status = _verify_rollout(rec, samp["text"], timeout=timeout)
                p_ids = samp["prompt_token_ids"] or []
                c_ids = samp["completion_token_ids"] or []
                think_end_rel = samp["think_end_rel"]
                row: dict[str, Any] = {
                    "arm": arm_name,
                    "question_id": qid,
                    "sample_idx": j,
                    "domain": rec.get("domain", "coding"),
                    "t1_bucket": rec.get("t1_bucket", "unknown"),
                    "p_pass_t1": rec.get("p_pass_t1"),
                    "effort": effort,
                    "rollout_passes": int(rollout_passes),
                    "verified_pass": bool(passed),
                    "verify_status": status,
                    "finish_reason": samp["finish_reason"],
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(c_ids),
                    "think_tokens": int(think_end_rel) if think_end_rel is not None else 0,
                    "wall_s": round(wall_s, 3),
                    "tok_per_s": round(len(c_ids) / max(wall_s, 1e-6), 2),
                    "text": samp["text"],
                }
                if want_lp and samp["old_logp"]:
                    row["prompt_token_ids"] = p_ids
                    row["completion_token_ids"] = c_ids
                    row["old_logp"] = samp["old_logp"]
                with lock:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    stats["completed_new"] += 1
                    if stats["completed_new"] % 10 == 0:
                        el = time.perf_counter() - t_arm0
                        print(
                            f"[phase3-eval:{arm_name}] {stats['completed_new']}/{len(tasks)} "
                            f"err={stats['errors']} ({el/60:.1f}m)",
                            file=sys.stderr,
                            flush=True,
                        )
            except Exception as exc:  # noqa: BLE001
                with lock:
                    stats["errors"] += 1
                    print(f"[phase3-eval:{arm_name}] error on {qid}#{j}: {exc}", file=sys.stderr, flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            list(ex.map(_work, tasks))

    arm_wall_s = time.perf_counter() - t_arm0
    m_after = scrape_vllm_metrics(server)
    spec_delta = summarize_spec_metrics_delta(m_before, m_after)

    all_rows = load_jsonl(out_path)
    meta = {
        "arm": arm_name,
        "server": server,
        "model": model,
        "effort": effort,
        "rollout_passes": int(rollout_passes),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "k": int(k),
        "workers": int(workers),
        "total_records": len(all_rows),
        "pass_rate": round(float(np.mean([1.0 if r["verified_pass"] else 0.0 for r in all_rows])), 4) if all_rows else None,
        "length_cap_frac": round(float(np.mean([1.0 if r["finish_reason"] == "length" else 0.0 for r in all_rows])), 4) if all_rows else None,
        "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in all_rows])), 1) if all_rows else None,
        "mean_wall_s": round(float(np.mean([r["wall_s"] for r in all_rows])), 2) if all_rows else None,
        "total_arm_wall_s": round(arm_wall_s, 2),
        "spec_decode_metrics": spec_delta,
        "errors_this_run": stats["errors"],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_compare(*, eval_dir: Path, ref_arm: str, out_json: Path | None = None) -> dict[str, Any]:
    """Compare all evaluated arms in eval_dir with paired prompt-level bootstrap 95% CIs."""
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    arm_meta: dict[str, dict[str, Any]] = {}
    for p in sorted(eval_dir.glob("*.jsonl")):
        if p.name in ("held_out_eval.jsonl", "rl_train_prompts.jsonl"):
            continue
        arm_rows[p.stem] = load_jsonl(p)
        mp = eval_dir / f"{p.stem}.meta.json"
        if mp.is_file():
            arm_meta[p.stem] = json.loads(mp.read_text(encoding="utf-8"))

    by_arm_prompt: dict[str, dict[str, dict[str, Any]]] = {}
    arm_summary: dict[str, dict[str, Any]] = {}
    for name, rows in arm_rows.items():
        grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grp[str(r["question_id"])].append(r)
        p_map: dict[str, dict[str, Any]] = {}
        for qid, items in grp.items():
            p_map[qid] = {
                "pass_rate": float(np.mean([1.0 if x["verified_pass"] else 0.0 for x in items])),
                "any_pass": float(any(x["verified_pass"] for x in items)),
                "mean_tokens": float(np.mean([x["completion_tokens"] for x in items])),
                "mean_wall_s": float(np.mean([x["wall_s"] for x in items])),
                "domain": items[0].get("domain", "coding"),
                "t1_bucket": items[0].get("t1_bucket", "unknown"),
            }
        by_arm_prompt[name] = p_map
        by_dom: dict[str, float] = {}
        for dom in sorted({v["domain"] for v in p_map.values()}):
            vals = [v["pass_rate"] for v in p_map.values() if v["domain"] == dom]
            by_dom[dom] = round(float(np.mean(vals)), 4)
        by_bkt: dict[str, float] = {}
        for bkt in sorted({v["t1_bucket"] for v in p_map.values()}):
            vals = [v["pass_rate"] for v in p_map.values() if v["t1_bucket"] == bkt]
            by_bkt[bkt] = round(float(np.mean(vals)), 4)
        arm_summary[name] = {
            "n_prompts": len(p_map),
            "n_samples": len(rows),
            "pass_at_1": round(float(np.mean([v["pass_rate"] for v in p_map.values()])), 4) if p_map else None,
            "pass_at_k": round(float(np.mean([v["any_pass"] for v in p_map.values()])), 4) if p_map else None,
            "by_domain": by_dom,
            "by_t1_bucket": by_bkt,
            "mean_completion_tokens": round(float(np.mean([v["mean_tokens"] for v in p_map.values()])), 1) if p_map else None,
            "mean_wall_s_per_sample": round(float(np.mean([v["mean_wall_s"] for v in p_map.values()])), 2) if p_map else None,
            "length_cap_frac": round(float(np.mean([1.0 if r["finish_reason"] == "length" else 0.0 for r in rows])), 4) if rows else None,
            "spec_decode": (arm_meta.get(name) or {}).get("spec_decode_metrics"),
        }

    paired: dict[str, Any] = {}
    ref_map = by_arm_prompt.get(ref_arm, {})
    for name, p_map in by_arm_prompt.items():
        if name == ref_arm:
            continue
        shared = sorted(set(ref_map) & set(p_map))
        pass_deltas = [p_map[q]["pass_rate"] - ref_map[q]["pass_rate"] for q in shared]
        tok_deltas = [p_map[q]["mean_tokens"] - ref_map[q]["mean_tokens"] for q in shared]
        wall_deltas = [p_map[q]["mean_wall_s"] - ref_map[q]["mean_wall_s"] for q in shared]
        paired[f"{name}_vs_{ref_arm}"] = {
            "n_shared_prompts": len(shared),
            "pass_at_1_delta_ci": paired_bootstrap_ci(pass_deltas),
            "tokens_delta_ci": paired_bootstrap_ci(tok_deltas),
            "wall_s_delta_ci": paired_bootstrap_ci(wall_deltas),
            "prompt_wins": int(sum(1 for d in pass_deltas if d > 1e-9)),
            "prompt_losses": int(sum(1 for d in pass_deltas if d < -1e-9)),
            "prompt_ties": int(sum(1 for d in pass_deltas if abs(d) <= 1e-9)),
        }

    result = {"ref_arm": ref_arm, "arms": arm_summary, "paired_vs_ref": paired}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 3 ($0 Spark) serving-parity, split, and paired task eval.")
    p.add_argument("--mode", choices=("probe", "split", "eval", "compare"), required=True)
    p.add_argument("--server", type=str, default="http://100.112.77.98:8888/v1")
    p.add_argument("--model", type=str, default="deepseek-v4.1-flash")
    p.add_argument("--effort", type=str, default="high")
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--prompt-pool", action="append", default=[])
    p.add_argument("--baseline-file", action="append", default=[])
    p.add_argument("--eval-per-stratum", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-jsonl", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--arm", type=str, default="t2_raw_high")
    p.add_argument("--ref-arm", type=str, default="t1_high")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--rollout-passes", type=int, default=2)
    p.add_argument("--capture-logprobs-first-n", type=int, default=16)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    args = p.parse_args(argv)

    if args.mode == "probe":
        res = run_probe(
            server=args.server, model=args.model, effort=args.effort,
            top_k=args.top_k, api_key=args.api_key, out_json=args.out_json,
        )
    elif args.mode == "split":
        if args.out_dir is None:
            raise SystemExit("--out-dir required for --mode split")
        res = run_split(
            prompt_pools=[Path(x) for x in args.prompt_pool],
            baseline_files=[Path(x) for x in args.baseline_file],
            out_dir=args.out_dir,
            eval_per_stratum=args.eval_per_stratum,
            seed=args.seed,
        )
    elif args.mode == "eval":
        if args.eval_jsonl is None or args.out_dir is None:
            raise SystemExit("--eval-jsonl and --out-dir required for --mode eval")
        res = run_eval_arm(
            eval_jsonl=args.eval_jsonl,
            out_dir=args.out_dir,
            arm_name=args.arm,
            server=args.server,
            model=args.model,
            k=args.k,
            workers=args.workers,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            effort=args.effort,
            rollout_passes=args.rollout_passes,
            capture_logprobs_first_n=args.capture_logprobs_first_n,
            timeout=args.timeout,
            request_timeout=args.request_timeout,
            resume=not args.no_resume,
            api_key=args.api_key,
        )
    else:
        if args.out_dir is None:
            raise SystemExit("--out-dir required for --mode compare")
        res = run_compare(eval_dir=args.out_dir, ref_arm=args.ref_arm, out_json=args.out_json)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
