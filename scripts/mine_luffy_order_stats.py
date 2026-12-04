#!/usr/bin/env python3
"""Mini order-statistics shortest-winner miner (m=8 valid passes, N_max=12) for Round 3 LUFFY demos.

Designed to run asynchronously on the 4x DGX Sparks ($0/hr, prefix-cached) during
Round 2 Cycle 1 & Cycle 2 RunPod training windows (0 extra wall-clock hours).
For each hard prompt, samples independent verified rollouts in waves until either
``m_target`` valid passing traces are collected or ``n_max`` attempts are reached,
and keeps ONLY the shortest valid passing trace ``L_(1)`` alongside empirical
order-statistics metadata (``m_valid``, ``n_attempts``, ``median_chars``,
``min_chars``, ``compression_ratio``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from mine_spark_dataset import (  # noqa: E402
    _extract_prompt_text,
    load_jsonl,
)
from score_opdvr_spark import _verify_rollout, sample_rollout_exact  # noqa: E402


def mine_order_stats_luffy(
    *,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    server: str,
    model: str,
    m_target: int = 8,
    n_max: int = 12,
    wave_size: int = 4,
    workers: int = 2,
    temperature: float = 1.0,
    max_tokens: int = 3072,
    effort: str = "high",
    rollout_passes: int = 2,
    rollout_ckpt: str | None = None,
    rollout_weights: str | None = None,
    timeout: float = 5.0,
    request_timeout: float = 900.0,
    max_prompts: int = 80,
    resume: bool = False,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Mine exact-token shortest-winner LUFFY demos via ``sample_rollout_exact`` (split n=1, T=1.0, pinned sampler).

    Preserves exact ``prompt_token_ids`` and ``completion_token_ids`` (including ``</think>`` and EOS),
    excludes length-truncated traces (``finish_reason == 'length'``), and picks the shortest verified pass
    by token length.
    """
    prompts = load_jsonl(input_jsonl)
    if max_prompts > 0:
        prompts = prompts[: int(max_prompts)]
    if dry_run:
        return {"total_prompts": len(prompts), "kept": 0, "m_target": m_target, "n_max": n_max}

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path = out_path.with_suffix(out_path.suffix + ".seen.txt")
    seen: set[str] = set()
    if resume and seen_path.is_file():
        seen = {line.strip() for line in seen_path.read_text(encoding="utf-8").splitlines() if line.strip()}

    todo = []
    for idx, rec in enumerate(prompts):
        qid = str(rec.get("question_id") or rec.get("id") or f"q_{idx}")
        if qid not in seen:
            todo.append((idx, qid, rec))

    lock = threading.Lock()
    stats = {"total_prompts": len(prompts), "processed": 0, "kept": 0, "zero_pass": 0, "errors": 0}
    mode = "a" if resume else "w"
    t0 = time.monotonic()

    with out_path.open(mode, encoding="utf-8") as fh, seen_path.open(mode, encoding="utf-8") as sfh:
        def _work(item: tuple[int, str, dict[str, Any]]) -> None:
            _, qid, rec = item
            prompt_text = _extract_prompt_text(rec)
            valid_passes: list[dict[str, Any]] = []
            attempts = 0
            try:
                while len(valid_passes) < int(m_target) and attempts < int(n_max):
                    batch_k = min(int(wave_size), int(n_max) - attempts)
                    for _ in range(batch_k):
                        if len(valid_passes) >= int(m_target) or attempts >= int(n_max):
                            break
                        sample = sample_rollout_exact(
                            server=server,
                            model=model,
                            prompt=prompt_text,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            effort=effort,
                            rollout_passes=rollout_passes,
                            rollout_ckpt=rollout_ckpt,
                            rollout_weights=rollout_weights,
                            capture_logprobs=False,
                            api_key=api_key,
                            request_timeout=request_timeout,
                        )
                        attempts += 1
                        if sample.get("finish_reason") == "length":
                            continue
                        p_ids = sample.get("prompt_token_ids")
                        c_ids = sample.get("completion_token_ids")
                        if not (isinstance(p_ids, list) and p_ids and isinstance(c_ids, list) and c_ids):
                            continue
                        ok, _ = _verify_rollout(rec, sample["text"], timeout=timeout)
                        if ok and sample["text"].strip():
                            valid_passes.append(sample)

                row_out = None
                if valid_passes:
                    tok_lens = [len(s["completion_token_ids"]) for s in valid_passes]
                    char_lens = [len(s["text"]) for s in valid_passes]
                    best_idx = min(range(len(valid_passes)), key=lambda i: tok_lens[i])
                    best = valid_passes[best_idx]
                    med_toks = float(statistics.median(tok_lens))
                    med_chars = float(statistics.median(char_lens))
                    row_out = {
                        "question_id": qid,
                        "prompt": prompt_text,
                        "completion": best["text"],
                        "prompt_token_ids": best["prompt_token_ids"],
                        "completion_token_ids": best["completion_token_ids"],
                        "finish_reason": best["finish_reason"],
                        "think_end_rel": best["think_end_rel"],
                        "rollout_passes": int(best["rollout_passes"]),
                        "rollout_ckpt": best["rollout_ckpt"],
                        "rollout_weights": best["rollout_weights"],
                        "effort": effort,
                        "pass_count": len(valid_passes),
                        "n_attempts": attempts,
                        "p_pass_t1": rec.get("p_pass_t1"),
                        "m_valid": len(valid_passes),
                        "expected_quantile": round(1.0 / (len(valid_passes) + 1), 4),
                        "min_tokens": tok_lens[best_idx],
                        "median_tokens": round(med_toks, 1),
                        "min_chars": char_lens[best_idx],
                        "median_chars": round(med_chars, 1),
                        "compression_ratio": round(tok_lens[best_idx] / max(med_toks, 1.0), 4),
                        "source": "luffy_order_stats",
                    }

                with lock:
                    if row_out is not None:
                        fh.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                        fh.flush()
                        stats["kept"] += 1
                    else:
                        stats["zero_pass"] += 1
                    sfh.write(qid + "\n")
                    sfh.flush()
                    stats["processed"] += 1
                    if stats["processed"] % 5 == 0:
                        el = time.monotonic() - t0
                        print(
                            f"[luffy-os] {stats['processed']}/{len(todo)} | kept={stats['kept']} "
                            f"zero={stats['zero_pass']} err={stats['errors']} ({el/60:.1f}m)",
                            file=sys.stderr,
                            flush=True,
                        )
            except Exception as exc:  # noqa: BLE001
                with lock:
                    stats["errors"] += 1
                    print(f"[luffy-os] error on {qid}: {exc}", file=sys.stderr, flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            list(ex.map(_work, todo))

    return stats


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mini order-stats (m=8, N_max=12) exact-token LUFFY shortest-winner miner.")
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--output-jsonl", type=Path, required=True)
    p.add_argument("--server", type=str, default="http://100.112.77.98:8888/v1")
    p.add_argument("--model", type=str, default="deepseek-v4.1-flash")
    p.add_argument("--m-target", type=int, default=8)
    p.add_argument("--n-max", type=int, default=12)
    p.add_argument("--wave-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--effort", type=str, default="high")
    p.add_argument("--rollout-passes", type=int, default=2)
    p.add_argument("--rollout-ckpt", type=str, default=None)
    p.add_argument("--rollout-weights", type=str, default=None)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--max-prompts", type=int, default=80)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    stats = mine_order_stats_luffy(
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output_jsonl,
        server=args.server,
        model=args.model,
        m_target=args.m_target,
        n_max=args.n_max,
        wave_size=args.wave_size,
        workers=args.workers,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        effort=args.effort,
        rollout_passes=args.rollout_passes,
        rollout_ckpt=args.rollout_ckpt,
        rollout_weights=args.rollout_weights,
        timeout=args.timeout,
        request_timeout=args.request_timeout,
        max_prompts=args.max_prompts,
        resume=args.resume,
        api_key=args.api_key,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
