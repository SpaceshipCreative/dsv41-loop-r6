#!/usr/bin/env python3
"""Spark Stage-1.5 OPDVR cross-loop scorer.

Generates ``T=2`` student rollouts against a Spark OpenAI-compatible server,
verifies them with isolated subprocess unit tests, queries sparse top-K
(default ``K=64``) teacher logprobs from ``T=3`` or ``T=2+LoopCD-Logits``, and
writes compact ``.jsonl`` metadata + ``.npz`` (``token_ids``, ``topk_ids``
``int32``, ``topk_logprobs`` ``float16``) shards for RunPod Stage-1.5 ``OPDVR``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from mine_spark_dataset import (  # noqa: E402
    _extract_prompt_text,
    extract_python_code,
    load_jsonl,
    run_python_tests,
    sample_completions_openai,
)


def query_teacher_topk_logprobs(
    *,
    server: str,
    model: str,
    prompt: str,
    completion: str,
    top_k: int = 64,
    api_key: str = "EMPTY",
    request_timeout: float = 300.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query teacher endpoint (``T=3`` or ``T=2+LoopCD-Logits``) for sparse top-K logprobs.

    Uses OpenAI-compatible ``/completions`` with ``echo=True``, ``max_tokens=0``,
    and ``logprobs=top_k`` (supported by vLLM / spark-ds41f). Returns:
      - ``token_ids``: ``[L]`` ``int32``
      - ``topk_ids``: ``[L, K]`` ``int32``
      - ``topk_logprobs``: ``[L, K]`` ``float16``
    """
    url = f"{server.rstrip('/')}/completions"
    payload = {
        "model": model,
        "prompt": f"{prompt}\n{completion}",
        "max_tokens": 0,
        "echo": True,
        "logprobs": int(top_k),
        "return_token_ids": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(request_timeout)) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    choices = body.get("choices") or []
    if not choices:
        raise ValueError("teacher endpoint returned empty choices")
    lp = choices[0].get("logprobs") or {}
    raw_token_ids = lp.get("token_ids") or []
    raw_top_list = lp.get("top_logprobs") or []
    seq_len = len(raw_top_list)
    if seq_len == 0:
        raise ValueError("teacher response missing logprobs.top_logprobs")

    tok_ids = np.zeros((seq_len,), dtype=np.int32)
    topk_ids = np.zeros((seq_len, int(top_k)), dtype=np.int32)
    topk_lps = np.full((seq_len, int(top_k)), -100.0, dtype=np.float16)

    for pos, entry in enumerate(raw_top_list):
        if pos < len(raw_token_ids) and raw_token_ids[pos] is not None:
            tok_ids[pos] = int(raw_token_ids[pos])
        if not entry:
            continue
        # Support both {token_id_str: logprob} and list[{"token_id": int, "logprob": float}]
        if isinstance(entry, dict):
            items = sorted(entry.items(), key=lambda kv: float(kv[1]), reverse=True)[
                : int(top_k)
            ]
            for j, (k_str, val) in enumerate(items):
                try:
                    topk_ids[pos, j] = int(k_str)
                except ValueError:
                    topk_ids[pos, j] = abs(hash(k_str)) % (2**31 - 1)
                topk_lps[pos, j] = np.float16(float(val))
        elif isinstance(entry, list):
            items = sorted(entry, key=lambda d: float(d["logprob"]), reverse=True)[
                : int(top_k)
            ]
            for j, item in enumerate(items):
                topk_ids[pos, j] = int(item["token_id"])
                topk_lps[pos, j] = np.float16(float(item["logprob"]))

    return tok_ids, topk_ids, topk_lps


def score_opdvr_shards(
    *,
    input_jsonl: str | Path,
    output_dir: str | Path,
    student_server: str,
    student_model: str,
    teacher_server: str,
    teacher_model: str,
    top_k: int = 64,
    temperature: float = 0.6,
    max_tokens: int = 8192,
    effort: str = "high",
    timeout: float = 5.0,
    keep_only_verified: bool = False,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, int]:
    """Generate ``T=2`` rollouts, verify them, score with ``T=3``/LoopCD teacher, save shards."""
    prompts = load_jsonl(input_jsonl)
    if dry_run:
        return {
            "total_prompts": len(prompts),
            "scored": 0,
            "verified_pass": 0,
            "top_k": int(top_k),
        }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "opdvr_meta.jsonl"
    npz_path = out / "opdvr_shard_0000.npz"

    meta_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    verified_pass = 0

    for idx, rec in enumerate(prompts):
        qid = str(rec.get("question_id", f"q_{idx}"))
        prompt_text = _extract_prompt_text(rec)
        tests = rec.get("tests")
        if tests is None and "public_test_cases" in rec:
            raw_tc = rec["public_test_cases"]
            tests = json.loads(raw_tc) if isinstance(raw_tc, str) else raw_tc

        comps = sample_completions_openai(
            server=student_server,
            model=student_model,
            prompt=prompt_text,
            k=1,
            temperature=temperature,
            max_tokens=max_tokens,
            effort=effort,
            api_key=api_key,
        )
        completion = comps[0] if comps else ""
        code = extract_python_code(completion)
        passed, status = (
            run_python_tests(code, tests, timeout=timeout)
            if tests is not None
            else (True, "unverified")
        )
        if passed:
            verified_pass += 1
        if keep_only_verified and not passed:
            continue

        tok_ids, topk_ids, topk_lps = query_teacher_topk_logprobs(
            server=teacher_server,
            model=teacher_model,
            prompt=prompt_text,
            completion=completion,
            top_k=top_k,
            api_key=api_key,
        )
        key_pfx = f"s{len(meta_rows)}"
        arrays[f"{key_pfx}_token_ids"] = tok_ids
        arrays[f"{key_pfx}_topk_ids"] = topk_ids
        arrays[f"{key_pfx}_topk_logprobs"] = topk_lps
        meta_rows.append(
            {
                "shard_key": key_pfx,
                "question_id": qid,
                "prompt": prompt_text,
                "completion": completion,
                "verified_pass": bool(passed),
                "verify_status": status,
                "seq_len": int(tok_ids.shape[0]),
                "top_k": int(top_k),
            }
        )

    np.savez_compressed(npz_path, **arrays)
    with meta_path.open("w", encoding="utf-8") as fh:
        for row in meta_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total_prompts": len(prompts),
        "scored": len(meta_rows),
        "verified_pass": verified_pass,
        "top_k": int(top_k),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Spark Stage-1.5 OPDVR cross-loop top-K teacher logprob scorer."
    )
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--student-server", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--student-model", type=str, required=True)
    p.add_argument("--teacher-server", type=str, default="http://127.0.0.1:8001/v1")
    p.add_argument("--teacher-model", type=str, required=True)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--effort", type=str, default="high")
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--keep-only-verified", action="store_true")
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    stats = score_opdvr_shards(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        student_server=args.student_server,
        student_model=args.student_model,
        teacher_server=args.teacher_server,
        teacher_model=args.teacher_model,
        top_k=args.top_k,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        effort=args.effort,
        timeout=args.timeout,
        keep_only_verified=args.keep_only_verified,
        api_key=args.api_key,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
