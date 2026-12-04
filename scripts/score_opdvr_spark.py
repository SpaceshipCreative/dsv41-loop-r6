#!/usr/bin/env python3
"""Spark Stage-1.5 OPDVR & Stage-2 RLTT+SAPO rollout/teacher-scoring pipeline.

Token-exact pipeline built around vLLM's ``return_token_ids=True`` and
``return_tokens_as_token_ids=True`` (never re-tokenizing reconstructed text):
  - ``rollout``: concurrent on-policy ``T=2`` rollouts on Spark at ``T=1.0``
    (``omega=0``, no truncation), recording exact ``prompt_token_ids``,
    ``completion_token_ids`` (including ``</think>`` and EOS), ``old_logp``,
    ``finish_reason``, and multi-domain verification.
  - ``teacher``: queries Spark ``T=3`` endpoint with exact integer ``token_ids``
    (``echo=True, max_tokens=0, logprobs=top_k`` with ``top_k <= 32``), parses
    ``token_id:N`` keys, slices the exact completion span ``topk[ls : s+1]``,
    and asserts realized-token top-K hit-rate alignment before writing shards.
    Pass ``--skip-teacher`` to pack exact token-ID rows for on-the-fly MLX
    ``T=3`` teacher scoring in ``loop_sft_train.py``.
  - ``rltt``: builds verified RLTT+SAPO+Dr.GRPO+LUFFY datasets from exact
    rollout token IDs, drops truncated/unverifiable rows, computes unbiased
    RLOO shrinkage counterfactual advantages against ``p_pass_t1`` with
    pass-gated length bonus, and packs ``rows_rltt.jsonl`` + ``.npz`` shards.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from mine_spark_dataset import (  # noqa: E402
    _extract_prompt_text,
    extract_code_for_lang,
    extract_math_answer,
    load_jsonl,
    run_code_tests,
    verify_constraints,
    verify_math_answer,
)

THINK_END_ID = 128822
SPARK_TOPK_MAX = 32


def _tokens_hex(ids: Sequence[int]) -> str:
    arr = np.asarray(ids, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _server_root(server: str) -> str:
    s = server.rstrip("/")
    return s[:-3] if s.endswith("/v1") else s


def _post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    timeout: float = 300.0,
    max_retries: int = 6,
) -> dict[str, Any]:
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "dsv41-loop/1.0",
    }
    retryable = {408, 429, 500, 502, 503, 504}
    for attempt in range(max(1, int(max_retries))):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in retryable or attempt + 1 >= max_retries:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if retry_after is not None:
                try:
                    delay = max(1.0, min(60.0, float(retry_after)))
                except ValueError:
                    delay = min(60.0, (2.0 ** attempt) + random.uniform(0.0, 1.0))
            else:
                delay = min(60.0, (2.0 ** attempt) + random.uniform(0.0, 1.0))
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(60.0, (2.0 ** attempt) + random.uniform(0.0, 1.0)))
    raise RuntimeError("unreachable")


def parse_token_id_str(raw: str | int) -> int:
    """Parse vLLM ``return_tokens_as_token_ids=True`` keys (``'token_id:2581'`` or integer).
    Raises ``ValueError`` on raw decoded strings (never hashes strings)."""
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    s = str(raw).strip()
    if s.startswith("token_id:"):
        return int(s.split(":", 1)[1])
    return int(s)


def _verify_rollout(rec: dict[str, Any], completion: str, timeout: float = 5.0) -> tuple[bool, str]:
    """Multi-language / multi-domain verifier. Unverifiable rows return (False, 'unverifiable')."""
    tests = rec.get("tests")
    if tests is None and "public_test_cases" in rec:
        raw_tc = rec["public_test_cases"]
        tests = json.loads(raw_tc) if isinstance(raw_tc, str) else raw_tc
    if tests is not None:
        lang = str(rec.get("language") or rec.get("lang") or "python").lower().strip()
        code = extract_code_for_lang(completion, lang)
        return run_code_tests(code, tests, lang=lang, timeout=timeout)
    gold = rec.get("answer")
    if gold is None:
        gold = rec.get("gold")
    if gold is None:
        gold = rec.get("expected_answer")
    if gold is not None:
        pred = extract_math_answer(completion)
        ok, reason = verify_math_answer(pred, str(gold))
        return bool(ok), str(reason)
    constraints = rec.get("constraints")
    if constraints is not None:
        return verify_constraints(completion, constraints)
    return False, "unverifiable"


def tokenize_messages(
    *,
    server: str,
    model: str,
    messages: list[dict[str, Any]],
    effort: str = "high",
    api_key: str = "EMPTY",
    request_timeout: float = 120.0,
) -> list[int]:
    """Tokenize chat messages via vLLM ``POST /tokenize`` using the server's exact chat template."""
    url = f"{_server_root(server)}/tokenize"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "add_generation_prompt": True,
    }
    if effort and effort != "direct":
        payload["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": effort}
    body = _post_json(url, payload, api_key=api_key, timeout=request_timeout)
    tokens = body.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError(f"/tokenize returned invalid tokens: {body!r}")
    return [int(t) for t in tokens]


def tokenize_text_no_special(
    *,
    server: str,
    model: str,
    text: str,
    api_key: str = "EMPTY",
    request_timeout: float = 120.0,
) -> list[int]:
    """Tokenize raw completion text without adding BOS via vLLM ``POST /tokenize``."""
    url = f"{_server_root(server)}/tokenize"
    body = _post_json(
        url,
        {"model": model, "prompt": text, "add_special_tokens": False},
        api_key=api_key,
        timeout=request_timeout,
    )
    tokens = body.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError(f"/tokenize(prompt) returned invalid tokens: {body!r}")
    return [int(t) for t in tokens]


def query_teacher_topk_logprobs(
    *,
    server: str,
    model: str,
    token_ids: Sequence[int],
    top_k: int = 32,
    api_key: str = "EMPTY",
    request_timeout: float = 300.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Query teacher endpoint (``T=3``) for sparse top-K logprobs on exact integer ``token_ids``.

    Sends ``prompt`` as a list of ints (zero re-tokenization / template drift) with
    ``echo=True, max_tokens=0, logprobs=top_k, return_token_ids=True, return_tokens_as_token_ids=True``.
    Returns:
      - ``echo_token_ids``: ``[L]`` ``int32``
      - ``topk_ids``: ``[L, K]`` ``int32`` (index ``i`` is the top-K distribution predicting ``echo_token_ids[i]``;
        index ``0`` is empty because vLLM echo entry 0 is ``None``)
      - ``topk_logprobs``: ``[L, K]`` ``float16``
    """
    ids_in = [int(t) for t in token_ids]
    if len(ids_in) < 2:
        raise ValueError("token_ids must have length >= 2")
    url = f"{server.rstrip('/')}/completions"
    payload = {
        "model": model,
        "prompt": ids_in,
        "max_tokens": 0,
        "echo": True,
        "logprobs": int(top_k),
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    body = _post_json(url, payload, api_key=api_key, timeout=request_timeout)

    choices = body.get("choices") or []
    if not choices:
        raise ValueError("teacher endpoint returned empty choices")
    choice = choices[0]
    lp = choice.get("logprobs") or {}
    raw_top_list = lp.get("top_logprobs") or []
    seq_len = len(raw_top_list)
    if seq_len == 0:
        raise ValueError("teacher response missing logprobs.top_logprobs")

    # Resolve ground-truth token IDs from choice/body prompt_token_ids (vLLM schema) or lp.token_ids
    raw_token_ids = (
        choice.get("prompt_token_ids")
        or body.get("prompt_token_ids")
        or lp.get("token_ids")
        or (lp.get("tokens") if lp.get("tokens") else None)
        or ids_in
    )
    if len(raw_token_ids) != seq_len:
        raise ValueError(
            f"teacher echo token_ids length ({len(raw_token_ids)}) != top_logprobs length ({seq_len})"
        )
    if raw_top_list[0] is not None:
        raise ValueError(
            f"teacher echo top_logprobs[0] expected None (BOS sentinel), got {type(raw_top_list[0]).__name__}"
        )
    tok_ids = np.asarray([parse_token_id_str(t) for t in raw_token_ids], dtype=np.int32)
    if len(ids_in) == seq_len and not np.array_equal(tok_ids, np.asarray(ids_in, dtype=np.int32)):
        raise ValueError("teacher echo token_ids do not match submitted integer token_ids")

    topk_ids = np.zeros((seq_len, int(top_k)), dtype=np.int32)
    topk_lps = np.full((seq_len, int(top_k)), -100.0, dtype=np.float16)

    for pos, entry in enumerate(raw_top_list):
        if not entry:
            continue
        if isinstance(entry, dict):
            items = sorted(entry.items(), key=lambda kv: float(kv[1]), reverse=True)[: int(top_k)]
            for j, (k_str, val) in enumerate(items):
                topk_ids[pos, j] = parse_token_id_str(k_str)
                topk_lps[pos, j] = np.float16(float(val))
        elif isinstance(entry, list):
            items = sorted(entry, key=lambda d: float(d["logprob"]), reverse=True)[: int(top_k)]
            for j, item in enumerate(items):
                tid = item.get("token_id") if item.get("token_id") is not None else item["token"]
                topk_ids[pos, j] = parse_token_id_str(tid)
                topk_lps[pos, j] = np.float16(float(item["logprob"]))

    return tok_ids, topk_ids, topk_lps


def sample_rollout_exact(
    *,
    server: str,
    model: str,
    prompt: str,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = -1,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    max_tokens: int = 3072,
    effort: str = "high",
    rollout_passes: int = 2,
    rollout_ckpt: str | None = None,
    rollout_weights: str | None = None,
    capture_logprobs: bool = True,
    api_key: str = "EMPTY",
    request_timeout: float = 900.0,
) -> dict[str, Any]:
    """Sample one on-policy rollout via ``/chat/completions`` preserving exact token IDs & ``old_logp``.

    Pins sampling parameters (``temperature``, ``top_p=1.0``, ``top_k=-1``, ``min_p=0.0``,
    ``repetition_penalty=1.0``) so server defaults cannot silently make ``old_logp`` off-policy.
    Captures:
      - ``prompt_token_ids`` (top-level vLLM field including exact chat template + ``<think>``)
      - ``completion_token_ids`` (``choice["token_ids"]``, including ``</think>`` and EOS)
      - ``old_logp`` (exact per-token logprobs, verified 1:1 against ``completion_token_ids``)
      - ``finish_reason`` (``'stop'`` vs ``'length'``)
      - ``rollout_passes`` / ``rollout_ckpt`` / ``rollout_weights`` (policy provenance)
      - ``text`` (human-readable text strictly for code/math verification — NEVER re-tokenized!)
    """
    url = f"{server.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "top_p": float(top_p),
        "min_p": float(min_p),
        "repetition_penalty": float(repetition_penalty),
        "max_tokens": int(max_tokens),
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    if int(top_k) >= 0:
        payload["top_k"] = int(top_k)
    if capture_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 1
    if effort and effort != "direct":
        payload["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": effort}

    body = _post_json(url, payload, api_key=api_key, timeout=request_timeout)
    choices = body.get("choices") or []
    if not choices:
        raise ValueError("student endpoint returned empty choices")
    choice = choices[0]
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    # Human-readable text ONLY for verification (code/math extraction); never re-tokenized!
    text = f"<think>{reasoning}</think>{content}" if reasoning else content

    prompt_tids = body.get("prompt_token_ids") or choice.get("prompt_token_ids")
    comp_tids = choice.get("token_ids")
    if prompt_tids is not None:
        prompt_tids = [int(t) for t in prompt_tids]
    if comp_tids is not None:
        comp_tids = [int(t) for t in comp_tids]

    lp_items = (choice.get("logprobs") or {}).get("content") or []
    old_lps: list[float] = []
    lp_tids: list[int] = []
    for it in lp_items:
        if isinstance(it, dict) and it.get("logprob") is not None:
            old_lps.append(float(it["logprob"]))
            if it.get("token_id") is not None:
                lp_tids.append(int(it["token_id"]))
            elif it.get("token") is not None:
                lp_tids.append(parse_token_id_str(it["token"]))

    if comp_tids is None and lp_tids:
        comp_tids = lp_tids
    if capture_logprobs and comp_tids is not None:
        if len(old_lps) != len(comp_tids):
            raise ValueError(
                f"rollout old_logp length ({len(old_lps)}) != completion_token_ids length ({len(comp_tids)})"
            )
        if lp_tids and lp_tids != comp_tids:
            raise ValueError("rollout logprobs token_ids do not match choice.token_ids")

    think_end_rel = comp_tids.index(THINK_END_ID) if (comp_tids and THINK_END_ID in comp_tids) else None
    return {
        "text": text,
        "reasoning": reasoning,
        "content": content,
        "prompt_token_ids": prompt_tids,
        "completion_token_ids": comp_tids,
        "old_logp": old_lps,
        "finish_reason": choice.get("finish_reason"),
        "think_end_rel": think_end_rel,
        "rollout_passes": int(rollout_passes),
        "rollout_ckpt": rollout_ckpt,
        "rollout_weights": rollout_weights,
    }


def run_rollout_stage(
    *,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    student_server: str,
    student_model: str,
    k: int = 1,
    workers: int = 8,
    temperature: float = 1.0,
    max_tokens: int = 3072,
    effort: str = "high",
    rollout_passes: int = 2,
    rollout_ckpt: str | None = None,
    rollout_weights: str | None = None,
    timeout: float = 5.0,
    keep_only_verified: bool = False,
    capture_logprobs: bool = True,
    resume: bool = False,
    api_key: str = "EMPTY",
    request_timeout: float = 900.0,
    dry_run: bool = False,
) -> dict[str, int]:
    """Generate exact-token on-policy ``T=2`` rollouts concurrently with ``--resume``."""
    prompts = load_jsonl(input_jsonl)
    if dry_run:
        return {"total_prompts": len(prompts), "written": 0, "verified_pass": 0}

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path = out_path.with_suffix(out_path.suffix + ".seen.txt")
    seen: set[str] = set()
    if resume and seen_path.is_file():
        seen = {line.strip() for line in seen_path.read_text().splitlines() if line.strip()}

    todo = []
    for idx, rec in enumerate(prompts):
        qid = str(rec.get("question_id") or rec.get("id") or f"q_{idx}")
        if qid not in seen:
            todo.append((idx, qid, rec))

    lock = threading.Lock()
    stats = {"total_prompts": len(prompts), "processed": 0, "written": 0, "verified_pass": 0, "errors": 0}
    mode = "a" if resume else "w"
    t0 = time.monotonic()

    with out_path.open(mode, encoding="utf-8") as fh, seen_path.open(mode, encoding="utf-8") as sfh:
        def _work(item: tuple[int, str, dict[str, Any]]) -> None:
            _, qid, rec = item
            prompt_text = _extract_prompt_text(rec)
            try:
                rows_out = []
                passed_n = 0
                for j in range(int(k)):
                    sample = sample_rollout_exact(
                        server=student_server,
                        model=student_model,
                        prompt=prompt_text,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        effort=effort,
                        rollout_passes=rollout_passes,
                        rollout_ckpt=rollout_ckpt,
                        rollout_weights=rollout_weights,
                        capture_logprobs=capture_logprobs,
                        api_key=api_key,
                        request_timeout=request_timeout,
                    )
                    passed, status = _verify_rollout(rec, sample["text"], timeout=timeout)
                    if passed:
                        passed_n += 1
                    if keep_only_verified and not passed:
                        continue
                    row: dict[str, Any] = {
                        "question_id": qid,
                        "rollout_idx": j,
                        "prompt": prompt_text,
                        "completion": sample["text"],
                        "prompt_token_ids": sample["prompt_token_ids"],
                        "completion_token_ids": sample["completion_token_ids"],
                        "finish_reason": sample["finish_reason"],
                        "think_end_rel": sample["think_end_rel"],
                        "rollout_passes": int(sample["rollout_passes"]),
                        "rollout_ckpt": sample["rollout_ckpt"],
                        "rollout_weights": sample["rollout_weights"],
                        "verified_pass": bool(passed),
                        "verify_status": status,
                        "p_pass_t1": rec.get("p_pass_t1"),
                        "language": rec.get("language") or rec.get("lang"),
                        "source": rec.get("source", "opdvr"),
                        "effort": effort,
                    }
                    if sample["old_logp"]:
                        row["old_logp"] = sample["old_logp"]
                    rows_out.append(row)

                with lock:
                    for r in rows_out:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fh.flush()
                    sfh.write(qid + "\n")
                    sfh.flush()
                    stats["processed"] += 1
                    stats["written"] += len(rows_out)
                    stats["verified_pass"] += passed_n
                    if stats["processed"] % 10 == 0:
                        el = time.monotonic() - t0
                        print(
                            f"[rollout] {stats['processed']}/{len(todo)} prompts | written={stats['written']} "
                            f"pass={stats['verified_pass']} err={stats['errors']} ({el/60:.1f}m)",
                            file=sys.stderr,
                            flush=True,
                        )
            except Exception as exc:  # noqa: BLE001
                with lock:
                    stats["errors"] += 1
                    print(f"[rollout] error on {qid}: {exc}", file=sys.stderr, flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            list(ex.map(_work, todo))

    return stats


def _resolve_exact_ids(
    rec: dict[str, Any],
    *,
    server: str,
    model: str,
    api_key: str,
) -> tuple[list[int], int]:
    """Return ``(full_token_ids, loss_start)`` from rollout token IDs (or via ``/tokenize`` for LUFFY text rows)."""
    p_ids = rec.get("prompt_token_ids")
    c_ids = rec.get("completion_token_ids")
    if isinstance(p_ids, list) and isinstance(c_ids, list) and p_ids and c_ids:
        return [int(x) for x in p_ids] + [int(x) for x in c_ids], len(p_ids)
    # Fallback strictly for text-only LUFFY / legacy rows: use server's exact /tokenize chat template
    effort = str(rec.get("effort") or "high")
    p_tok = tokenize_messages(
        server=server,
        model=model,
        messages=[{"role": "user", "content": str(rec["prompt"])}],
        effort=effort,
        api_key=api_key,
    )
    comp = str(rec.get("completion") or "")
    # Strip leading <think> if prompt_token_ids already ends with <think>
    if comp.startswith("<think>"):
        comp = comp[len("<think>"):]
        if comp.startswith("\n"):
            comp = comp[1:]
    c_tok = tokenize_text_no_special(server=server, model=model, text=comp, api_key=api_key)
    return p_tok + c_tok, len(p_tok)


def run_teacher_stage(
    *,
    rollouts_jsonl: str | Path,
    output_dir: str | Path,
    teacher_server: str,
    teacher_model: str,
    top_k: int = 32,
    workers: int = 4,
    max_seq_len: int = 4096,
    min_realized_hit_rate: float = 0.50,
    drop_truncated: bool = True,
    skip_teacher: bool = False,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Score exact-token ``T=2`` rollouts with ``T=3`` teacher top-K logprobs and write trainer-ready shards.

    Uses exact vLLM echo span ``topk[ls : s+1]`` (validated via exact echoed ``token_ids`` and
    ``top_logprobs[0] is None``). Logs realized-in-top-K hit rate as a diagnostic with a catastrophic-shift
    guard floor (default ``0.50`` so valid high-entropy ``T=1.0`` rollouts are not selectively discarded).
    When ``drop_truncated=True`` (default), drops length-truncated or over-length rows instead of silently
    chopping off ``</think>`` and mislabeling them as ``'direct'``.
    """
    if not skip_teacher and int(top_k) > SPARK_TOPK_MAX:
        raise ValueError(f"top_k={top_k} exceeds Spark TileLang limit ({SPARK_TOPK_MAX}); pass --top-k 32")

    rollouts = load_jsonl(rollouts_jsonl)
    if dry_run:
        return {"total_rollouts": len(rollouts), "scored": 0, "top_k": int(top_k)}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    shard_arrays: dict[str, np.ndarray] = {}
    b20_arrays: dict[str, np.ndarray] = {}
    keys_list: list[str] = []
    hit_rates: list[float] = []
    lock = threading.Lock()
    errors = 0
    dropped_truncated = 0

    def _score_one(rec: dict[str, Any]) -> None:
        nonlocal errors, dropped_truncated
        try:
            if drop_truncated and rec.get("finish_reason") == "length":
                with lock:
                    dropped_truncated += 1
                return
            full_ids, ls = _resolve_exact_ids(rec, server=teacher_server, model=teacher_model, api_key=api_key)
            if len(full_ids) > int(max_seq_len):
                if drop_truncated:
                    with lock:
                        dropped_truncated += 1
                    return
                full_ids = full_ids[: int(max_seq_len)]
            s = len(full_ids) - 1
            if ls >= s or s - ls < 8:
                return
            n = s - ls + 1
            tok_ids = np.asarray(full_ids, dtype=np.int32)
            t_idx_span = t_lp_span = None
            hit_rate = None
            if not skip_teacher:
                echo_ids, topk_ids, topk_lps = query_teacher_topk_logprobs(
                    server=teacher_server,
                    model=teacher_model,
                    token_ids=full_ids,
                    top_k=top_k,
                    api_key=api_key,
                )
                # vLLM echo top_logprobs[i] predicts echo_ids[i] -> completion span is [ls : s+1]
                t_idx_span = topk_ids[ls : s + 1]
                t_lp_span = topk_lps[ls : s + 1]
                realized = echo_ids[ls : s + 1]
                hits = np.any(t_idx_span == realized[:, None], axis=1)
                hit_rate = float(np.mean(hits))
                if hit_rate < float(min_realized_hit_rate):
                    raise RuntimeError(
                        f"teacher catastrophic shift detected on {rec.get('question_id')}: "
                        f"realized-in-topk={hit_rate:.3f} < {min_realized_hit_rate:.3f}"
                    )

            rel = np.arange(n, dtype=np.int64)
            comp_slice = full_ids[ls:]
            think_end = (ls + comp_slice.index(THINK_END_ID)) if THINK_END_ID in comp_slice else None
            think_tokens = (think_end - ls) if think_end is not None else 0
            key = _tokens_hex(tok_ids[:-1])
            with lock:
                skey = f"s{len(rows_out)}"
                if not skip_teacher and t_idx_span is not None and t_lp_span is not None:
                    shard_arrays[f"{skey}_topk_ids"] = t_idx_span.astype(np.int32)
                    shard_arrays[f"{skey}_topk_logprobs"] = t_lp_span.astype(np.float16)
                    shard_arrays[f"{skey}_topk_rel"] = rel
                if hit_rate is not None:
                    hit_rates.append(hit_rate)
                if f"row_{key}" not in b20_arrays:  # produce_mxfp4_boundary20.py reads z[f"row_{key}"]
                    b20_arrays[f"row_{key}"] = tok_ids[:-1].astype(np.int64)
                    keys_list.append(key)
                row_rec: dict[str, Any] = {
                    "id": f"{rec.get('question_id', skey)}_{rec.get('rollout_idx', 0)}",
                    "shard_key": skey,
                    "key": key,
                    "kind": "sup",
                    "mode": "think" if think_end is not None else "direct",
                    "source": str(rec.get("source", "opdvr")),
                    "input_ids": [int(x) for x in tok_ids.tolist()],
                    "loss_start": int(ls),
                    "think_end": think_end,
                    "think_tokens": int(think_tokens),
                    "verified_pass": bool(rec.get("verified_pass", True)),
                    "top_k": int(top_k),
                }
                if hit_rate is not None:
                    row_rec["realized_hit_rate"] = round(hit_rate, 4)
                rows_out.append(row_rec)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors += 1
                print(f"[teacher] error: {exc}", file=sys.stderr, flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        list(ex.map(_score_one, rollouts))

    if shard_arrays:
        np.savez_compressed(out / "opdvr_shard_0000.npz", **shard_arrays)
    np.savez(out / "rows_opdvr.npz", **b20_arrays)
    (out / "keys.txt").write_text("\n".join(keys_list) + ("\n" if keys_list else ""), encoding="utf-8")
    with (out / "rows_opdvr.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "total_rollouts": len(rollouts),
        "scored": len(rows_out),
        "dropped_truncated": dropped_truncated,
        "errors": errors,
        "top_k": int(top_k),
        "mean_realized_hit_rate": round(float(np.mean(hit_rates)), 4) if hit_rates else None,
        "min_realized_hit_rate": round(float(np.min(hit_rates)), 4) if hit_rates else None,
    }


def compute_rloo_shrinkage_advantages(
    rewards: Sequence[float],
    r_t1: float,
    *,
    shrinkage_kappa: float = 1.5,
) -> np.ndarray:
    """Compute unbiased leave-one-out shrinkage advantages:
        b_i = (sum_{j != i} r_j + kappa * r_t1) / (G - 1 + kappa),  adv_i = r_i - b_i
    Unlike ``(r - r_t1) - mean(r - r_t1)``, ``r_t1`` does NOT cancel out and genuinely reduces variance
    and rewards all-pass groups on hard prompts where ``T=1`` failed (``r_t1 == 0``)."""
    r = np.asarray(rewards, dtype=np.float64)
    g_n = len(r)
    if g_n == 0:
        return np.zeros((0,), dtype=np.float64)
    if g_n == 1:
        return r - float(r_t1)
    kappa = max(0.0, float(shrinkage_kappa))
    tot = float(np.sum(r))
    b = (tot - r + kappa * float(r_t1)) / float(g_n - 1 + kappa)
    return r - b


def _expand_jsonl_paths(paths: str | Path | Sequence[str | Path] | None) -> list[Path]:
    if paths is None:
        return []
    raw_items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    out: list[Path] = []
    for item in raw_items:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(Path(part))
    return out


def build_rltt_dataset(
    *,
    rollouts_jsonl: str | Path,
    t1_baseline_jsonl: str | Path | Sequence[str | Path] | None,
    luffy_jsonl: str | Path | None = None,
    output_dir: str | Path,
    tokenizer_server: str,
    tokenizer_model: str,
    max_seq_len: int = 8192,
    length_bonus: float = 0.0,
    rloo_shrinkage_kappa: float = 1.5,
    default_rollout_passes: int = 2,
    drop_truncated: bool = True,
    allow_missing_t1: bool = False,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, int]:
    """Compute RLOO-shrinkage counterfactual advantages and pack exact-token RLTT+SAPO shards.

    - Excludes any unverifiable rollout (``verify_status == 'unverifiable'``).
    - Accepts one or multiple ``t1_baseline_jsonl`` files (e.g. hard + easy4of4 + zero0of4) and fails
      loudly if any prompt lacks a ``T=1`` baseline ``p_pass_t1`` (unless ``allow_missing_t1=True``).
    - Never seeds LUFFY demos from text-only ``t1_baseline_jsonl`` rows; requires exact ``prompt_token_ids``
      and ``completion_token_ids`` on every LUFFY demo (prevents whitespace/no-EOS artifact amplification).
    - Preserves ``rollout_passes``, ``rollout_ckpt``, and ``rollout_weights`` in ``rows_rltt.jsonl``.
    - When ``drop_truncated=True`` (default), drops ``finish_reason == 'length'`` or ``len > max_seq_len``.
      When ``drop_truncated=False``, slices ``old_logp`` to match the truncated completion span.
    """
    rollouts = load_jsonl(rollouts_jsonl)
    if dry_run:
        return {"total_rollouts": len(rollouts), "packed": 0}

    t1_map: dict[str, float] = {}
    for bp in _expand_jsonl_paths(t1_baseline_jsonl):
        if not bp.is_file():
            raise FileNotFoundError(f"t1_baseline_jsonl not found: {bp}")
        for rec in load_jsonl(bp):
            qid = str(rec.get("question_id") or rec.get("id") or "")
            if qid and rec.get("p_pass_t1") is not None:
                t1_map[qid] = float(rec["p_pass_t1"])

    luffy_by_qid: dict[str, dict[str, Any]] = {}
    if luffy_jsonl is not None:
        lp = Path(luffy_jsonl)
        if not lp.is_file():
            raise FileNotFoundError(f"luffy_jsonl not found: {lp}")
        for rec in load_jsonl(lp):
            qid = str(rec.get("question_id") or rec.get("id") or "")
            if not qid:
                continue
            p_ids = rec.get("prompt_token_ids")
            c_ids = rec.get("completion_token_ids")
            if not (isinstance(p_ids, list) and p_ids and isinstance(c_ids, list) and c_ids):
                raise ValueError(
                    f"LUFFY demo {qid!r} missing exact prompt_token_ids/completion_token_ids; "
                    f"refusing text re-tokenization (re-mine with mine_luffy_order_stats.py)"
                )
            luffy_by_qid[qid] = rec
    luffy_rows = list(luffy_by_qid.values())

    by_qid: dict[str, list[dict[str, Any]]] = {}
    dropped_unverifiable = 0
    for r in rollouts:
        if r.get("verify_status") == "unverifiable":
            dropped_unverifiable += 1
            continue
        qid = str(r.get("question_id", ""))
        by_qid.setdefault(qid, []).append(r)

    scored_items: list[tuple[dict[str, Any], float, bool]] = []
    lb = max(0.0, float(length_bonus))
    for qid, grp in by_qid.items():
        if qid in t1_map:
            r_t1 = float(t1_map[qid])
        elif grp[0].get("p_pass_t1") is not None:
            r_t1 = float(grp[0]["p_pass_t1"])
        elif allow_missing_t1:
            r_t1 = 0.0
        else:
            raise ValueError(
                f"missing T=1 baseline p_pass_t1 for prompt {qid!r}; pass all baseline JSONL files "
                f"(hard + easy4of4 + zero0of4) via --t1-baseline-jsonl"
            )
        lens = [
            max(1, len(r["completion_token_ids"]) if r.get("completion_token_ids") else len(str(r.get("completion", ""))))
            for r in grp
        ]
        max_len = float(max(lens))
        min_len = float(min(lens))
        all_pass = all(bool(r.get("verified_pass")) for r in grp)
        eff_lb = lb if (not all_pass or (max_len / min_len) >= 1.25) else 0.0
        rewards = [
            (1.0 + eff_lb * (1.0 - float(ln) / max_len)) if r.get("verified_pass") else 0.0
            for r, ln in zip(grp, lens)
        ]
        advs = compute_rloo_shrinkage_advantages(rewards, r_t1, shrinkage_kappa=rloo_shrinkage_kappa)
        if float(np.max(np.abs(advs))) < 1e-6:
            continue
        for r, adv in zip(grp, advs):
            if abs(float(adv)) > 1e-6:
                scored_items.append((r, float(adv), False))

    solved_qids = {qid for qid, grp in by_qid.items() if any(r.get("verified_pass") for r in grp)}
    for lr in luffy_rows:
        qid = str(lr.get("question_id") or lr.get("id") or "")
        if qid in by_qid and qid not in solved_qids:
            if qid in t1_map:
                r_t1 = float(t1_map[qid])
            elif lr.get("p_pass_t1") is not None:
                r_t1 = float(lr["p_pass_t1"])
            elif by_qid[qid][0].get("p_pass_t1") is not None:
                r_t1 = float(by_qid[qid][0]["p_pass_t1"])
            elif allow_missing_t1:
                r_t1 = 0.25
            else:
                raise ValueError(f"missing T=1 baseline p_pass_t1 for LUFFY demo {qid!r}")
            scored_items.append(
                (
                    {
                        "question_id": qid,
                        "rollout_idx": "luffy",
                        "prompt": _extract_prompt_text(lr),
                        "completion": lr.get("completion", ""),
                        "prompt_token_ids": lr["prompt_token_ids"],
                        "completion_token_ids": lr["completion_token_ids"],
                        "finish_reason": lr.get("finish_reason", "stop"),
                        "rollout_passes": int(lr.get("rollout_passes") or default_rollout_passes),
                        "rollout_ckpt": lr.get("rollout_ckpt"),
                        "rollout_weights": lr.get("rollout_weights"),
                        "effort": lr.get("effort", "high"),
                        "verified_pass": True,
                        "source": "luffy_offpolicy",
                    },
                    float(max(0.25, 1.0 - r_t1)),
                    True,
                )
            )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    shard_arrays: dict[str, np.ndarray] = {}
    b20_arrays: dict[str, np.ndarray] = {}
    keys_list: list[str] = []
    dropped_truncated = 0

    for rec, adv, is_off in scored_items:
        if drop_truncated and not is_off and rec.get("finish_reason") == "length":
            dropped_truncated += 1
            continue
        full_ids, ls = _resolve_exact_ids(rec, server=tokenizer_server, model=tokenizer_model, api_key=api_key)
        was_sliced = False
        if len(full_ids) > int(max_seq_len):
            if drop_truncated:
                dropped_truncated += 1
                continue
            full_ids = full_ids[: int(max_seq_len)]
            was_sliced = True
        s = len(full_ids) - 1
        if ls >= s or s - ls < 8:
            continue
        n = s - ls + 1
        tok_ids = np.asarray(full_ids, dtype=np.int32)
        key = _tokens_hex(tok_ids[:-1])
        skey = f"r{len(rows_out)}"
        if rec.get("old_logp") and not is_off:
            olp = list(rec["old_logp"])
            if was_sliced and len(olp) >= n:
                olp = olp[:n]
            if len(olp) != n:
                raise ValueError(
                    f"RLTT old_logp length ({len(olp)}) != completion span ({n}) on {rec.get('question_id')}; "
                    f"refusing silent truncation"
                )
            shard_arrays[f"{skey}_old_logp"] = np.asarray(olp, dtype=np.float32)

        comp_slice = full_ids[ls:]
        think_end = (ls + comp_slice.index(THINK_END_ID)) if THINK_END_ID in comp_slice else None
        think_tokens = (think_end - ls) if think_end is not None else 0

        if f"row_{key}" not in b20_arrays:  # produce_mxfp4_boundary20.py reads z[f"row_{key}"]
            b20_arrays[f"row_{key}"] = tok_ids[:-1].astype(np.int64)
            keys_list.append(key)
        r_passes = int(rec.get("rollout_passes") or default_rollout_passes)
        row_out: dict[str, Any] = {
            "id": f"{rec.get('question_id', skey)}_{rec.get('rollout_idx', 0)}",
            "shard_key": skey,
            "key": key,
            "kind": "sup",
            "mode": "think" if think_end is not None else "direct",
            "source": str(rec.get("source", "rltt")),
            "src_id": str(rec.get("question_id", "")),
            "input_ids": [int(x) for x in tok_ids.tolist()],
            "loss_start": int(ls),
            "think_end": think_end,
            "think_tokens": int(think_tokens),
            "rollout_passes": r_passes,
            "advantage": float(adv),
            "off_policy": bool(is_off),
            "verified_pass": bool(rec.get("verified_pass", False)),
        }
        if rec.get("rollout_ckpt") is not None:
            row_out["rollout_ckpt"] = rec["rollout_ckpt"]
        if rec.get("rollout_weights") is not None:
            row_out["rollout_weights"] = rec["rollout_weights"]
        rows_out.append(row_out)

    np.savez_compressed(out / "rltt_shard_0000.npz", **shard_arrays)
    np.savez(out / "rows_rltt.npz", **b20_arrays)
    (out / "keys.txt").write_text("\n".join(keys_list) + ("\n" if keys_list else ""), encoding="utf-8")
    with (out / "rows_rltt.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "total_rollouts": len(rollouts),
        "packed": len(rows_out),
        "luffy_added": sum(1 for r in rows_out if r["off_policy"]),
        "dropped_truncated": dropped_truncated,
        "dropped_unverifiable": dropped_unverifiable,
    }


def build_sft_dataset(
    *,
    rollouts_jsonl: str | Path,
    output_dir: str | Path,
    max_seq_len: int = 8192,
    per_prompt: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Pack exact-token SFT rows from verified T=1 rollouts (the output of ``--stage rollout``).

    A row is ``prompt_token_ids + completion_token_ids`` as the server sent and returned them, so the template, the
    effort line, the whitespace around the think block and the EOS cannot differ from sampling, and a trace is never
    rebuilt without its reasoning. Writes the layout ``convert_mined_to_loop_rows.py`` writes (``rows.jsonl``,
    ``rows.npz`` with ``row_<id>`` arrays, ``keys.txt``, ``manifest.json``).

    - ``p_pass_t1`` is the pass rate over the prompt's own verifiable samples in this file.
    - A prompt whose samples all passed gives one retention row (``kind="ret"``: KL anchor, no CE).
    - Any other prompt gives up to ``per_prompt`` passing samples as supervised rows, picked at random, never by
      length: preferring short traces is how Round 1 learned to stop thinking early.
    - A passing sample that hit the token cap, has no token ids or is longer than ``max_seq_len`` is dropped and counted.
    """
    by_qid: dict[str, list[dict[str, Any]]] = {}
    for r in load_jsonl(rollouts_jsonl):
        if r.get("verify_status") != "unverifiable":
            by_qid.setdefault(str(r.get("question_id", "")), []).append(r)
    rng = np.random.default_rng(int(seed))
    stats = {"prompts": len(by_qid), "sup": 0, "ret": 0, "prompts_no_pass": 0, "dropped_truncated": 0,
             "dropped_no_ids": 0, "dropped_long": 0}
    rows: list[dict[str, Any]] = []
    for qid in sorted(by_qid):
        grp = by_qid[qid]
        passes = [r for r in grp if r.get("verified_pass")]
        if not passes:
            stats["prompts_no_pass"] += 1
            continue
        kind = "ret" if len(grp) >= 2 and len(passes) == len(grp) else "sup"
        usable = []
        for r in passes:
            p_ids, c_ids = r.get("prompt_token_ids"), r.get("completion_token_ids")
            if r.get("finish_reason") == "length":
                stats["dropped_truncated"] += 1
            elif not (isinstance(p_ids, list) and p_ids and isinstance(c_ids, list) and c_ids):
                stats["dropped_no_ids"] += 1
            elif len(p_ids) + len(c_ids) > int(max_seq_len):
                stats["dropped_long"] += 1
            else:
                usable.append(r)
        take = 1 if kind == "ret" else max(1, int(per_prompt))
        for j in rng.permutation(len(usable))[:take]:
            r = usable[int(j)]
            ls = len(r["prompt_token_ids"])
            ids = [int(x) for x in r["prompt_token_ids"]] + [int(x) for x in r["completion_token_ids"]]
            te = (ls + ids[ls:].index(THINK_END_ID)) if THINK_END_ID in ids[ls:] else None
            rows.append({
                "kind": kind,
                "source": str(r.get("source") or "sft"),
                "src_id": qid,
                "p_pass_t1": len(passes) / len(grp),
                "input_ids": ids,
                "loss_start": ls,
                "mode": "think" if te is not None else "direct",
                "effort": r.get("effort"),
                "think_tokens": (te - ls) if te is not None else 0,
                "think_end": te,
                "rollout_passes": int(r.get("rollout_passes") or 1),
            })
            stats[kind] += 1
    if not stats["sup"]:
        raise ValueError("no supervised rows: no prompt has both a usable pass and a failing sample (mine with --k 4)")

    rows = [rows[int(i)] for i in rng.permutation(len(rows))]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz: dict[str, np.ndarray] = {}
    seen: dict[str, str] = {}
    for i, r in enumerate(rows):
        r["id"] = f"r6x_{i:06d}"
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        r["key"] = seen.setdefault(hx, r["id"])
        if r["key"] == r["id"]:
            npz[f"row_{r['id']}"] = np.asarray(r["input_ids"][:-1], np.int64)
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    np.savez(out / "rows.npz", **npz)
    (out / "keys.txt").write_text("\n".join(k[4:] for k in npz) + "\n", encoding="utf-8")

    lens = np.array([len(r["input_ids"]) - 1 for r in rows])
    last_ids, last_n = np.unique([r["input_ids"][-1] for r in rows], return_counts=True)
    summary = {
        **stats,
        "total_rows": len(rows),
        "unique_entries": len(npz),
        "think_rows": sum(r["mode"] == "think" for r in rows),
        "tokens_total": int(lens.sum()),
        "tokens_median": int(np.median(lens)),
        "tokens_max": int(lens.max()),
        "last_token_ids": {str(int(v)): int(c) for v, c in zip(last_ids, last_n)},  # one id (EOS) when rows are whole
        "max_seq_len": int(max_seq_len),
        "per_prompt": int(per_prompt),
        "seed": int(seed),
        "rollouts_sha256": hashlib.sha256(Path(rollouts_jsonl).read_bytes()).hexdigest(),
        "rows_sha256": hashlib.sha256((out / "rows.jsonl").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def score_opdvr_shards(
    *,
    input_jsonl: str | Path,
    output_dir: str | Path,
    student_server: str,
    student_model: str,
    teacher_server: str,
    teacher_model: str,
    top_k: int = 32,
    temperature: float = 1.0,
    max_tokens: int = 3072,
    effort: str = "high",
    timeout: float = 5.0,
    keep_only_verified: bool = False,
    min_realized_hit_rate: float = 0.50,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, int]:
    """Single-pass convenience wrapper: sample exact-token rollouts, verify, score with teacher, save shards."""
    prompts = load_jsonl(input_jsonl)
    if dry_run:
        return {"total_prompts": len(prompts), "scored": 0, "verified_pass": 0, "top_k": int(top_k)}
    if int(top_k) > SPARK_TOPK_MAX:
        raise ValueError(f"top_k={top_k} exceeds Spark TileLang limit ({SPARK_TOPK_MAX})")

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
        sample = sample_rollout_exact(
            server=student_server,
            model=student_model,
            prompt=prompt_text,
            temperature=temperature,
            max_tokens=max_tokens,
            effort=effort,
            capture_logprobs=False,
            api_key=api_key,
        )
        passed, status = _verify_rollout(rec, sample["text"], timeout=timeout)
        if passed:
            verified_pass += 1
        if keep_only_verified and not passed:
            continue

        full_ids = list(sample["prompt_token_ids"] or []) + list(sample["completion_token_ids"] or [])
        ls = len(sample["prompt_token_ids"] or [])
        tok_ids, topk_ids, topk_lps = query_teacher_topk_logprobs(
            server=teacher_server,
            model=teacher_model,
            token_ids=full_ids,
            top_k=top_k,
            api_key=api_key,
        )
        s = len(tok_ids) - 1
        t_idx_span = topk_ids[ls : s + 1]
        t_lp_span = topk_lps[ls : s + 1]
        hit_rate = float(np.mean(np.any(t_idx_span == tok_ids[ls : s + 1, None], axis=1)))
        if hit_rate < float(min_realized_hit_rate):
            raise RuntimeError(f"teacher alignment failed on {qid}: hit_rate={hit_rate:.3f}")

        key_pfx = f"s{len(meta_rows)}"
        arrays[f"{key_pfx}_token_ids"] = tok_ids
        arrays[f"{key_pfx}_topk_ids"] = t_idx_span
        arrays[f"{key_pfx}_topk_logprobs"] = t_lp_span
        meta_rows.append(
            {
                "shard_key": key_pfx,
                "question_id": qid,
                "prompt": prompt_text,
                "completion": sample["text"],
                "loss_start": ls,
                "verified_pass": bool(passed),
                "verify_status": status,
                "seq_len": int(tok_ids.shape[0]),
                "top_k": int(top_k),
                "realized_hit_rate": round(hit_rate, 4),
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
        description="Spark Stage-1.5 OPDVR & Stage-2 RLTT+SAPO exact-token rollout/teacher scorer."
    )
    p.add_argument("--stage", choices=("both", "rollout", "teacher", "rltt", "sft"), default="both")
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--output-jsonl", type=Path, default=None)
    p.add_argument(
        "--t1-baseline-jsonl",
        action="append",
        default=None,
        help="T=1 baseline JSONL path(s); repeatable or comma-separated (hard + easy4of4 + zero0of4).",
    )
    p.add_argument("--luffy-jsonl", type=Path, default=None, help="Optional mini order-stats LUFFY shortest-winner JSONL.")
    p.add_argument("--student-server", type=str, default="http://127.0.0.1:8888/v1")
    p.add_argument("--student-model", type=str, default="deepseek-v4.1-flash")
    p.add_argument("--teacher-server", type=str, default="http://127.0.0.1:8888/v1")
    p.add_argument("--teacher-model", type=str, default="deepseek-v4.1-flash")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--length-bonus", type=float, default=0.0, help="Pass-gated length bonus in --stage rltt.")
    p.add_argument("--rloo-shrinkage-kappa", type=float, default=1.5, help="RLOO shrinkage toward T=1 baseline.")
    p.add_argument("--rollout-passes", type=int, default=2, help="Loop depth used when generating rollouts.")
    p.add_argument("--rollout-ckpt", type=str, default=None, help="Checkpoint label used when generating rollouts.")
    p.add_argument("--rollout-weights", type=str, default=None, help="Weight variant (raw|ema) used for rollouts.")
    p.add_argument("--keep-truncated", action="store_true", help="Do not drop length-truncated rollouts.")
    p.add_argument("--per-prompt", type=int, default=2, help="Supervised rows per prompt in --stage sft.")
    p.add_argument("--seed", type=int, default=42, help="Row choice and order in --stage sft.")
    p.add_argument("--allow-missing-t1", action="store_true", help="Allow missing T=1 baseline (default: fail).")
    p.add_argument("--skip-teacher", action="store_true", help="Skip Spark echo teacher (use MLX on-the-fly T=3).")
    p.add_argument("--min-realized-hit-rate", type=float, default=0.50)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--effort", type=str, default="high")
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--keep-only-verified", action="store_true")
    p.add_argument("--no-capture-logprobs", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("FIREWORKS_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.stage == "rollout":
        out_j = args.output_jsonl or (args.output_dir / "rollouts_t2.jsonl")
        stats = run_rollout_stage(
            input_jsonl=args.input_jsonl,
            output_jsonl=out_j,
            student_server=args.student_server,
            student_model=args.student_model,
            k=args.k,
            workers=args.workers,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            effort=args.effort,
            rollout_passes=args.rollout_passes,
            rollout_ckpt=args.rollout_ckpt,
            rollout_weights=args.rollout_weights,
            timeout=args.timeout,
            keep_only_verified=args.keep_only_verified,
            capture_logprobs=not args.no_capture_logprobs,
            resume=args.resume,
            api_key=args.api_key,
            request_timeout=args.request_timeout,
            dry_run=args.dry_run,
        )
    elif args.stage == "teacher":
        if args.output_dir is None:
            raise SystemExit("--output-dir is required for --stage teacher")
        stats = run_teacher_stage(
            rollouts_jsonl=args.input_jsonl,
            output_dir=args.output_dir,
            teacher_server=args.teacher_server,
            teacher_model=args.teacher_model,
            top_k=args.top_k,
            workers=args.workers,
            max_seq_len=args.max_seq_len,
            min_realized_hit_rate=args.min_realized_hit_rate,
            drop_truncated=not args.keep_truncated,
            skip_teacher=args.skip_teacher,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    elif args.stage == "rltt":
        if args.output_dir is None:
            raise SystemExit("--output-dir is required for --stage rltt")
        stats = build_rltt_dataset(
            rollouts_jsonl=args.input_jsonl,
            t1_baseline_jsonl=args.t1_baseline_jsonl,
            luffy_jsonl=args.luffy_jsonl,
            output_dir=args.output_dir,
            tokenizer_server=args.teacher_server,
            tokenizer_model=args.teacher_model,
            max_seq_len=args.max_seq_len,
            length_bonus=args.length_bonus,
            rloo_shrinkage_kappa=args.rloo_shrinkage_kappa,
            default_rollout_passes=args.rollout_passes,
            drop_truncated=not args.keep_truncated,
            allow_missing_t1=args.allow_missing_t1,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    elif args.stage == "sft":
        if args.output_dir is None:
            raise SystemExit("--output-dir is required for --stage sft")
        stats = build_sft_dataset(
            rollouts_jsonl=args.input_jsonl,
            output_dir=args.output_dir,
            max_seq_len=args.max_seq_len,
            per_prompt=args.per_prompt,
            seed=args.seed,
        )
    else:
        if args.output_dir is None:
            raise SystemExit("--output-dir is required for --stage both")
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
            min_realized_hit_rate=args.min_realized_hit_rate,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
