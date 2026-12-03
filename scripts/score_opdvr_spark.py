#!/usr/bin/env python3
"""Spark Stage-1.5 OPDVR & Stage-2 RLTT+SAPO rollout/teacher-scoring pipeline.

Supports four modes:
  - ``both`` (legacy default): single-pass rollout + teacher top-K scoring.
  - ``rollout``: concurrent ``T=2`` student rollouts on Spark with ``--resume``,
    multi-domain coding/math verification, and optional ``old_logp`` capture.
  - ``teacher``: takes verified ``T=2`` rollouts JSONL, queries Spark ``T=3``
    endpoint concurrently with ``echo=True, max_tokens=0, logprobs=top_k``,
    aligns completion-span top-K teacher logprobs, and writes ready-to-train
    ``rows_opdvr.jsonl`` + ``rows_opdvr.npz`` + ``keys.txt`` + ``opdvr_shard_0000.npz``
    for ``produce_mxfp4_boundary20.py`` and ``loop_sft_train.py --stage opdvr``.
  - ``rltt``: generates ``G`` ``T=2`` rollouts per hard prompt (capturing per-token
    ``old_logp``), joins precomputed ``reward_t1_mean`` baselines, computes exact
    group-centered Dr.GRPO counterfactual advantages ``(R_loop - R_t1) - mean_group``,
    optionally mixes in LUFFY off-policy verified winners (``off_policy=True``),
    and writes ``rows_rltt.jsonl`` + ``rows_rltt.npz`` + ``keys.txt`` + ``rltt_shard_0000.npz``
    for ``loop_sft_train.py --stage rltt_sapo``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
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
    verify_math_answer,
)


def _tokens_hex(ids: Sequence[int]) -> str:
    arr = np.asarray(ids, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _post_json(url: str, payload: dict[str, Any], api_key: str, timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _verify_rollout(rec: dict[str, Any], completion: str, timeout: float = 5.0) -> tuple[bool, str]:
    tests = rec.get("tests")
    if tests is None and "public_test_cases" in rec:
        raw_tc = rec["public_test_cases"]
        tests = json.loads(raw_tc) if isinstance(raw_tc, str) else raw_tc
    if tests is not None:
        code = extract_python_code(completion)
        return run_python_tests(code, tests, timeout=timeout)
    gold = rec.get("answer") or rec.get("gold") or rec.get("expected_answer")
    if gold is not None:
        ok = verify_math_answer(completion, str(gold))
        return bool(ok), ("pass" if ok else "wrong_answer")
    return True, "unverified"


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
    body = _post_json(url, payload, api_key=api_key, timeout=request_timeout)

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
        if isinstance(entry, dict):
            items = sorted(entry.items(), key=lambda kv: float(kv[1]), reverse=True)[: int(top_k)]
            for j, (k_str, val) in enumerate(items):
                try:
                    topk_ids[pos, j] = int(k_str)
                except ValueError:
                    topk_ids[pos, j] = abs(hash(k_str)) % (2**31 - 1)
                topk_lps[pos, j] = np.float16(float(val))
        elif isinstance(entry, list):
            items = sorted(entry, key=lambda d: float(d["logprob"]), reverse=True)[: int(top_k)]
            for j, item in enumerate(items):
                topk_ids[pos, j] = int(item["token_id"])
                topk_lps[pos, j] = np.float16(float(item["logprob"]))

    return tok_ids, topk_ids, topk_lps


def query_prompt_len_tokens(
    *,
    server: str,
    model: str,
    prompt: str,
    api_key: str = "EMPTY",
    request_timeout: float = 120.0,
) -> int:
    """Measure exact token count of the prompt prefix via vLLM ``echo=True, max_tokens=0``."""
    url = f"{server.rstrip('/')}/completions"
    body = _post_json(
        url,
        {
            "model": model,
            "prompt": f"{prompt}\n",
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "return_token_ids": True,
        },
        api_key=api_key,
        timeout=request_timeout,
    )
    choices = body.get("choices") or []
    lp = (choices[0].get("logprobs") or {}) if choices else {}
    tids = lp.get("token_ids") or lp.get("tokens") or []
    return max(1, len(tids))


def sample_rollout_with_logprobs(
    *,
    server: str,
    model: str,
    prompt: str,
    temperature: float = 0.6,
    max_tokens: int = 8192,
    effort: str = "high",
    api_key: str = "EMPTY",
    request_timeout: float = 600.0,
) -> tuple[str, list[int], list[float]]:
    """Sample one rollout via ``/chat/completions`` requesting per-token logprobs when supported."""
    url = f"{server.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "logprobs": True,
        "top_logprobs": 1,
        "return_token_ids": True,
    }
    if effort and effort != "direct":
        payload["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": effort}
    body = _post_json(url, payload, api_key=api_key, timeout=request_timeout)
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    text = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
    lp_obj = choice.get("logprobs") or {}
    lp_items = lp_obj.get("content") or []
    tok_ids: list[int] = []
    old_lps: list[float] = []
    for it in lp_items:
        if isinstance(it, dict) and it.get("logprob") is not None:
            old_lps.append(float(it["logprob"]))
            if it.get("token_id") is not None:
                tok_ids.append(int(it["token_id"]))
    return text, tok_ids, old_lps


def run_rollout_stage(
    *,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    student_server: str,
    student_model: str,
    k: int = 1,
    workers: int = 8,
    temperature: float = 0.6,
    max_tokens: int = 8192,
    effort: str = "high",
    timeout: float = 5.0,
    keep_only_verified: bool = False,
    capture_logprobs: bool = False,
    resume: bool = False,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, int]:
    """Generate ``T=2`` rollouts concurrently with ``--resume`` and streaming JSONL output."""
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
                comps: list[tuple[str, list[float]]] = []
                if capture_logprobs:
                    for _ in range(int(k)):
                        txt, _, olp = sample_rollout_with_logprobs(
                            server=student_server,
                            model=student_model,
                            prompt=prompt_text,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            effort=effort,
                            api_key=api_key,
                        )
                        comps.append((txt, olp))
                else:
                    txts = sample_completions_openai(
                        server=student_server,
                        model=student_model,
                        prompt=prompt_text,
                        k=int(k),
                        temperature=temperature,
                        max_tokens=max_tokens,
                        effort=effort,
                        api_key=api_key,
                    )
                    comps = [(t, []) for t in txts]

                rows_out = []
                passed_n = 0
                for j, (comp, olp) in enumerate(comps):
                    passed, status = _verify_rollout(rec, comp, timeout=timeout)
                    if passed:
                        passed_n += 1
                    if keep_only_verified and not passed:
                        continue
                    row = {
                        "question_id": qid,
                        "rollout_idx": j,
                        "prompt": prompt_text,
                        "completion": comp,
                        "verified_pass": bool(passed),
                        "verify_status": status,
                        "p_pass_t1": rec.get("p_pass_t1"),
                        "source": rec.get("source", "opdvr"),
                    }
                    if olp:
                        row["old_logp"] = olp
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


def run_teacher_stage(
    *,
    rollouts_jsonl: str | Path,
    output_dir: str | Path,
    teacher_server: str,
    teacher_model: str,
    top_k: int = 64,
    workers: int = 4,
    max_seq_len: int = 4096,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, int]:
    """Score ``T=2`` rollouts with ``T=3`` teacher top-K logprobs and write trainer-ready shards."""
    rollouts = load_jsonl(rollouts_jsonl)
    if dry_run:
        return {"total_rollouts": len(rollouts), "scored": 0, "top_k": int(top_k)}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    shard_arrays: dict[str, np.ndarray] = {}
    b20_arrays: dict[str, np.ndarray] = {}
    keys_list: list[str] = []
    lock = threading.Lock()
    errors = 0

    def _score_one(rec: dict[str, Any]) -> None:
        nonlocal errors
        try:
            prompt = str(rec["prompt"])
            comp = str(rec["completion"])
            ls = query_prompt_len_tokens(
                server=teacher_server, model=teacher_model, prompt=prompt, api_key=api_key
            )
            tok_ids, topk_ids, topk_lps = query_teacher_topk_logprobs(
                server=teacher_server,
                model=teacher_model,
                prompt=prompt,
                completion=comp,
                top_k=top_k,
                api_key=api_key,
            )
            if len(tok_ids) > int(max_seq_len):
                tok_ids = tok_ids[: int(max_seq_len)]
                topk_ids = topk_ids[: int(max_seq_len)]
                topk_lps = topk_lps[: int(max_seq_len)]
            s = len(tok_ids) - 1
            if ls >= s or s - ls < 8:
                return
            # Completion span predicting tok_ids[ls : s+1] from positions [ls-1 : s]
            n = s - ls + 1
            rel = np.arange(n, dtype=np.int64)
            t_idx_span = topk_ids[ls - 1 : s]
            t_lp_span = topk_lps[ls - 1 : s]
            key = _tokens_hex(tok_ids[:-1])
            with lock:
                skey = f"s{len(rows_out)}"
                shard_arrays[f"{skey}_topk_ids"] = t_idx_span.astype(np.int32)
                shard_arrays[f"{skey}_topk_logprobs"] = t_lp_span.astype(np.float16)
                shard_arrays[f"{skey}_topk_rel"] = rel
                b20_arrays[key] = tok_ids[:-1].astype(np.int32)
                keys_list.append(key)
                rows_out.append(
                    {
                        "id": f"{rec.get('question_id', skey)}_{rec.get('rollout_idx', 0)}",
                        "shard_key": skey,
                        "key": key,
                        "kind": "sup",
                        "source": str(rec.get("source", "opdvr")),
                        "input_ids": [int(x) for x in tok_ids.tolist()],
                        "loss_start": int(ls),
                        "verified_pass": bool(rec.get("verified_pass", True)),
                        "top_k": int(top_k),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors += 1
                print(f"[teacher] error: {exc}", file=sys.stderr, flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        list(ex.map(_score_one, rollouts))

    np.savez_compressed(out / "opdvr_shard_0000.npz", **shard_arrays)
    np.savez(out / "rows_opdvr.npz", **b20_arrays)
    (out / "keys.txt").write_text("\n".join(keys_list) + ("\n" if keys_list else ""), encoding="utf-8")
    with (out / "rows_opdvr.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"total_rollouts": len(rollouts), "scored": len(rows_out), "errors": errors, "top_k": int(top_k)}


def build_rltt_dataset(
    *,
    rollouts_jsonl: str | Path,
    t1_baseline_jsonl: str | Path | None,
    luffy_jsonl: str | Path | None = None,
    output_dir: str | Path,
    tokenizer_server: str,
    tokenizer_model: str,
    max_seq_len: int = 4096,
    length_bonus: float = 0.15,
    api_key: str = "EMPTY",
    dry_run: bool = False,
) -> dict[str, int]:
    """Compute exact group-centered Dr.GRPO counterfactual advantages and pack RLTT+SAPO shards.

    When ``length_bonus > 0``, verified passing rollouts receive a pass-gated conciseness
    bonus ``R = 1.0 + length_bonus * (1 - len/max_len)`` (failing rollouts always get ``0.0``),
    teaching token compression strictly on verified-correct traces.
    """
    rollouts = load_jsonl(rollouts_jsonl)
    if dry_run:
        return {"total_rollouts": len(rollouts), "packed": 0}

    t1_map: dict[str, float] = {}
    luffy_by_qid: dict[str, dict[str, Any]] = {}
    if t1_baseline_jsonl and Path(t1_baseline_jsonl).is_file():
        for rec in load_jsonl(t1_baseline_jsonl):
            qid = str(rec.get("question_id") or rec.get("id") or "")
            if qid and rec.get("p_pass_t1") is not None:
                t1_map[qid] = float(rec["p_pass_t1"])
            if qid and rec.get("completion") and rec.get("pass_count", 0) > 0:
                luffy_by_qid[qid] = rec
    # Prefer certified mini order-stats shortest winners when supplied
    if luffy_jsonl and Path(luffy_jsonl).is_file():
        for rec in load_jsonl(luffy_jsonl):
            qid = str(rec.get("question_id") or rec.get("id") or "")
            if qid and rec.get("completion"):
                luffy_by_qid[qid] = rec
    luffy_rows = list(luffy_by_qid.values())

    # Group rollouts by question_id and compute group-centered Dr.GRPO counterfactual advantage
    by_qid: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        qid = str(r.get("question_id", ""))
        by_qid.setdefault(qid, []).append(r)

    scored_items: list[tuple[dict[str, Any], float, bool]] = []
    lb = max(0.0, float(length_bonus))
    for qid, grp in by_qid.items():
        r_t1 = float(t1_map.get(qid, grp[0].get("p_pass_t1") or 0.0))
        lens = [max(1, len(str(r.get("completion", "")))) for r in grp]
        max_len = float(max(lens))
        min_len = float(min(lens))
        all_pass = all(bool(r.get("verified_pass")) for r in grp)
        # On all-pass groups, only apply length-compression signal if length spread >= 25%
        eff_lb = lb if (not all_pass or (max_len / min_len) >= 1.25) else 0.0
        rewards = []
        for r, ln in zip(grp, lens):
            if r.get("verified_pass"):
                rewards.append(1.0 + eff_lb * (1.0 - float(ln) / max_len))
            else:
                rewards.append(0.0)
        r_eff = np.asarray(rewards, dtype=np.float64) - r_t1
        mu = float(np.mean(r_eff)) if len(r_eff) > 1 else 0.0
        advs = r_eff - mu
        if float(np.max(np.abs(advs))) < 1e-6:
            # Skip zero-variance groups unless we have a LUFFY rescue trace
            continue
        for r, adv in zip(grp, advs):
            if abs(float(adv)) > 1e-6:
                scored_items.append((r, float(adv), False))

    # Mix in LUFFY off-policy verified winners for 0/G groups
    solved_qids = {qid for qid, grp in by_qid.items() if any(r.get("verified_pass") for r in grp)}
    for lr in luffy_rows:
        qid = str(lr.get("question_id") or lr.get("id") or "")
        if qid in by_qid and qid not in solved_qids:
            r_t1 = float(t1_map.get(qid, 0.25))
            scored_items.append(
                (
                    {
                        "question_id": qid,
                        "rollout_idx": "luffy",
                        "prompt": _extract_prompt_text(lr),
                        "completion": lr["completion"],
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

    for rec, adv, is_off in scored_items:
        prompt = str(rec["prompt"])
        comp = str(rec["completion"])
        ls = query_prompt_len_tokens(
            server=tokenizer_server, model=tokenizer_model, prompt=prompt, api_key=api_key
        )
        tok_ids, _, _ = query_teacher_topk_logprobs(
            server=tokenizer_server,
            model=tokenizer_model,
            prompt=prompt,
            completion=comp,
            top_k=1,
            api_key=api_key,
        )
        if len(tok_ids) > int(max_seq_len):
            tok_ids = tok_ids[: int(max_seq_len)]
        s = len(tok_ids) - 1
        if ls >= s or s - ls < 8:
            continue
        n = s - ls + 1
        key = _tokens_hex(tok_ids[:-1])
        skey = f"r{len(rows_out)}"
        if rec.get("old_logp") and len(rec["old_logp"]) >= n:
            shard_arrays[f"{skey}_old_logp"] = np.asarray(rec["old_logp"][:n], dtype=np.float32)
        b20_arrays[key] = tok_ids[:-1].astype(np.int32)
        keys_list.append(key)
        rows_out.append(
            {
                "id": f"{rec.get('question_id', skey)}_{rec.get('rollout_idx', 0)}",
                "shard_key": skey,
                "key": key,
                "kind": "sup",
                "source": str(rec.get("source", "rltt")),
                "input_ids": [int(x) for x in tok_ids.tolist()],
                "loss_start": int(ls),
                "advantage": float(adv),
                "off_policy": bool(is_off),
                "verified_pass": bool(rec.get("verified_pass", False)),
            }
        )

    np.savez_compressed(out / "rltt_shard_0000.npz", **shard_arrays)
    np.savez(out / "rows_rltt.npz", **b20_arrays)
    (out / "keys.txt").write_text("\n".join(keys_list) + ("\n" if keys_list else ""), encoding="utf-8")
    with (out / "rows_rltt.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"total_rollouts": len(rollouts), "packed": len(rows_out), "luffy_added": sum(1 for r in rows_out if r["off_policy"])}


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
        passed, status = _verify_rollout(rec, completion, timeout=timeout)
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
        description="Spark Stage-1.5 OPDVR & Stage-2 RLTT+SAPO rollout/teacher scorer."
    )
    p.add_argument("--stage", choices=("both", "rollout", "teacher", "rltt"), default="both")
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--output-jsonl", type=Path, default=None)
    p.add_argument("--t1-baseline-jsonl", type=Path, default=None)
    p.add_argument("--luffy-jsonl", type=Path, default=None, help="Optional mini order-stats LUFFY shortest-winner JSONL.")
    p.add_argument("--student-server", type=str, default="http://127.0.0.1:8888/v1")
    p.add_argument("--student-model", type=str, default="deepseek-v4.1-flash")
    p.add_argument("--teacher-server", type=str, default="http://127.0.0.1:8888/v1")
    p.add_argument("--teacher-model", type=str, default="deepseek-v4.1-flash")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--length-bonus", type=float, default=0.15, help="Pass-gated length compression bonus in --stage rltt.")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--effort", type=str, default="high")
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--keep-only-verified", action="store_true")
    p.add_argument("--capture-logprobs", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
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
            timeout=args.timeout,
            keep_only_verified=args.keep_only_verified,
            capture_logprobs=args.capture_logprobs,
            resume=args.resume,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    elif args.stage == "teacher":
        stats = run_teacher_stage(
            rollouts_jsonl=args.input_jsonl,
            output_dir=args.output_dir,
            teacher_server=args.teacher_server,
            teacher_model=args.teacher_model,
            top_k=args.top_k,
            workers=args.workers,
            max_seq_len=args.max_seq_len,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    elif args.stage == "rltt":
        stats = build_rltt_dataset(
            rollouts_jsonl=args.input_jsonl,
            t1_baseline_jsonl=args.t1_baseline_jsonl,
            luffy_jsonl=args.luffy_jsonl,
            output_dir=args.output_dir,
            tokenizer_server=args.teacher_server,
            tokenizer_model=args.teacher_model,
            max_seq_len=args.max_seq_len,
            length_bonus=args.length_bonus,
            api_key=args.api_key,
            dry_run=args.dry_run,
        )
    else:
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
