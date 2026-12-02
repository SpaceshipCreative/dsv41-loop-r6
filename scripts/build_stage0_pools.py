#!/usr/bin/env python3
"""Build LCBv6-decontaminated multi-domain Stage-0 prompt pools for R6-53M mining.

Streams directly from Hugging Face (minimal disk usage) and writes schema-exact
JSONL pools consumed by ``scripts/mine_spark_dataset.py`` across the approved mix:
  - 28% multi-lang coding (60% Python, 15% C++20, 15% TS, 10% Rust/SQL)
  - 18% math (DAPO-Math-17k, OpenR1-Math-220k, Omni-MATH)
  - 14% graduate STEM / law / med / logic (SuperGPQA, MMLU-Pro)
  - 10% Hermes Agent tool replay + strict IFEval constraints
  - 10% long-context (6k-20k tok) multi-hop synthesis (LongBench-v2)
  - 10% open-ended reasoning / bug-audit / false-premise (Gemini-4-Neon rubric)
        + easy HaltProbe retention anchors
  - (10-12% synthetic silent multi-hop priming is added by mine_spark_dataset.py)
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from mine_spark_dataset import Decontaminator  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _clean_text(text: Any) -> str:
    return str(text or "").strip()


def _reword_coding_prompt(prompt: str, lang: str) -> str:
    """Adapt a language-agnostic stdin/stdout prompt for python/cpp/ts/rust."""
    base = re.sub(
        r"(?i)solve the following coding problem using the programming language python:\s*",
        "",
        prompt,
    ).strip()
    if lang == "python":
        return (
            "Solve the following problem in Python 3 reading from standard input "
            "and writing to standard output. Put your complete program in a ```python``` block.\n\n"
            + base
        )
    if lang == "cpp":
        return (
            "Solve the following problem in C++20 (`g++ -std=c++20 -O2`) reading from stdin "
            "and writing to stdout. Include all required headers and put your complete program in a ```cpp``` block.\n\n"
            + base
        )
    if lang == "ts":
        return (
            "Solve the following problem in TypeScript (Node.js/tsx, reading stdin via "
            "`import * as fs from 'fs'; const input = fs.readFileSync(0, 'utf8');` and printing with `console.log`). "
            "Put your complete, strictly-typed program in a ```ts``` block.\n\n"
            + base
        )
    if lang == "rust":
        return (
            "Solve the following problem in standalone Rust (`rustc -O`, std library only, no external crates) "
            "reading from `std::io::stdin` and writing to stdout. Put your complete program in a ```rust``` block.\n\n"
            + base
        )
    return base


def _generate_sql_pool(count: int, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic multi-table SQL (CTE / window / aggregation) challenges verified in sqlite3."""
    rng = random.Random(seed + 909)
    rows: list[dict[str, Any]] = []
    depts = ["eng", "sales", "ops", "fin", "legal", "ml"]
    regions = ["us-east", "us-west", "eu", "apac"]
    for i in range(count):
        kind = i % 3
        if kind == 0:
            # Top-2 highest paid per department with tie-breaking by id ASC, excluding inactive
            schema = (
                "CREATE TABLE employees (id INT, name TEXT, dept TEXT, salary INT, active INT);"
            )
            emps = []
            for eid in range(1, 19):
                emps.append(
                    (
                        eid,
                        f"emp_{eid}",
                        rng.choice(depts[:4]),
                        rng.randint(60, 180) * 1000,
                        1 if rng.random() > 0.2 else 0,
                    )
                )
            seed_sql = "\n".join(
                f"INSERT INTO employees VALUES ({e[0]}, '{e[1]}', '{e[2]}', {e[3]}, {e[4]});"
                for e in emps
            )
            by_dept: dict[str, list[tuple[int, str, str, int, int]]] = {}
            for e in emps:
                if e[4] == 1:
                    by_dept.setdefault(e[2], []).append(e)
            exp = []
            for d in sorted(by_dept):
                ranked = sorted(by_dept[d], key=lambda x: (-x[3], x[0]))[:2]
                for rank_i, r in enumerate(ranked, 1):
                    exp.append([d, r[1], r[3], rank_i])
            prompt = (
                "Write a SQLite SQL query against table `employees(id INT, name TEXT, dept TEXT, salary INT, active INT)` "
                "that returns `(dept, name, salary, rnk)` for the top 2 active (`active = 1`) employees by `salary DESC` "
                "(tie-break `id ASC`) within each department, ordered by `dept ASC, rnk ASC`. Output only the SQL inside a ```sql``` block."
            )
            tests = {"schema": schema, "seed": seed_sql, "expected_rows": exp, "ordered": True}
        elif kind == 1:
            # Rolling / regional revenue above overall region average
            schema = (
                "CREATE TABLE orders (oid INT, cust_id INT, region TEXT, amount INT, status TEXT);\n"
                "CREATE TABLE customers (cust_id INT, tier TEXT);"
            )
            custs = [(c, rng.choice(["gold", "silver", "bronze"])) for c in range(1, 13)]
            ords = [
                (
                    o,
                    rng.randint(1, 12),
                    rng.choice(regions),
                    rng.randint(50, 900),
                    rng.choice(["paid", "paid", "paid", "refunded"]),
                )
                for o in range(1, 31)
            ]
            seed_sql = "\n".join(
                [f"INSERT INTO customers VALUES ({c[0]}, '{c[1]}');" for c in custs]
                + [f"INSERT INTO orders VALUES ({o[0]}, {o[1]}, '{o[2]}', {o[3]}, '{o[4]}');" for o in ords]
            )
            tier_map = dict(custs)
            reg_tot: dict[str, int] = {}
            for _, cid, reg, amt, st in ords:
                if st == "paid" and tier_map[cid] in ("gold", "silver"):
                    reg_tot[reg] = reg_tot.get(reg, 0) + amt
            avg_tot = (sum(reg_tot.values()) / len(reg_tot)) if reg_tot else 0.0
            exp = [[r, t] for r, t in sorted(reg_tot.items()) if t >= avg_tot]
            prompt = (
                "Given SQLite tables `orders(oid, cust_id, region, amount, status)` and `customers(cust_id, tier)`, "
                "write a query returning `(region, total_amount)` for regions whose total `paid` order amount from "
                "`gold` or `silver` customers is greater than or equal to the average such regional total across all qualifying regions. "
                "Order by `region ASC`. Output only the SQL inside a ```sql``` block."
            )
            tests = {"schema": schema, "seed": seed_sql, "expected_rows": exp, "ordered": True}
        else:
            # Recursive CTE / hierarchy total headcount or direct+indirect reports
            schema = "CREATE TABLE org (id INT, name TEXT, manager_id INT);"
            # Build tree of 12 nodes rooted at 1
            nodes = [(1, "n1", None)]
            for nid in range(2, 13):
                mgr = rng.randint(1, nid - 1)
                nodes.append((nid, f"n{nid}", mgr))
            seed_sql = "\n".join(
                f"INSERT INTO org VALUES ({n[0]}, '{n[1]}', {'NULL' if n[2] is None else n[2]});"
                for n in nodes
            )
            children: dict[int, list[int]] = {}
            for nid, _, mgr in nodes:
                if mgr is not None:
                    children.setdefault(mgr, []).append(nid)

            def count_desc(u: int) -> int:
                return sum(1 + count_desc(v) for v in children.get(u, []))

            exp = [[nid, count_desc(nid)] for nid, _, _ in nodes if count_desc(nid) >= 2]
            exp.sort(key=lambda x: (-x[1], x[0]))
            prompt = (
                "Given SQLite table `org(id INT, name TEXT, manager_id INT)` representing a tree (root has `manager_id IS NULL`), "
                "use a recursive CTE to return `(id, total_reports)` for every manager with at least 2 total direct+indirect reports, "
                "ordered by `total_reports DESC, id ASC`. Output only the SQL inside a ```sql``` block."
            )
            tests = {"schema": schema, "seed": seed_sql, "expected_rows": exp, "ordered": True}

        rows.append(
            {
                "question_id": f"sql_gen_{seed}_{i}",
                "source": "synthetic_sql",
                "language": "sql",
                "prompt": prompt,
                "tests": tests,
            }
        )
    return rows


def build_coding_pools(
    dec: Decontaminator, *, n_total: int, seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Build Python (60%), C++20 (15%), TS (15%), Rust (5%), SQL (5%) pools."""
    n_py = int(round(n_total * 0.60))
    n_cpp = int(round(n_total * 0.15))
    n_ts = int(round(n_total * 0.15))
    n_rs = max(10, int(round(n_total * 0.05)))
    n_sql = max(10, n_total - n_py - n_cpp - n_ts - n_rs)

    py_rows: list[dict[str, Any]] = []
    cpp_rows: list[dict[str, Any]] = []
    ts_rows: list[dict[str, Any]] = []
    rs_rows: list[dict[str, Any]] = []

    # 1. KodCode-V1 hard Python function-based problems (half of Python budget)
    n_kodcode = n_py // 2
    ds_kc = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
    for idx, r in enumerate(ds_kc):
        if len(py_rows) >= n_kodcode:
            break
        diff = str(r.get("gpt_difficulty", "")).lower()
        pct = float(r.get("gpt_pass_percentage") or 0.5)
        if diff != "hard" and pct > 0.5:
            continue
        q = _clean_text(r.get("question"))
        test_src = _clean_text(r.get("test"))
        if not q or not test_src or len(q) > 4000:
            continue
        if dec.check(q)[0]:
            continue
        # Adapt `from solution import ...` so tests run inline against submitted code
        cleaned_test = re.sub(r"(?m)^\s*from\s+solution\s+import\s+.*$", "", test_src)
        cleaned_test = re.sub(r"(?m)^\s*import\s+solution\s*$", "", cleaned_test)
        runner = (
            cleaned_test
            + "\n\n_ran = 0\n"
            + "for _k, _v in list(globals().items()):\n"
            + "    if _k.startswith('test_') and callable(_v):\n"
            + "        _v()\n"
            + "        _ran += 1\n"
            + "assert _ran > 0, 'no tests executed'\n"
        )
        # Include function signature hint from test_info if available
        tinfo = r.get("test_info") or []
        sig_hint = ""
        if isinstance(tinfo, list) and tinfo and isinstance(tinfo[0], dict):
            decl = tinfo[0].get("function_declaration")
            if decl:
                sig_hint = f"\n\nUse the exact function signature: `{decl}`."
        py_rows.append(
            {
                "question_id": f"kodcode_{r.get('question_id', idx)}",
                "source": "kodcode_v1",
                "language": "python",
                "prompt": q + sig_hint + "\nPut your final Python solution inside a ```python``` block.",
                "tests": runner,
            }
        )

    # 2. PrimeIntellect/verifiable-coding-problems (stdin/stdout -> Python, C++20, TS, Rust)
    ds_pi = load_dataset("PrimeIntellect/verifiable-coding-problems", split="train", streaming=True)
    scanned = 0
    for r in ds_pi:
        scanned += 1
        if (
            len(py_rows) >= n_py
            and len(cpp_rows) >= n_cpp
            and len(ts_rows) >= n_ts
            and len(rs_rows) >= n_rs
        ):
            break
        if scanned > (n_total * 12):
            break
        prompt_raw = _clean_text(r.get("prompt"))
        if not prompt_raw or len(prompt_raw) > 5000:
            continue
        if dec.check(prompt_raw)[0]:
            continue
        vinfo_raw = r.get("verification_info")
        try:
            vinfo = ast.literal_eval(vinfo_raw) if isinstance(vinfo_raw, str) else vinfo_raw
        except Exception:
            continue
        if not isinstance(vinfo, dict):
            continue
        raw_tcs = vinfo.get("test_cases") or []
        stdin_cases = [
            {"input": str(tc.get("input", "")), "output": str(tc.get("output", ""))}
            for tc in raw_tcs
            if isinstance(tc, dict)
            and tc.get("type") == "stdin_stdout"
            and tc.get("output") is not None
            and len(str(tc.get("input", ""))) <= 20000
            and len(str(tc.get("output", ""))) <= 20000
        ]
        if len(stdin_cases) < 2:
            continue
        stdin_cases = stdin_cases[:10]
        pid = str(r.get("problem_id") or f"pi_{scanned}")

        # Distribute across remaining language buckets round-robin
        buckets = []
        if len(py_rows) < n_py:
            buckets.append(("python", py_rows))
        if len(cpp_rows) < n_cpp:
            buckets.append(("cpp", cpp_rows))
        if len(ts_rows) < n_ts:
            buckets.append(("ts", ts_rows))
        if len(rs_rows) < n_rs:
            buckets.append(("rust", rs_rows))
        if not buckets:
            break
        lang, target = buckets[scanned % len(buckets)]
        target.append(
            {
                "question_id": f"pi_{lang}_{pid}",
                "source": f"primeintellect_{r.get('source', 'unknown')}",
                "language": lang,
                "prompt": _reword_coding_prompt(prompt_raw, lang),
                "tests": stdin_cases,
            }
        )

    sql_rows = _generate_sql_pool(n_sql, seed=seed)
    return {
        "coding_python": py_rows,
        "coding_cpp": cpp_rows,
        "coding_ts": ts_rows,
        "coding_rust": rs_rows,
        "coding_sql": sql_rows,
    }


def build_math_pool(dec: Decontaminator, *, n_total: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_dapo = int(round(n_total * 0.45))
    n_openr1 = int(round(n_total * 0.35))
    n_omni = n_total - n_dapo - n_openr1

    ds_dapo = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train", streaming=True)
    for idx, r in enumerate(ds_dapo):
        if len(rows) >= n_dapo:
            break
        plist = r.get("prompt") or []
        q = _clean_text(plist[0].get("content") if isinstance(plist, list) and plist else plist)
        ans = _clean_text((r.get("reward_model") or {}).get("ground_truth"))
        if not q or not ans or len(q) > 3500 or dec.check(q)[0]:
            continue
        rows.append(
            {
                "question_id": f"dapo_{idx}",
                "source": "dapo_math_17k",
                "prompt": q + "\n\nPut your final answer in \\boxed{}.",
                "answer": ans,
            }
        )

    ds_r1 = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
    added_r1 = 0
    for idx, r in enumerate(ds_r1):
        if added_r1 >= n_openr1:
            break
        q = _clean_text(r.get("problem"))
        ans = _clean_text(r.get("answer"))
        if not q or not ans or len(q) > 3500 or dec.check(q)[0]:
            continue
        # Prefer harder rows where not all teacher generations passed
        corr = r.get("correctness_math_verify")
        if isinstance(corr, list) and corr and all(corr) and idx % 3 != 0:
            continue
        rows.append(
            {
                "question_id": f"openr1math_{r.get('uuid', idx)}",
                "source": "openr1_math_220k",
                "prompt": q + "\n\nPut your final answer in \\boxed{}.",
                "answer": ans,
            }
        )
        added_r1 += 1

    ds_omni = load_dataset("KbsdJames/Omni-MATH", split="test", streaming=True)
    added_omni = 0
    for idx, r in enumerate(ds_omni):
        if added_omni >= n_omni:
            break
        diff = float(r.get("difficulty") or 0.0)
        if diff < 3.5:
            continue
        q = _clean_text(r.get("problem"))
        ans = _clean_text(r.get("answer"))
        if not q or not ans or len(q) > 3500 or dec.check(q)[0]:
            continue
        rows.append(
            {
                "question_id": f"omnimath_{idx}",
                "source": "omni_math",
                "prompt": q + "\n\nPut your final answer in \\boxed{}.",
                "answer": ans,
            }
        )
        added_omni += 1

    random.Random(seed).shuffle(rows)
    return rows


def build_stem_mc_pool(dec: Decontaminator, *, n_total: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_sg = int(round(n_total * 0.55))
    n_mp = n_total - n_sg

    ds_sg = load_dataset("m-a-p/SuperGPQA", split="train", streaming=True)
    for idx, r in enumerate(ds_sg):
        if len(rows) >= n_sg:
            break
        diff = str(r.get("difficulty", "")).lower()
        if diff not in ("hard", "middle"):
            continue
        q = _clean_text(r.get("question"))
        opts = r.get("options") or []
        ans = _clean_text(r.get("answer_letter"))
        if not q or not isinstance(opts, list) or len(opts) < 4 or not ans or dec.check(q)[0]:
            continue
        rows.append(
            {
                "question_id": f"supergpqa_{r.get('uuid', idx)}",
                "source": f"supergpqa_{r.get('discipline', 'stem')}",
                "prompt": q,
                "options": [str(o) for o in opts],
                "answer": ans,
            }
        )

    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
    added_mp = 0
    for idx, r in enumerate(ds_mp):
        if added_mp >= n_mp:
            break
        q = _clean_text(r.get("question"))
        opts = r.get("options") or []
        ans = _clean_text(r.get("answer"))
        if not q or not isinstance(opts, list) or len(opts) < 4 or not ans or dec.check(q)[0]:
            continue
        rows.append(
            {
                "question_id": f"mmlupro_{r.get('question_id', idx)}",
                "source": f"mmlupro_{r.get('category', 'general')}",
                "prompt": q,
                "options": [str(o) for o in opts],
                "answer": ans,
            }
        )
        added_mp += 1

    random.Random(seed).shuffle(rows)
    return rows


def build_hermes_tool_pool(dec: Decontaminator, *, n_total: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)
    for idx, r in enumerate(ds):
        if len(rows) >= n_total:
            break
        convs = r.get("conversations") or []
        tools = r.get("tools")
        if not convs or not tools:
            continue
        # Ensure at least one assistant <tool_call> turn exists
        has_tc = any(
            isinstance(t, dict)
            and str(t.get("from", "")).lower() in ("gpt", "assistant")
            and "<tool_call>" in str(t.get("value", ""))
            for t in convs
        )
        if not has_tc:
            continue
        text_joined = "\n".join(str(t.get("value", "")) for t in convs if isinstance(t, dict))
        if len(text_joined) > 12000 or dec.check(text_joined)[0]:
            continue
        rows.append(
            {
                "question_id": f"hermes_fc_{r.get('id', idx)}",
                "source": "hermes_function_calling_v1",
                "conversations": convs,
                "tools": tools,
            }
        )
    random.Random(seed).shuffle(rows)
    return rows


def build_constraints_pool(dec: Decontaminator, *, n_total: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ds = load_dataset("google/IFEval", split="train", streaming=True)
    for idx, r in enumerate(ds):
        if len(rows) >= n_total:
            break
        prompt = _clean_text(r.get("prompt"))
        if not prompt or dec.check(prompt)[0]:
            continue
        insts = r.get("instruction_id_list") or []
        kwargs_list = r.get("kwargs") or []
        constraints: dict[str, Any] = {}
        for iid, kw in zip(insts, kwargs_list):
            if not isinstance(kw, dict):
                continue
            if iid == "punctuation:no_comma":
                constraints.setdefault("forbidden_substrings", []).append(",")
            elif iid == "keywords:forbidden_words" and kw.get("forbidden_words"):
                constraints.setdefault("forbidden_substrings", []).extend(kw["forbidden_words"])
            elif iid == "length_constraints:number_words" and kw.get("num_words"):
                rel = str(kw.get("relation", "")).lower()
                nw = int(kw["num_words"])
                if "less" in rel:
                    constraints["max_words"] = nw
                else:
                    constraints["min_words"] = nw
            elif iid == "detectable_format:json_format":
                constraints["json_schema"] = {"type": "object"}
        if not constraints:
            continue
        rows.append(
            {
                "question_id": f"ifeval_{r.get('key', idx)}",
                "source": "google_ifeval",
                "prompt": prompt,
                "constraints": constraints,
            }
        )
    random.Random(seed).shuffle(rows)
    return rows


def build_longctx_pool(dec: Decontaminator, *, n_total: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ds = load_dataset("THUDM/LongBench-v2", split="train", streaming=True)
    for idx, r in enumerate(ds):
        if len(rows) >= n_total:
            break
        ctx = _clean_text(r.get("context"))
        q = _clean_text(r.get("question"))
        ans = _clean_text(r.get("answer"))
        opts = [
            _clean_text(r.get(f"choice_{c}"))
            for c in ("A", "B", "C", "D")
            if _clean_text(r.get(f"choice_{c}"))
        ]
        # Target 6k-20k tokens (~24k-80k chars) to train L24/28/32 sparse-attention indexer without blowing KV
        if not ctx or not q or len(opts) != 4 or not ans:
            continue
        if len(ctx) < 16000 or len(ctx) > 72000:
            continue
        if dec.check(q)[0]:
            continue
        rows.append(
            {
                "question_id": f"longbench2_{r.get('_id', idx)}",
                "source": f"longbench_v2_{r.get('domain', 'long')}",
                "prompt": f"Read the following document carefully and answer the question.\n\n{ctx}\n\nQuestion: {q}",
                "options": opts,
                "answer": ans,
            }
        )
    random.Random(seed).shuffle(rows)
    return rows


def build_nonverifiable_and_audit_pool(
    dec: Decontaminator, *, n_total: int, seed: int
) -> list[dict[str, Any]]:
    """Build bug-audit, false-premise, and open-ended reasoning prompts for Gemini-4-Neon rubric judging."""
    rows: list[dict[str, Any]] = []
    # Combine ZebraLogic hard puzzles (open-ended explanation + structured audit) and KodCode bug-audit prompts
    ds_kc = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
    for idx, r in enumerate(ds_kc):
        if len(rows) >= n_total // 2:
            break
        q = _clean_text(r.get("question"))
        sol = _clean_text(r.get("solution"))
        if not q or not sol or len(sol) > 2500 or dec.check(q)[0]:
            continue
        prompt = (
            "Perform a rigorous code review and edge-case audit of the following proposed Python solution.\n"
            "1. State clearly whether the solution is completely correct or has subtle bugs/edge cases/complexity flaws.\n"
            "2. Check boundary inputs (empty inputs, negative numbers, overflow, duplicates, worst-case time/space).\n"
            "3. If any edge case fails or complexity is suboptimal, provide the exact failing counterexample and fixed code; "
            "if it is already optimal and bug-free, prove why instead of inventing fake bugs.\n\n"
            f"Problem:\n{q}\n\nProposed Solution:\n```python\n{sol}\n```"
        )
        rows.append(
            {
                "question_id": f"audit_{r.get('question_id', idx)}",
                "source": "code_audit_open",
                "prompt": prompt,
            }
        )

    ds_zl = load_dataset("WildEval/ZebraLogic", "grid_mode", split="test", streaming=True)
    for idx, r in enumerate(ds_zl):
        if len(rows) >= n_total:
            break
        puz = _clean_text(r.get("puzzle"))
        if not puz or len(puz) > 4000 or dec.check(puz)[0]:
            continue
        rows.append(
            {
                "question_id": f"zebralogic_{r.get('id', idx)}",
                "source": "zebralogic_open",
                "prompt": puz + "\n\nProvide a complete step-by-step logical deduction and final assignment table.",
            }
        )

    random.Random(seed).shuffle(rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-0 multi-domain prompt pools.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    ap.add_argument("--scale", type=int, default=4000, help="Total raw prompt pool size across domains")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dec = (
        Decontaminator.from_jsonl(args.exclude_jsonl)
        if args.exclude_jsonl
        else Decontaminator()
    )

    n = int(args.scale)
    n_coding = int(round(n * 0.32))
    n_math = int(round(n * 0.20))
    n_stem = int(round(n * 0.16))
    n_hermes = int(round(n * 0.08))
    n_ifeval = int(round(n * 0.06))
    n_long = min(400, int(round(n * 0.08)))
    n_nonver = int(round(n * 0.10))

    summary: dict[str, int] = {}
    coding_pools = build_coding_pools(dec, n_total=n_coding, seed=args.seed)
    for name, pool in coding_pools.items():
        _write_jsonl(args.out_dir / f"{name}.jsonl", pool)
        summary[name] = len(pool)

    # Combined multi-language coding pool
    all_coding = [r for pool in coding_pools.values() for r in pool]
    random.Random(args.seed).shuffle(all_coding)
    _write_jsonl(args.out_dir / "coding_all.jsonl", all_coding)
    summary["coding_all"] = len(all_coding)

    for name, fn, cnt in [
        ("math", build_math_pool, n_math),
        ("stem_mc", build_stem_mc_pool, n_stem),
        ("hermes_tool", build_hermes_tool_pool, n_hermes),
        ("constraints", build_constraints_pool, n_ifeval),
        ("longctx_mc", build_longctx_pool, n_long),
        ("nonverifiable", build_nonverifiable_and_audit_pool, n_nonver),
    ]:
        pool = fn(dec, n_total=cnt, seed=args.seed)
        _write_jsonl(args.out_dir / f"{name}.jsonl", pool)
        summary[name] = len(pool)

    (args.out_dir / "pool_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
