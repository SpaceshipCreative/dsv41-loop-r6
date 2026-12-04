#!/usr/bin/env python3
"""Best-of-N hard-boundary multi-language & multi-domain dataset miner.

Supports:
- Multi-language coding (``--lang python|cpp|ts|rust|sql`` or per-row ``language``)
- Multi-domain verifiers (``--mode coding|math|mc_shuffled|constraints|hermes_tool_replay|non_verifiable``,
  with ``verifiable`` accepted as an alias for ``coding``)
- Dual n-gram decontamination (8-gram Jaccard >= 0.5 and 13-gram exact match)
- Gemini 4 Neon / OpenAI judge integration (REDI first-error-span pinpointing,
  lucky-pass filtering, 0/k conceptual-hint retry with hint dropped on save,
  pairwise rubric & Hermes tool-action selection)
- Pure-CPU synthetic multi-hop variable-tracking & pointer-chasing priming rows.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None  # type: ignore[assignment]
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

DEFAULT_EXCLUDE_JSONL = (
    "/Users/sjordan/Projects/inference/dsv41-loop-eval/"
    "dsv41-loop-friend-eval-kit/bench_data/problems_lcb60_plus.jsonl"
)
DEFAULT_JUDGE_MODEL = "gemini-4-neon"
DEFAULT_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_ANY_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", flags=re.DOTALL)
_JSON_OBJ_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL | re.IGNORECASE
)
_TOOL_RESP_RE = re.compile(
    r"<tool_response>\s*(.*?)\s*</tool_response>", flags=re.DOTALL | re.IGNORECASE
)

_LANG_FENCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "python": re.compile(
        r"```(?:python3?|py)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
    ),
    "cpp": re.compile(
        r"```(?:c\+\+|cpp|cc|cxx)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
    ),
    "ts": re.compile(
        r"```(?:typescript|ts)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
    ),
    "rust": re.compile(
        r"```(?:rust|rs)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
    ),
    "sql": re.compile(
        r"```(?:sqlite3?|sql)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
    ),
}

EFFORT_CHOICES = ("high", "low", "max", "direct")
JUDGE_PROVIDERS = ("gemini", "openai", "none")
LANG_CHOICES = ("python", "cpp", "ts", "rust", "sql")
MINER_MODES = (
    "coding",
    "verifiable",  # backwards-compatible alias for coding
    "math",
    "mc_shuffled",
    "constraints",
    "hermes_tool_replay",
    "non_verifiable",
)


def normalize_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric/underscore word tokens for n-gram decontamination."""
    return _TOKEN_RE.findall(text.lower())


def word_ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    """Return the set of contiguous word ``n``-grams from ``tokens``."""
    if n <= 0 or len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def strip_think_blocks(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks to inspect the visible answer."""
    return _THINK_RE.sub("", text).strip()


def _extract_prompt_text(record: dict[str, Any]) -> str:
    for key in ("prompt", "question", "question_content", "problem", "instruction", "text"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            title = record.get("question_title")
            if isinstance(title, str) and title.strip() and key == "question_content":
                return f"{title}\n{val}"
            return val
    # Fallback for Hermes multi-turn trajectories
    conv = record.get("conversations") or record.get("messages")
    if isinstance(conv, list):
        parts = [
            str(m.get("value") or m.get("content") or "")
            for m in conv
            if isinstance(m, dict)
        ]
        return "\n".join(p for p in parts if p.strip())
    return ""


class Decontaminator:
    """N-gram decontaminator enforcing both 8-gram Jaccard >= 0.5 and 13-gram exact match."""

    def __init__(
        self,
        *,
        jaccard_n: int = 8,
        jaccard_threshold: float = 0.5,
        exact_n: int = 13,
    ) -> None:
        self.jaccard_n = int(jaccard_n)
        self.jaccard_threshold = float(jaccard_threshold)
        self.exact_n = int(exact_n)
        self._ref_exact_ngrams: set[tuple[str, ...]] = set()
        self._ref_jaccard_sets: list[tuple[str, set[tuple[str, ...]]]] = []

    def add_reference(self, ref_id: str, text: str) -> None:
        tokens = normalize_tokens(text)
        if not tokens:
            return
        self._ref_exact_ngrams.update(word_ngrams(tokens, self.exact_n))
        jset = word_ngrams(tokens, self.jaccard_n)
        if jset:
            self._ref_jaccard_sets.append((ref_id, jset))

    @classmethod
    def from_jsonl(
        cls,
        paths: Sequence[str | Path],
        *,
        jaccard_n: int = 8,
        jaccard_threshold: float = 0.5,
        exact_n: int = 13,
    ) -> Decontaminator:
        dec = cls(
            jaccard_n=jaccard_n,
            jaccard_threshold=jaccard_threshold,
            exact_n=exact_n,
        )
        for p in paths:
            path = Path(p)
            if not path.is_file():
                raise FileNotFoundError(f"exclude JSONL not found: {path}")
            with path.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    ref_id = str(rec.get("question_id") or f"{path.name}:{idx}")
                    dec.add_reference(ref_id, _extract_prompt_text(rec))
        return dec

    def check(self, text: str) -> tuple[bool, str]:
        """Return ``(is_contaminated, reason)`` for candidate prompt ``text``."""
        tokens = normalize_tokens(text)
        if not tokens:
            return False, ""

        cand_exact = word_ngrams(tokens, self.exact_n)
        if cand_exact and (cand_exact & self._ref_exact_ngrams):
            return True, f"{self.exact_n}-gram_exact"

        cand_j = word_ngrams(tokens, self.jaccard_n)
        if cand_j:
            for ref_id, ref_j in self._ref_jaccard_sets:
                inter = len(cand_j & ref_j)
                if inter == 0:
                    continue
                union = len(cand_j | ref_j)
                score = inter / float(union)
                if score >= self.jaccard_threshold:
                    return True, f"{self.jaccard_n}-gram_jaccard={score:.3f}({ref_id})"
        return False, ""


# ---------------------------------------------------------------------------
# 1. Multi-Language Code Extraction & Isolated Test Runners
# ---------------------------------------------------------------------------


def extract_code_for_lang(completion: str, lang: str = "python") -> str:
    """Extract the final fenced code block for ``lang`` (stripping ``<think>``)."""
    visible = strip_think_blocks(completion)
    lang_key = str(lang).lower().strip()
    pat = _LANG_FENCE_PATTERNS.get(lang_key)
    if pat is not None:
        matches = pat.findall(visible)
        if matches:
            return matches[-1].strip()
    any_matches = _CODE_BLOCK_ANY_RE.findall(visible)
    if any_matches:
        return any_matches[-1].strip()
    return visible


def extract_python_code(completion: str) -> str:
    """Extract the final Python code block from a completion (stripping ``<think>``)."""
    return extract_code_for_lang(completion, "python")


def build_cpp_compile_cmd(
    src_path: Path | str,
    bin_path: Path | str,
    *,
    compiler: str = "g++",
    sanitize: bool = False,
) -> list[str]:
    """Build C++20 compilation command with optional ASan/UBSan."""
    cmd = [compiler, "-std=c++20", "-O2"]
    if sanitize:
        cmd.append("-fsanitize=address,undefined")
    cmd.extend([str(src_path), "-o", str(bin_path)])
    return cmd


def build_rust_compile_cmd(
    src_path: Path | str,
    bin_path: Path | str,
    *,
    compiler: str = "rustc",
) -> list[str]:
    """Build optimized Rust compilation command."""
    return [compiler, "-O", str(src_path), "-o", str(bin_path)]


def build_ts_commands(
    src_path: Path | str,
    *,
    tsc_bin: str | None = None,
    runner_bin: str | None = None,
) -> tuple[list[str] | None, list[str]]:
    """Build optional ``tsc --noEmit`` type-check command and TS execution command."""
    tsc = tsc_bin if tsc_bin is not None else shutil.which("tsc")
    typecheck_cmd: list[str] | None = None
    if tsc:
        typecheck_cmd = [
            tsc,
            "--noEmit",
            "--target",
            "ES2022",
            "--module",
            "nodenext",
            "--moduleResolution",
            "nodenext",
            "--skipLibCheck",
        ]
        type_roots = os.environ.get("TS_TYPE_ROOTS", "").strip()
        if type_roots:
            typecheck_cmd.extend(["--typeRoots", type_roots, "--types", "node"])
        typecheck_cmd.append(str(src_path))
    if runner_bin is not None:
        runner = runner_bin
    else:
        runner = (
            shutil.which("tsx")
            or shutil.which("ts-node")
            or shutil.which("node")
            or "node"
        )
    run_cmd = [runner, str(src_path)]
    return typecheck_cmd, run_cmd


def _normalize_stdout(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").strip().splitlines())


def _make_sandbox_preexec(
    timeout_s: float,
    *,
    mem_mb: int | None = 2048,
    fsize_mb: int = 64,
):
    """Return a POSIX ``preexec_fn`` enforcing CPU, file-size, core-dump, and address-space caps."""
    if resource is None:
        return None
    cpu_lim = max(2, int(math.ceil(float(timeout_s))) + 2)
    fsize_bytes = int(fsize_mb) * 1024 * 1024
    as_bytes = int(mem_mb) * 1024 * 1024 if mem_mb is not None else None

    def _apply_limits() -> None:
        def _clamp(res_id: int, soft_target: int) -> None:
            try:
                cur_soft, cur_hard = resource.getrlimit(res_id)
                if cur_hard != resource.RLIM_INFINITY:
                    soft = min(soft_target, cur_hard)
                    hard = cur_hard
                else:
                    soft = soft_target
                    hard = soft_target
                resource.setrlimit(res_id, (soft, hard))
            except (ValueError, OSError):
                pass

        _clamp(resource.RLIMIT_CPU, cpu_lim)
        _clamp(resource.RLIMIT_FSIZE, fsize_bytes)
        if hasattr(resource, "RLIMIT_CORE"):
            _clamp(resource.RLIMIT_CORE, 0)
        if as_bytes is not None and sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
            _clamp(resource.RLIMIT_AS, as_bytes)

    return _apply_limits


def _run_stdin_stdout_cases(
    cmd: Sequence[str],
    cases: Sequence[dict[str, Any]],
    *,
    cwd: str,
    env: dict[str, str],
    timeout: float,
    mem_mb: int | None = 2048,
) -> tuple[bool, str]:
    if not cases:
        return False, "no_test_cases"
    preexec = _make_sandbox_preexec(timeout, mem_mb=mem_mb)
    for idx, case in enumerate(cases):
        inp = str(case.get("input", ""))
        exp = _normalize_stdout(str(case.get("output", "")))
        try:
            proc = subprocess.run(
                list(cmd),
                input=inp,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(timeout),
                preexec_fn=preexec,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout_case_{idx}"
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            tail = err.splitlines()[-1] if err else f"exit_{proc.returncode}"
            return False, f"runtime_error_case_{idx}: {tail}"
        got = _normalize_stdout(proc.stdout)
        if got != exp:
            return False, f"wrong_answer_case_{idx}: expected={exp!r} got={got!r}"
    return True, "ok"


def run_python_tests(
    code: str,
    tests: str | list[dict[str, Any]],
    *,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Execute extracted Python ``code`` against ``tests`` in an isolated subprocess."""
    if not code.strip():
        return False, "empty_code"

    env = {"PYTHONUNBUFFERED": "1", "PATH": os.environ.get("PATH", "")}
    with tempfile.TemporaryDirectory(prefix="r6_py_") as tmpdir:
        tmp = Path(tmpdir)
        if isinstance(tests, str):
            script_path = tmp / "solution_test.py"
            script_path.write_text(f"{code}\n\n{tests}\n", encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout),
                    preexec_fn=_make_sandbox_preexec(timeout, mem_mb=2048),
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if proc.returncode == 0:
                return True, "ok"
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (err[-1] if err else f"exit_{proc.returncode}")

        if isinstance(tests, list):
            script_path = tmp / "solution.py"
            script_path.write_text(f"{code}\n", encoding="utf-8")
            return _run_stdin_stdout_cases(
                [sys.executable, "-I", str(script_path)],
                tests,
                cwd=tmpdir,
                env=env,
                timeout=timeout,
            )

    return False, "unsupported_tests_format"


def run_cpp_tests(
    code: str,
    tests: str | list[dict[str, Any]],
    *,
    timeout: float = 5.0,
    sanitize: bool = False,
    compile_timeout: float = 20.0,
) -> tuple[bool, str]:
    """Compile C++20 code with ``g++`` in a temp dir and run tests, returning stderr."""
    if not code.strip():
        return False, "empty_code"
    gpp = shutil.which("g++")
    if not gpp:
        return False, "missing_compiler:g++"

    env = {"PATH": os.environ.get("PATH", "")}
    for key in ("HOME", "TS_TYPE_ROOTS", "NODE_PATH", "TMPDIR"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    with tempfile.TemporaryDirectory(prefix="r6_cpp_") as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / "solution.cpp"
        bin_path = tmp / "solution_bin"
        full_src = f"{code}\n\n{tests}\n" if isinstance(tests, str) else f"{code}\n"
        src_path.write_text(full_src, encoding="utf-8")
        compile_cmd = build_cpp_compile_cmd(
            src_path, bin_path, compiler=gpp, sanitize=sanitize
        )
        try:
            cproc = subprocess.run(
                compile_cmd,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(compile_timeout),
            )
        except subprocess.TimeoutExpired:
            return False, "compile_timeout"
        if cproc.returncode != 0:
            err = (cproc.stderr or cproc.stdout or "").strip()
            return False, f"compile_error: {err}"

        if isinstance(tests, str):
            try:
                rproc = subprocess.run(
                    [str(bin_path)],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout),
                    preexec_fn=_make_sandbox_preexec(timeout, mem_mb=2048),
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if rproc.returncode == 0:
                return True, "ok"
            err = (rproc.stderr or rproc.stdout or "").strip()
            return False, f"runtime_error: {err or f'exit_{rproc.returncode}'}"

        if isinstance(tests, list):
            return _run_stdin_stdout_cases(
                [str(bin_path)], tests, cwd=tmpdir, env=env, timeout=timeout
            )
    return False, "unsupported_tests_format"


def run_rust_tests(
    code: str,
    tests: str | list[dict[str, Any]],
    *,
    timeout: float = 5.0,
    compile_timeout: float = 30.0,
) -> tuple[bool, str]:
    """Compile Rust code with ``rustc -O`` in a temp dir and capture compiler/runtime stderr."""
    if not code.strip():
        return False, "empty_code"
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "missing_compiler:rustc"

    env = {"PATH": os.environ.get("PATH", "")}
    for key in ("HOME", "TS_TYPE_ROOTS", "NODE_PATH", "TMPDIR"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    with tempfile.TemporaryDirectory(prefix="r6_rs_") as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / "solution.rs"
        bin_path = tmp / "solution_bin"
        full_src = f"{code}\n\n{tests}\n" if isinstance(tests, str) else f"{code}\n"
        src_path.write_text(full_src, encoding="utf-8")
        compile_cmd = build_rust_compile_cmd(src_path, bin_path, compiler=rustc)
        try:
            cproc = subprocess.run(
                compile_cmd,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(compile_timeout),
            )
        except subprocess.TimeoutExpired:
            return False, "compile_timeout"
        if cproc.returncode != 0:
            err = (cproc.stderr or cproc.stdout or "").strip()
            return False, f"compile_error: {err}"

        if isinstance(tests, str):
            try:
                rproc = subprocess.run(
                    [str(bin_path)],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout),
                    preexec_fn=_make_sandbox_preexec(timeout, mem_mb=2048),
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if rproc.returncode == 0:
                return True, "ok"
            err = (rproc.stderr or rproc.stdout or "").strip()
            return False, f"runtime_error: {err or f'exit_{rproc.returncode}'}"

        if isinstance(tests, list):
            return _run_stdin_stdout_cases(
                [str(bin_path)], tests, cwd=tmpdir, env=env, timeout=timeout
            )
    return False, "unsupported_tests_format"


def run_ts_tests(
    code: str,
    tests: str | list[dict[str, Any]],
    *,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Type-check TypeScript via ``tsc --noEmit`` (if present) and run via ``tsx``/``ts-node``/``node``."""
    if not code.strip():
        return False, "empty_code"
    runner = shutil.which("tsx") or shutil.which("ts-node") or shutil.which("node")
    if not runner:
        return False, "missing_runtime:node"

    env = {"PATH": os.environ.get("PATH", "")}
    for key in ("HOME", "TS_TYPE_ROOTS", "NODE_PATH", "TMPDIR"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    with tempfile.TemporaryDirectory(prefix="r6_ts_") as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / "solution.ts"
        full_src = f"{code}\n\n{tests}\n" if isinstance(tests, str) else f"{code}\n"
        src_path.write_text(full_src, encoding="utf-8")
        typecheck_cmd, run_cmd = build_ts_commands(src_path, runner_bin=runner)
        if typecheck_cmd is not None:
            try:
                tc = subprocess.run(
                    typecheck_cmd,
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=float(max(timeout, 15.0)),
                )
            except subprocess.TimeoutExpired:
                return False, "typecheck_timeout"
            if tc.returncode != 0:
                err = (tc.stderr or tc.stdout or "").strip()
                return False, f"typecheck_error: {err}"

        if isinstance(tests, str):
            try:
                rproc = subprocess.run(
                    run_cmd,
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout),
                    preexec_fn=_make_sandbox_preexec(timeout, mem_mb=None),
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if rproc.returncode == 0:
                return True, "ok"
            err = (rproc.stderr or rproc.stdout or "").strip()
            return False, f"runtime_error: {err or f'exit_{rproc.returncode}'}"

        if isinstance(tests, list):
            return _run_stdin_stdout_cases(
                run_cmd, tests, cwd=tmpdir, env=env, timeout=timeout, mem_mb=None
            )
    return False, "unsupported_tests_format"


def _normalize_sql_row(row: Sequence[Any]) -> tuple[Any, ...]:
    out: list[Any] = []
    for val in row:
        if isinstance(val, float):
            out.append(round(val, 6))
        else:
            out.append(val)
    return tuple(out)


def run_sql_tests(
    query: str,
    tests: dict[str, Any] | list[dict[str, Any]],
    *,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Execute SQL schema + query + expected rows in isolated in-memory ``sqlite3``."""
    if not query.strip():
        return False, "empty_query"
    cases = [tests] if isinstance(tests, dict) else (tests if isinstance(tests, list) else [])
    if not cases:
        return False, "no_sql_test_cases"

    for idx, case in enumerate(cases):
        conn = sqlite3.connect(":memory:", timeout=float(timeout))
        try:
            schema = str(case.get("schema", "")).strip()
            seed = str(case.get("seed", "")).strip()
            if schema:
                conn.executescript(schema)
            if seed:
                conn.executescript(seed)
            cur = conn.execute(query)
            got_rows = [_normalize_sql_row(r) for r in cur.fetchall()]
            exp_raw = case.get("expected_rows")
            if exp_raw is None:
                return False, f"missing_expected_rows_case_{idx}"
            exp_rows = [_normalize_sql_row(r) for r in exp_raw]
            ordered = bool(case.get("ordered", False))
            if ordered:
                match = got_rows == exp_rows
            else:
                match = sorted(got_rows, key=repr) == sorted(exp_rows, key=repr)
            if not match:
                return (
                    False,
                    f"sql_mismatch_case_{idx}: expected={exp_rows!r} got={got_rows!r}",
                )
        except sqlite3.Error as exc:
            return False, f"sqlite_error_case_{idx}: {exc}"
        finally:
            conn.close()
    return True, "ok"


def run_code_tests(
    code: str,
    tests: Any,
    *,
    lang: str = "python",
    timeout: float = 5.0,
    cpp_sanitize: bool = False,
) -> tuple[bool, str]:
    """Dispatch isolated verification for ``python|cpp|ts|rust|sql``."""
    lk = str(lang).lower().strip()
    if lk == "python":
        return run_python_tests(code, tests, timeout=timeout)
    if lk == "cpp":
        return run_cpp_tests(code, tests, timeout=timeout, sanitize=cpp_sanitize)
    if lk == "rust":
        return run_rust_tests(code, tests, timeout=timeout)
    if lk == "ts":
        return run_ts_tests(code, tests, timeout=timeout)
    if lk == "sql":
        return run_sql_tests(code, tests, timeout=timeout)
    return False, f"unsupported_lang:{lang}"


# ---------------------------------------------------------------------------
# 2. Multi-Domain Verifiers (math, mc_shuffled, constraints, hermes_tool_replay)
# ---------------------------------------------------------------------------


def _extract_last_boxed(text: str) -> str | None:
    """Balanced-brace extraction of the last ``\\boxed{...}`` expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def extract_math_answer(completion: str) -> str:
    """Extract final ``\\boxed{...}`` or answer line after stripping ``<think>``."""
    visible = strip_think_blocks(completion)
    boxed = _extract_last_boxed(visible)
    if boxed is not None:
        return boxed
    m = re.search(
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*(.+)",
        visible,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip().splitlines()[0].strip().rstrip(".")
    lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
    return lines[-1].rstrip(".") if lines else ""


def _normalize_math_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = re.sub(r"\\dfrac\{", r"\\frac{", s)
    s = re.sub(r"\\tfrac\{", r"\\frac{", s)
    # Convert simple \frac{a}{b} -> (a)/(b) for numeric/symbolic evaluation
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        s = s[1:-1]
    return s.rstrip(".")


def _try_parse_numeric(expr: str) -> float | None:
    s = _normalize_math_expr(expr).replace(",", "")
    if not s:
        return None
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass
    # Handle (a)/(b) numeric fraction
    m = re.fullmatch(r"\(?([+-]?\d+(?:\.\d+)?)\)?/\(?([+-]?\d+(?:\.\d+)?)\)?", s)
    if m:
        denom = float(m.group(2))
        if denom != 0.0:
            return float(m.group(1)) / denom
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def verify_math_answer(
    predicted: str, expected: str, *, tol: float = 1e-6
) -> tuple[bool, str]:
    """Verify mathematical equivalence (normalized string, exact numeric, optional sympy)."""
    p_norm = _normalize_math_expr(predicted)
    e_norm = _normalize_math_expr(expected)
    if not p_norm:
        return False, "empty_math_answer"
    if p_norm.lower() == e_norm.lower():
        return True, "exact_match"

    p_num = _try_parse_numeric(p_norm)
    e_num = _try_parse_numeric(e_norm)
    if p_num is not None and e_num is not None:
        if math.isclose(p_num, e_num, rel_tol=tol, abs_tol=tol):
            return True, "numeric_match"
        return False, f"numeric_mismatch: got={p_num} expected={e_num}"

    try:
        import sympy  # type: ignore[import-not-found]
        from sympy.parsing.sympy_parser import (  # type: ignore[import-not-found]
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        tr = standard_transformations + (implicit_multiplication_application,)
        pe = parse_expr(p_norm.replace("^", "**"), transformations=tr)
        ee = parse_expr(e_norm.replace("^", "**"), transformations=tr)
        if sympy.simplify(pe - ee) == 0:
            return True, "sympy_match"
        return False, f"sympy_mismatch: got={p_norm} expected={e_norm}"
    except Exception:
        return False, f"math_mismatch: got={p_norm!r} expected={e_norm!r}"


def build_shuffled_mc_prompts(
    record: dict[str, Any], *, num_perms: int = 3, seed: int = 42
) -> list[tuple[str, str, list[str]]]:
    """Generate ``num_perms`` option-shuffled multiple-choice prompts with mapped answer letters."""
    question = _extract_prompt_text(record)
    raw_opts = record.get("options")
    if isinstance(raw_opts, dict):
        keys_sorted = sorted(raw_opts.keys())
        options = [str(raw_opts[k]) for k in keys_sorted]
    elif isinstance(raw_opts, list):
        options = [str(x) for x in raw_opts]
    else:
        raise ValueError("mc_shuffled record requires 'options' list or dict")

    if len(options) < 2:
        raise ValueError("mc_shuffled requires at least 2 options")

    letters = [chr(ord("A") + i) for i in range(len(options))]
    raw_ans = record.get("answer")
    if isinstance(raw_ans, int):
        correct_idx = raw_ans
    elif isinstance(raw_ans, str) and raw_ans.strip().upper() in letters:
        correct_idx = letters.index(raw_ans.strip().upper())
    elif isinstance(raw_ans, str) and raw_ans in options:
        correct_idx = options.index(raw_ans)
    else:
        raise ValueError(f"cannot resolve mc_shuffled answer {raw_ans!r}")

    rng = random.Random(f"{seed}:{record.get('question_id', '')}")
    base_indices = list(range(len(options)))
    perms: list[list[int]] = [list(base_indices)]
    attempts = 0
    while len(perms) < int(num_perms) and attempts < 50:
        attempts += 1
        cand = list(base_indices)
        rng.shuffle(cand)
        if cand not in perms:
            perms.append(cand)

    out: list[tuple[str, str, list[str]]] = []
    for perm in perms:
        new_pos = perm.index(correct_idx)
        expected_letter = letters[new_pos]
        opt_lines = [f"{letters[i]}. {options[orig]}" for i, orig in enumerate(perm)]
        formatted = (
            f"{question}\n\n"
            + "\n".join(opt_lines)
            + f"\n\nRespond with the final option letter in \\boxed{{X}} (one of {', '.join(letters)})."
        )
        out.append((formatted, expected_letter, letters))
    return out


def extract_mc_choice(completion: str, valid_letters: Sequence[str]) -> str | None:
    """Extract chosen option letter from a multiple-choice completion."""
    valid = {c.upper() for c in valid_letters}
    visible = strip_think_blocks(completion)
    boxed = _extract_last_boxed(visible)
    if boxed is not None:
        m = re.search(r"([A-Za-z])", boxed)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
    m = re.search(
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:)?\s*\(?([A-Za-z])\)?\b",
        visible,
        flags=re.IGNORECASE,
    )
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    tokens = re.findall(r"\b([A-Za-z])\b", visible)
    for tok in reversed(tokens):
        if tok.upper() in valid:
            return tok.upper()
    return None


def verify_mc_shuffled(
    completions_per_perm: Sequence[str],
    expected_letters: Sequence[str],
    valid_letters: Sequence[str],
) -> tuple[bool, str]:
    """Pass ONLY when the model picks the semantically right option across every permutation."""
    if len(completions_per_perm) != len(expected_letters) or not expected_letters:
        return False, "invalid_mc_perm_count"
    chosen: list[str | None] = []
    for idx, (comp, exp) in enumerate(zip(completions_per_perm, expected_letters)):
        got = extract_mc_choice(comp, valid_letters)
        chosen.append(got)
        if got != exp.upper():
            return (
                False,
                f"mc_perm_{idx}_mismatch: expected={exp.upper()} got={got} all={chosen}",
            )
    return True, "ok"


def _extract_json_value(text: str) -> Any:
    cleaned = strip_think_blocks(text)
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced[-1].strip(), cleaned] if fenced else [cleaned]
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    m = _JSON_OBJ_RE.search(cleaned)
    if m:
        return json.loads(m.group(0))
    raise ValueError("no_valid_json_found")


def _validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Deterministic zero-dependency JSON Schema validator."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type is not None:
        types = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        ok_type = False
        for t in types:
            if t == "object" and isinstance(value, dict):
                ok_type = True
            elif t == "array" and isinstance(value, list):
                ok_type = True
            elif t == "string" and isinstance(value, str):
                ok_type = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                ok_type = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                ok_type = True
            elif t == "boolean" and isinstance(value, bool):
                ok_type = True
            elif t == "null" and value is None:
                ok_type = True
        if not ok_type:
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: len {len(value)} < minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(str(schema["pattern"]), value):
            errors.append(f"{path}: failed pattern {schema['pattern']!r}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: len {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path}: len {len(value)} > maxItems {schema['maxItems']}")
        if isinstance(schema.get("items"), dict):
            for idx, elem in enumerate(value):
                errors.extend(_validate_json_schema(elem, schema["items"], f"{path}[{idx}]"))

    if isinstance(value, dict):
        for req_key in schema.get("required", []):
            if req_key not in value:
                errors.append(f"{path}: missing required key {req_key!r}")
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            if extra:
                errors.append(f"{path}: unexpected keys {sorted(extra)}")
        for k, sub_schema in props.items():
            if k in value and isinstance(sub_schema, dict):
                errors.extend(_validate_json_schema(value[k], sub_schema, f"{path}.{k}"))
    return errors


def verify_constraints(
    completion: str, constraints: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Deterministic multi-constraint checker for IFEval-hard / structured outputs.

    Supported keys in ``constraints``:
    - ``max_words`` (int)
    - ``min_words`` (int)
    - ``required_keys`` (list[str])
    - ``json_schema`` (dict)
    - ``forbidden_substrings`` (list[str])
    - ``regex_match`` (str | list[str])
    """
    visible = strip_think_blocks(completion)
    words = visible.split()
    failures: list[str] = []

    if "max_words" in constraints and len(words) > int(constraints["max_words"]):
        failures.append(f"max_words: {len(words)} > {constraints['max_words']}")
    if "min_words" in constraints and len(words) < int(constraints["min_words"]):
        failures.append(f"min_words: {len(words)} < {constraints['min_words']}")

    if "forbidden_substrings" in constraints:
        case_sensitive = bool(constraints.get("case_sensitive", False))
        haystack = visible if case_sensitive else visible.lower()
        for sub in constraints["forbidden_substrings"]:
            needle = str(sub) if case_sensitive else str(sub).lower()
            if needle in haystack:
                failures.append(f"forbidden_substring:{sub!r}")

    if "regex_match" in constraints:
        raw_pats = constraints["regex_match"]
        pats = [raw_pats] if isinstance(raw_pats, str) else list(raw_pats)
        for pat in pats:
            if not re.search(str(pat), visible, flags=re.MULTILINE):
                failures.append(f"regex_mismatch:{pat!r}")

    needs_json = ("required_keys" in constraints) or ("json_schema" in constraints)
    if needs_json:
        try:
            parsed = _extract_json_value(visible)
        except Exception as exc:
            failures.append(f"invalid_json:{exc}")
            parsed = None
        if parsed is not None:
            if "required_keys" in constraints:
                if not isinstance(parsed, dict):
                    failures.append("required_keys: json_root_not_object")
                else:
                    for rk in constraints["required_keys"]:
                        if rk not in parsed:
                            failures.append(f"missing_required_key:{rk!r}")
            if "json_schema" in constraints:
                failures.extend(
                    _validate_json_schema(parsed, constraints["json_schema"])
                )

    return (len(failures) == 0), failures


# ---------------------------------------------------------------------------
# 3. Hermes Multi-Turn Tool Replay Converter & Schema Validator
# ---------------------------------------------------------------------------


def _parse_tools_spec(raw_tools: Any) -> list[dict[str, Any]]:
    if not raw_tools:
        return []
    if isinstance(raw_tools, str):
        raw_tools = json.loads(raw_tools)
    out: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            out.append(item)
        elif "name" in item:
            out.append({"type": "function", "function": item})
    return out


def convert_hermes_to_openai_messages(
    record: dict[str, Any], *, target_turn: int | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    """Convert a Hermes/OpenThoughts-Agent trajectory into OpenAI/DeepSeek-V4.1 tool messages.

    Returns ``(messages_prefix, tools, reference_target_message)`` truncated right
    before ``target_turn`` (defaults to the last assistant turn containing a tool call).
    """
    tools = _parse_tools_spec(record.get("tools"))
    raw_turns = record.get("conversations") or record.get("messages") or []
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError("hermes_tool_replay record missing conversations/messages")

    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "tool": "tool",
        "function": "tool",
    }

    converted: list[dict[str, Any]] = []
    pending_call_ids: list[tuple[str, str]] = []
    call_counter = 0

    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        raw_role = str(turn.get("from") or turn.get("role") or "user").lower()
        role = role_map.get(raw_role, "user")
        text = str(turn.get("value") if "value" in turn else turn.get("content") or "")

        if role == "assistant":
            tc_matches = _TOOL_CALL_RE.findall(text)
            existing_tc = turn.get("tool_calls")
            if tc_matches:
                visible_content = _TOOL_CALL_RE.sub("", text).strip()
                tool_calls: list[dict[str, Any]] = []
                for raw_tc in tc_matches:
                    call_counter += 1
                    cid = f"call_{call_counter}"
                    obj = json.loads(raw_tc)
                    fn_name = str(obj["name"])
                    args = obj.get("arguments", {})
                    args_str = args if isinstance(args, str) else json.dumps(args)
                    tool_calls.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": fn_name, "arguments": args_str},
                        }
                    )
                    pending_call_ids.append((cid, fn_name))
                converted.append(
                    {
                        "role": "assistant",
                        "content": visible_content or None,
                        "tool_calls": tool_calls,
                    }
                )
            elif existing_tc:
                for tc in existing_tc:
                    cid = str(tc.get("id") or f"call_{call_counter + 1}")
                    call_counter += 1
                    fn_name = str((tc.get("function") or {}).get("name", ""))
                    pending_call_ids.append((cid, fn_name))
                converted.append(
                    {
                        "role": "assistant",
                        "content": text or None,
                        "tool_calls": existing_tc,
                    }
                )
            else:
                converted.append({"role": "assistant", "content": text})
        elif role == "tool" or _TOOL_RESP_RE.search(text):
            resp_matches = _TOOL_RESP_RE.findall(text)
            payloads = resp_matches if resp_matches else [text]
            for pl in payloads:
                if pending_call_ids:
                    cid, fn_name = pending_call_ids.pop(0)
                else:
                    call_counter += 1
                    cid, fn_name = f"call_{call_counter}", str(turn.get("name", ""))
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": fn_name,
                        "content": pl.strip(),
                    }
                )
        else:
            converted.append({"role": role, "content": text})

    if target_turn is None:
        # Default: cut right before the last assistant tool-call turn (or last assistant turn)
        assistant_tool_idxs = [
            i
            for i, m in enumerate(converted)
            if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        if assistant_tool_idxs:
            cut = assistant_tool_idxs[-1]
        else:
            assistant_idxs = [
                i for i, m in enumerate(converted) if m.get("role") == "assistant"
            ]
            cut = assistant_idxs[-1] if assistant_idxs else len(converted)
    else:
        cut = max(0, min(int(target_turn), len(converted)))

    ref_msg = converted[cut] if cut < len(converted) else None
    return converted[:cut], tools, ref_msg


def extract_tool_call(candidate: str | dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Extract a structured tool call ``{name, arguments}`` from native msg or ``<tool_call>``."""
    if isinstance(candidate, dict):
        tcs = candidate.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            fn = tcs[0].get("function") or {}
            name = fn.get("name")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as exc:
                return None, f"invalid_arguments_json:{exc}"
            return {"name": name, "arguments": args}, "ok"
        text = str(candidate.get("content") or "")
    else:
        text = str(candidate)

    visible = strip_think_blocks(text)
    matches = _TOOL_CALL_RE.findall(visible)
    raw_blob = matches[-1] if matches else visible
    try:
        obj = _parse_json_object(raw_blob)
    except Exception as exc:
        return None, f"missing_or_invalid_tool_call_json:{exc}"

    name = obj.get("name")
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            return None, f"invalid_arguments_json:{exc}"
    return {"name": name, "arguments": args}, "ok"


def validate_tool_call_schema(
    tool_call: dict[str, Any] | None,
    tools: Sequence[dict[str, Any]],
) -> tuple[bool, str]:
    """Validate strict tool name + JSON Schema parameter compliance."""
    if tool_call is None:
        return False, "no_tool_call"
    name = tool_call.get("name")
    args = tool_call.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return False, "missing_tool_name"

    tool_map: dict[str, dict[str, Any]] = {}
    for item in tools:
        fn = item.get("function") if item.get("type") == "function" else item
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            tool_map[fn["name"]] = fn

    if name not in tool_map:
        return False, f"unknown_tool:{name}"
    if not isinstance(args, dict):
        return False, f"arguments_not_object:{type(args).__name__}"

    params_schema = tool_map[name].get("parameters") or {}
    if isinstance(params_schema, dict) and params_schema:
        errs = _validate_json_schema(args, params_schema, path=f"{name}.arguments")
        if errs:
            return False, "; ".join(errs)
    return True, "ok"


# ---------------------------------------------------------------------------
# 4. Judge Client (Gemini 4 Neon / OpenAI-compatible)
# ---------------------------------------------------------------------------


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJ_RE.search(text)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"response did not contain a valid JSON object: {text[:200]!r}")


class JudgeClient:
    """Gemini 4 Neon / OpenAI-compatible judge client (keys read strictly from env)."""

    def __init__(
        self,
        *,
        provider: str = "gemini",
        model: str = DEFAULT_JUDGE_MODEL,
        api_base: str | None = None,
        timeout: float = 60.0,
        reasoning_effort: str = "",
        max_retries: int = 3,
    ) -> None:
        self.provider = str(provider).lower().strip()
        if self.provider not in JUDGE_PROVIDERS:
            raise ValueError(f"unsupported judge provider {provider!r}")
        self.model = str(model)
        self.timeout = float(timeout)
        self.reasoning_effort = str(reasoning_effort or "").strip().lower()
        self.max_retries = max(0, int(max_retries))
        if self.provider == "gemini":
            self.api_base = (
                api_base or os.environ.get("GEMINI_API_BASE") or DEFAULT_GEMINI_BASE
            ).rstrip("/")
            self.api_key = os.environ.get("GEMINI_API_KEY", "")
        elif self.provider == "openai":
            self.api_base = (
                api_base
                or os.environ.get("OPENAI_API_BASE")
                or "https://api.openai.com/v1"
            ).rstrip("/")
            self.api_key = os.environ.get("OPENAI_API_KEY", "")
        else:
            self.api_base = ""
            self.api_key = ""

    def _build_request(self, system_prompt: str, user_prompt: str) -> urllib.request.Request:
        if self.provider == "gemini":
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY environment variable is required")
            url = (
                f"{self.api_base}/models/{self.model}:generateContent"
                f"?key={self.api_key}"
            )
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            return urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        if self.provider == "openai":
            if not self.api_key:
                raise RuntimeError("OPENAI_API_KEY environment variable is required")
            url = f"{self.api_base}/chat/completions"
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.reasoning_effort:
                payload["reasoning"] = {"effort": self.reasoning_effort}
            return urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
        raise RuntimeError("JudgeClient called with provider='none'")

    def _extract_response_text(self, body: dict[str, Any]) -> str:
        if self.provider == "gemini":
            candidates = body.get("candidates") or []
            if not candidates:
                raise ValueError("empty Gemini candidates")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            return "".join(str(p.get("text", "")) for p in parts)
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("empty OpenAI choices")
        return str((choices[0].get("message") or {}).get("content", ""))

    def query_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = self._build_request(system_prompt, user_prompt)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text = self._extract_response_text(body)
                return _parse_json_object(text)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.0 * (2**attempt), 15.0))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (2**attempt), 10.0))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def pinpoint_first_error_span(
        self,
        *,
        problem: str,
        passing_trace: str,
        failing_trace: str,
        test_stderr: str,
    ) -> dict[str, Any]:
        """Locate the first logical error span in ``failing_trace`` for REDI masking."""
        sys_p = (
            "You pinpoint the exact first logical/code error span in a failing trace. "
            "Respond strictly as JSON with keys: char_start (int), char_end (int), "
            "excerpt (str), reason (str)."
        )
        # Keep failing_trace tail window if overly long while preserving exact offsets
        n = len(failing_trace)
        max_fail_chars = 6000
        offset = max(0, n - max_fail_chars)
        fail_view = failing_trace[offset:]
        prob_view = problem[:2500]
        pass_view = passing_trace[:3500]
        usr_p = (
            f"Problem:\n{prob_view}\n\n"
            f"Reference passing trace:\n{pass_view}\n\n"
            f"Failing trace (len={len(fail_view)}):\n{fail_view}\n\n"
            f"Test stderr:\n{test_stderr[:1000]}\n"
        )
        raw = self.query_json(sys_p, usr_p)
        start = max(0, min(int(raw.get("char_start", 0)) + offset, n))
        end = max(start, min(int(raw.get("char_end", len(fail_view))) + offset, n))
        excerpt = str(raw.get("excerpt", ""))
        if excerpt and excerpt in failing_trace:
            start = failing_trace.index(excerpt)
            end = start + len(excerpt)
        elif excerpt and (start == end) and excerpt in failing_trace:
            start = failing_trace.index(excerpt)
            end = start + len(excerpt)
        return {
            "char_start": start,
            "char_end": end,
            "excerpt": excerpt or failing_trace[start:end],
            "reason": str(raw.get("reason", "")),
        }

    def check_lucky_pass(
        self, *, problem: str, passing_trace: str, code: str
    ) -> dict[str, Any]:
        """Detect hardcoded/fluky false-positive passing solutions."""
        sys_p = (
            "Detect whether a passing solution is a false-positive lucky pass "
            "(hardcoding outputs, ignoring edge cases, accidental bug cancellation). "
            "Respond strictly as JSON: {\"is_lucky_pass\": bool, \"reason\": str}."
        )
        usr_p = f"Problem:\n{problem}\n\nTrace:\n{passing_trace}\n\nCode:\n{code}\n"
        raw = self.query_json(sys_p, usr_p)
        return {
            "is_lucky_pass": bool(raw.get("is_lucky_pass", False)),
            "reason": str(raw.get("reason", "")),
        }

    def generate_conceptual_hint(
        self, *, problem: str, failing_trace: str, test_stderr: str
    ) -> str:
        """Return a 1-2 sentence conceptual hint for retrying 0/k hard prompts."""
        sys_p = (
            "Provide a 1-2 sentence high-level conceptual hint (NO code, NO exact formula) "
            "to unblock the solver. Respond strictly as JSON: {\"hint\": str}."
        )
        usr_p = (
            f"Problem:\n{problem}\n\nFailing attempt:\n{failing_trace}\n\n"
            f"Test stderr:\n{test_stderr}\n"
        )
        raw = self.query_json(sys_p, usr_p)
        return str(raw.get("hint", "")).strip()

    def score_non_verifiable_pair(
        self, *, problem: str, trace_a: str, trace_b: str
    ) -> dict[str, Any]:
        """Pairwise rubric scoring for non-verifiable reasoning prompts."""
        sys_p = (
            "Evaluate responses A and B for correctness, clarity, and conciseness. "
            "Respond strictly as JSON: {\"winner\": \"A\"|\"B\"|\"tie\", "
            "\"score_a\": float, \"score_b\": float, \"critique\": str}."
        )
        usr_p = f"Prompt:\n{problem}\n\nResponse A:\n{trace_a}\n\nResponse B:\n{trace_b}\n"
        raw = self.query_json(sys_p, usr_p)
        winner = str(raw.get("winner", "tie")).strip().upper()
        if winner not in ("A", "B", "TIE"):
            winner = "TIE"
        return {
            "winner": "tie" if winner == "TIE" else winner,
            "score_a": float(raw.get("score_a", 0.0)),
            "score_b": float(raw.get("score_b", 0.0)),
            "critique": str(raw.get("critique", "")),
        }

    def select_tool_action_pair(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        candidates: Sequence[str],
    ) -> dict[str, Any]:
        """Select ``(best_idx, bad_idx)`` among schema-valid tool actions + critique."""
        sys_p = (
            "You judge next-turn tool-calling actions in an agent trajectory. "
            "Pick the best action index and a clearly worse action index. "
            "Respond strictly as JSON: {\"best_idx\": int, \"bad_idx\": int, \"reason\": str}."
        )
        numbered = "\n\n".join(f"[{i}]\n{c}" for i, c in enumerate(candidates))
        usr_p = (
            f"Tools:\n{json.dumps(list(tools))}\n\n"
            f"History:\n{json.dumps(list(messages))}\n\n"
            f"Candidate actions:\n{numbered}\n"
        )
        raw = self.query_json(sys_p, usr_p)
        n = len(candidates)
        best_i = max(0, min(int(raw.get("best_idx", 0)), n - 1))
        bad_i = max(0, min(int(raw.get("bad_idx", n - 1)), n - 1))
        return {
            "best_idx": best_i,
            "bad_idx": bad_i,
            "reason": str(raw.get("reason", "")),
        }


# ---------------------------------------------------------------------------
# 5. Pure-CPU Synthetic Multi-Hop Priming Generator
# ---------------------------------------------------------------------------


def generate_synthetic_multihop_rows(
    count: int, *, seed: int = 42
) -> list[dict[str, Any]]:
    """Pure-CPU generator for silent variable-tracking & pointer-chasing priming rows."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        if idx % 2 == 0:
            n_vars = 5
            names = [f"v{i}" for i in range(n_vars)]
            vals = {k: rng.randint(1, 20) for k in names}
            init_lines = [f"{k} = {vals[k]}" for k in names]
            ops: list[str] = []
            state = dict(vals)
            hops = rng.randint(6, 10)
            for _ in range(hops):
                dst, s1, s2 = rng.sample(names, 3)
                op_kind = rng.choice(("add", "sub", "xor"))
                if op_kind == "add":
                    state[dst] = (state[s1] + state[s2]) % 97
                    ops.append(f"{dst} = ({s1} + {s2}) % 97")
                elif op_kind == "sub":
                    state[dst] = (state[s1] - state[s2]) % 97
                    ops.append(f"{dst} = ({s1} - {s2}) % 97")
                else:
                    state[dst] = (state[s1] ^ state[s2]) % 97
                    ops.append(f"{dst} = ({s1} ^ {s2}) % 97")
            query_var = rng.choice(names)
            ans = state[query_var]
            prompt = (
                "Compute the final value of variable "
                f"`{query_var}` after executing these statements in order, and return it "
                "from `solve()`:\n"
                + "\n".join(init_lines + ops)
            )
            code = f"def solve():\n    return {ans}"
            completion = f"```python\n{code}\n```"
            tests = f"assert solve() == {ans}"
            rows.append(
                {
                    "question_id": f"synth_vartrack_{seed}_{idx}",
                    "source": "synthetic_multihop_vartrack",
                    "language": "python",
                    "prompt": prompt,
                    "completion": completion,
                    "code": code,
                    "tests": tests,
                    "answer": ans,
                    "hops": hops,
                    "p_pass_t1": 0.5,
                    "passing_traces": [completion],
                    "failing_traces": [],
                }
            )
        else:
            n_nodes = rng.randint(8, 14)
            perm = list(range(n_nodes))
            rng.shuffle(perm)
            start = rng.randint(0, n_nodes - 1)
            steps = rng.randint(5, 9)
            cur = start
            for _ in range(steps):
                cur = perm[cur]
            ans = cur
            prompt = (
                f"Given pointer array `nxt = {perm}`, start at index `i = {start}` and "
                f"follow `i = nxt[i]` exactly {steps} times. Write `solve()` returning "
                "the final index."
            )
            code = f"def solve():\n    return {ans}"
            completion = f"```python\n{code}\n```"
            tests = f"assert solve() == {ans}"
            rows.append(
                {
                    "question_id": f"synth_ptrchase_{seed}_{idx}",
                    "source": "synthetic_multihop_ptrchase",
                    "language": "python",
                    "prompt": prompt,
                    "completion": completion,
                    "code": code,
                    "tests": tests,
                    "answer": ans,
                    "hops": steps,
                    "p_pass_t1": 0.5,
                    "passing_traces": [completion],
                    "failing_traces": [],
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 6. OpenAI-Compatible Sampling & Domain Outcome Selection
# ---------------------------------------------------------------------------


def _build_messages(
    prompt: str,
    effort: str,
    *,
    lang: str = "python",
    hint: str | None = None,
    raw_user_prompt: bool = False,
) -> list[dict[str, str]]:
    user_content = prompt if not hint else f"{prompt}\n\nConceptual hint: {hint}"
    if raw_user_prompt:
        return [{"role": "user", "content": user_content}]
    if effort == "direct":
        sys_msg = (
            f"Solve the problem directly and concisely. When writing code, output "
            f"the final solution inside a ```{lang}``` code block."
        )
    else:
        sys_msg = (
            "You are an expert problem solver. Think carefully, verify edge cases, "
            f"and provide a clean final solution (in a ```{lang}``` block if coding)."
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_content},
    ]


def _extract_choice_text(choice: dict[str, Any]) -> str:
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    tool_calls = msg.get("tool_calls")
    if tool_calls and not _TOOL_CALL_RE.search(content):
        tc_blocks = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            args = fn.get("arguments", "{}")
            try:
                args_obj = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args_obj = args
            tc_blocks.append(
                f"<tool_call>\n{json.dumps({'name': fn.get('name'), 'arguments': args_obj})}\n</tool_call>"
            )
        content = (content + "\n" + "\n".join(tc_blocks)).strip()
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return str(content)


def sample_completions_openai(
    *,
    server: str,
    model: str,
    prompt: str = "",
    messages: Sequence[dict[str, Any]] | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    k: int = 8,
    temperature: float = 1.0,
    max_tokens: int = 8192,
    effort: str = "high",
    lang: str = "python",
    api_key: str = "EMPTY",
    hint: str | None = None,
    request_timeout: float = 900.0,
    split_n1: bool = False,
    raw_user_prompt: bool = False,
) -> list[str]:
    """Query an OpenAI-compatible ``/chat/completions`` endpoint for ``k`` samples."""
    url = f"{server.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    msg_list = (
        list(messages)
        if messages is not None
        else _build_messages(prompt, effort, lang=lang, hint=hint, raw_user_prompt=raw_user_prompt)
    )

    is_openrouter = "openrouter.ai" in server.lower()

    def _call(n_req: int) -> list[str]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": msg_list,
            "n": n_req,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if tools:
            payload["tools"] = list(tools)
        if effort != "direct":
            if is_openrouter:
                payload["reasoning"] = {"effort": effort}
            else:
                payload["reasoning_effort"] = effort
        last_exc: Exception | None = None
        for attempt in range(4):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=float(request_timeout)) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return [_extract_choice_text(c) for c in body.get("choices", [])]
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(2.0 * (2**attempt), 15.0))
                    continue
                raise
            except TimeoutError:
                # Never retry long generation timeouts 4x; fail fast so GPU isn't wasted.
                raise
            except (urllib.error.URLError, ValueError) as exc:
                if isinstance(getattr(exc, "reason", None), TimeoutError):
                    raise
                last_exc = exc
                if attempt < 3:
                    time.sleep(min(1.5 * (2**attempt), 10.0))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    if (is_openrouter or split_n1) and k > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(k)) as pool:
            futs = [pool.submit(_call, 1) for _ in range(int(k))]
            samples: list[str] = []
            for fut in futs:
                samples.extend(fut.result())
        return samples[:k]

    samples = _call(k)
    while len(samples) < k:
        more = _call(1)
        if not more:
            break
        samples.extend(more)
    return samples[:k]


@dataclass
class MinedOutcome:
    question_id: str
    passed: int
    total: int
    kept: bool
    reason: str
    record: dict[str, Any] | None = None


def _finalize_boundary_outcome(
    *,
    qid: str,
    prompt: str,
    effort: str,
    mode: str,
    lang: str | None,
    total: int,
    min_pass: int,
    max_pass: int,
    passing: list[tuple[int, str, str]],
    failing: list[tuple[int, str, str, str]],
    judge: JudgeClient | None,
    pinpoint_errors: bool,
    hint_assisted: bool,
    extra: dict[str, Any] | None = None,
) -> MinedOutcome:
    n_pass = len(passing)
    if n_pass < int(min_pass):
        fail_rec = (
            {"failing_trace": failing[0][1], "test_stderr": failing[0][3]}
            if failing
            else None
        )
        return MinedOutcome(qid, n_pass, total, False, "too_hard_0_or_below_min_pass", fail_rec)
    if n_pass > int(max_pass):
        passing.sort(key=lambda item: (item[0], item[1]))
        easy_rec = (
            {
                "question_id": qid,
                "mode": mode,
                "prompt": prompt,
                "completion": passing[0][1],
                "effort": effort,
                "passed": n_pass,
                "k": total,
                "p_pass_t1": round(n_pass / float(max(1, total)), 4),
            }
            if passing
            else None
        )
        return MinedOutcome(qid, n_pass, total, False, "too_easy_above_max_pass", easy_rec)

    passing.sort(key=lambda item: (item[0], item[1]))
    failing.sort(key=lambda item: (item[0], item[1]))
    win_len, win_comp, win_extracted = passing[0]
    p_pass_t1 = round(n_pass / float(max(1, total)), 4)

    error_span: dict[str, Any] | None = None
    fail_comp = failing[0][1] if failing else None
    fail_err = failing[0][3] if failing else ""
    if (
        judge is not None
        and judge.provider != "none"
        and pinpoint_errors
        and fail_comp is not None
    ):
        try:
            error_span = judge.pinpoint_first_error_span(
                problem=prompt,
                passing_trace=win_comp,
                failing_trace=fail_comp,
                test_stderr=fail_err,
            )
        except Exception:
            error_span = None

    out_record: dict[str, Any] = {
        "question_id": qid,
        "mode": mode,
        "prompt": prompt,
        "completion": win_comp,
        "code": win_extracted,
        "effort": effort,
        "passed": n_pass,
        "k": total,
        "pass_rate": p_pass_t1,
        "p_pass_t1": p_pass_t1,
        "winner_chars": win_len,
        "passing_traces": [c for _, c, _ in passing],
        "failing_traces": [
            {"completion": c, "stderr": err} for _, c, _, err in failing
        ],
        "failing_completion": fail_comp,
        "failing_stderr": fail_err,
        "redi_error_span": error_span,
        "hint_assisted": bool(hint_assisted),
    }
    if lang is not None:
        out_record["language"] = lang
    if extra:
        out_record.update(extra)
    return MinedOutcome(qid, n_pass, total, True, "kept", out_record)


def select_boundary_hard_winner(
    prompt_rec: dict[str, Any],
    completions: Sequence[str],
    *,
    lang: str = "python",
    mode: str = "coding",
    min_pass: int = 1,
    max_pass: int | None = None,
    timeout: float = 5.0,
    cpp_sanitize: bool = False,
    effort: str = "high",
    judge: JudgeClient | None = None,
    filter_lucky_pass: bool = True,
    pinpoint_errors: bool = True,
    hint_assisted: bool = False,
) -> MinedOutcome:
    """Evaluate ``completions`` across coding/math/constraints modes and keep boundary-hard rows."""
    qid = str(prompt_rec.get("question_id", "unknown"))
    prompt = _extract_prompt_text(prompt_rec)
    eff_mode = "coding" if mode == "verifiable" else mode
    eff_lang = str(prompt_rec.get("language") or lang).lower().strip()
    total = len(completions)
    cap = (total // 2) if max_pass is None else int(max_pass)

    passing: list[tuple[int, str, str]] = []
    failing: list[tuple[int, str, str, str]] = []

    if eff_mode == "coding":
        tests = prompt_rec.get("tests")
        if tests is None and "public_test_cases" in prompt_rec:
            raw_tc = prompt_rec["public_test_cases"]
            tests = json.loads(raw_tc) if isinstance(raw_tc, str) else raw_tc
        for comp in completions:
            code = extract_code_for_lang(comp, eff_lang)
            ok, status = run_code_tests(
                code, tests, lang=eff_lang, timeout=timeout, cpp_sanitize=cpp_sanitize
            )
            if ok:
                if judge is not None and judge.provider != "none" and filter_lucky_pass:
                    try:
                        chk = judge.check_lucky_pass(
                            problem=prompt, passing_trace=comp, code=code
                        )
                    except Exception:
                        chk = {"is_lucky_pass": False}
                    if chk.get("is_lucky_pass"):
                        failing.append(
                            (len(comp), comp, code, f"lucky_pass:{chk.get('reason', '')}")
                        )
                        continue
                passing.append((len(comp), comp, code))
            else:
                failing.append((len(comp), comp, code, status))
        return _finalize_boundary_outcome(
            qid=qid,
            prompt=prompt,
            effort=effort,
            mode="coding",
            lang=eff_lang,
            total=total,
            min_pass=min_pass,
            max_pass=cap,
            passing=passing,
            failing=failing,
            judge=judge,
            pinpoint_errors=pinpoint_errors,
            hint_assisted=hint_assisted,
        )

    if eff_mode == "math":
        expected_ans = str(prompt_rec.get("answer", ""))
        for comp in completions:
            pred = extract_math_answer(comp)
            ok, status = verify_math_answer(pred, expected_ans)
            if ok:
                passing.append((len(comp), comp, pred))
            else:
                failing.append((len(comp), comp, pred, status))
        return _finalize_boundary_outcome(
            qid=qid,
            prompt=prompt,
            effort=effort,
            mode="math",
            lang=None,
            total=total,
            min_pass=min_pass,
            max_pass=cap,
            passing=passing,
            failing=failing,
            judge=judge,
            pinpoint_errors=pinpoint_errors,
            hint_assisted=hint_assisted,
            extra={"answer": expected_ans},
        )

    if eff_mode == "constraints":
        constraints = prompt_rec.get("constraints") or {}
        for comp in completions:
            ok, fails = verify_constraints(comp, constraints)
            if ok:
                passing.append((len(comp), comp, strip_think_blocks(comp)))
            else:
                failing.append((len(comp), comp, strip_think_blocks(comp), "; ".join(fails)))
        return _finalize_boundary_outcome(
            qid=qid,
            prompt=prompt,
            effort=effort,
            mode="constraints",
            lang=None,
            total=total,
            min_pass=min_pass,
            max_pass=cap,
            passing=passing,
            failing=failing,
            judge=judge,
            pinpoint_errors=pinpoint_errors,
            hint_assisted=hint_assisted,
        )

    raise ValueError(f"select_boundary_hard_winner does not handle mode={mode!r}")


def select_hermes_tool_replay(
    record: dict[str, Any],
    candidates: Sequence[str],
    *,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    effort: str = "high",
    judge: JudgeClient | None = None,
) -> MinedOutcome:
    """Validate on-policy Hermes next-turn candidates + optional Gemini judge pair selection."""
    qid = str(record.get("question_id", "unknown"))
    total = len(candidates)
    valid_cands: list[tuple[int, str, dict[str, Any]]] = []
    invalid_cands: list[tuple[int, str, str]] = []

    for comp in candidates:
        tc, parse_status = extract_tool_call(comp)
        if tc is None:
            invalid_cands.append((len(comp), comp, parse_status))
            continue
        ok, schema_status = validate_tool_call_schema(tc, tools)
        if ok:
            valid_cands.append((len(comp), comp, tc))
        else:
            invalid_cands.append((len(comp), comp, schema_status))

    if not valid_cands:
        return MinedOutcome(qid, 0, total, False, "hermes_no_schema_valid_action")

    valid_cands.sort(key=lambda item: (item[0], item[1]))
    best_comp = valid_cands[0][1]
    best_tc = valid_cands[0][2]
    bad_comp = invalid_cands[0][1] if invalid_cands else None
    bad_err = invalid_cands[0][2] if invalid_cands else ""
    judge_reason = ""

    if judge is not None and judge.provider != "none" and len(valid_cands) >= 2:
        sel = judge.select_tool_action_pair(
            messages=messages,
            tools=tools,
            candidates=[c for _, c, _ in valid_cands],
        )
        best_comp = valid_cands[sel["best_idx"]][1]
        best_tc = valid_cands[sel["best_idx"]][2]
        if bad_comp is None and sel["bad_idx"] != sel["best_idx"]:
            bad_comp = valid_cands[sel["bad_idx"]][1]
            bad_err = sel["reason"]
        judge_reason = sel["reason"]

    error_span: dict[str, Any] | None = None
    if judge is not None and judge.provider != "none" and bad_comp is not None:
        error_span = judge.pinpoint_first_error_span(
            problem=json.dumps({"tools": list(tools), "messages": list(messages)}),
            passing_trace=best_comp,
            failing_trace=bad_comp,
            test_stderr=bad_err,
        )

    out_rec = {
        "question_id": qid,
        "mode": "hermes_tool_replay",
        "messages": list(messages),
        "tools": list(tools),
        "completion": best_comp,
        "tool_call": best_tc,
        "failing_completion": bad_comp,
        "failing_stderr": bad_err,
        "redi_error_span": error_span,
        "judge_reason": judge_reason,
        "passed": len(valid_cands),
        "k": total,
        "p_pass_t1": round(len(valid_cands) / float(max(1, total)), 4),
        "effort": effort,
    }
    return MinedOutcome(qid, len(valid_cands), total, True, "kept", out_rec)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def mine_dataset(
    *,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    server: str,
    model: str,
    k: int = 8,
    temperature: float = 0.8,
    max_tokens: int = 8192,
    effort: str = "high",
    mode: str = "coding",
    lang: str = "python",
    cpp_sanitize: bool = False,
    mc_perms: int = 3,
    workers: int = 8,
    timeout: float = 5.0,
    min_pass: int = 1,
    max_pass: int | None = None,
    exclude_jsonls: Sequence[str | Path] = (),
    jaccard_threshold: float = 0.5,
    ngram_exact: int = 13,
    api_key: str = "EMPTY",
    judge_provider: str = "none",
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_api_base: str | None = None,
    judge_reasoning_effort: str = "",
    filter_lucky_pass: bool = True,
    hint_retry_zero_pass: bool = False,
    synthetic_multihop_ratio: float = 0.0,
    seed: int = 42,
    resume: bool = False,
    max_kept: int = 0,
    log_every: int = 25,
    save_retention_jsonl: str | Path | None = None,
    save_zero_pass_jsonl: str | Path | None = None,
    request_timeout: float = 900.0,
    split_n1: bool = False,
    raw_user_prompt: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    """End-to-end Best-of-N hard-boundary multi-language / multi-domain mining pipeline."""
    eff_mode = "coding" if mode == "verifiable" else mode
    prompts = load_jsonl(input_jsonl)
    dec = (
        Decontaminator.from_jsonl(
            exclude_jsonls,
            jaccard_n=8,
            jaccard_threshold=jaccard_threshold,
            exact_n=ngram_exact,
        )
        if exclude_jsonls
        else Decontaminator(
            jaccard_n=8, jaccard_threshold=jaccard_threshold, exact_n=ngram_exact
        )
    )

    clean_prompts: list[dict[str, Any]] = []
    contaminated = 0
    for rec in prompts:
        is_bad, _ = dec.check(_extract_prompt_text(rec))
        if is_bad:
            contaminated += 1
        else:
            clean_prompts.append(rec)

    eff_max_pass = (k // 2) if max_pass is None else int(max_pass)
    if dry_run:
        return {
            "total_input": len(prompts),
            "contaminated": contaminated,
            "eligible": len(clean_prompts),
            "kept": 0,
            "synthetic_added": 0,
            "too_hard": 0,
            "too_easy": 0,
            "hint_recovered": 0,
            "errors": 0,
            "min_pass": int(min_pass),
            "max_pass": eff_max_pass,
        }

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path = out_path.with_suffix(out_path.suffix + ".seen.txt")
    seen_ids: set[str] = set()
    existing_kept = 0
    if resume:
        if seen_path.is_file():
            seen_ids = {ln.strip() for ln in seen_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if out_path.is_file():
            for ln in out_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    existing_kept += 1
                    try:
                        seen_ids.add(str(json.loads(ln).get("question_id", "")))
                    except Exception:
                        pass
        clean_prompts = [r for r in clean_prompts if str(r.get("question_id", "unknown")) not in seen_ids]
    else:
        if seen_path.exists():
            seen_path.unlink()

    judge = (
        JudgeClient(
            provider=judge_provider,
            model=judge_model,
            api_base=judge_api_base,
            reasoning_effort=judge_reasoning_effort,
        )
        if judge_provider != "none"
        else None
    )

    stop_event = threading.Event()
    if max_kept > 0 and existing_kept >= max_kept:
        stop_event.set()

    def _process_one(rec: dict[str, Any]) -> MinedOutcome:
        qid = str(rec.get("question_id", "unknown"))
        if stop_event.is_set():
            return MinedOutcome(qid, 0, k, False, "skipped_max_kept")
        prompt_text = _extract_prompt_text(rec)
        rec_lang = str(rec.get("language") or lang).lower().strip()
        try:
            if eff_mode == "non_verifiable":
                if judge is None:
                    raise ValueError("--mode non_verifiable requires a judge provider")
                comps = sample_completions_openai(
                    server=server,
                    model=model,
                    prompt=prompt_text,
                    k=max(2, k),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    effort=effort,
                    api_key=api_key,
                )
                pair = judge.score_non_verifiable_pair(
                    problem=prompt_text, trace_a=comps[0], trace_b=comps[1]
                )
                if pair["winner"] == "tie":
                    return MinedOutcome(qid, 0, len(comps), False, "non_verifiable_tie")
                chosen = comps[0] if pair["winner"] == "A" else comps[1]
                rejected = comps[1] if pair["winner"] == "A" else comps[0]
                return MinedOutcome(
                    qid,
                    1,
                    len(comps),
                    True,
                    "kept",
                    {
                        "question_id": qid,
                        "prompt": prompt_text,
                        "completion": chosen,
                        "failing_completion": rejected,
                        "rubric": pair,
                        "effort": effort,
                        "mode": "non_verifiable",
                    },
                )

            if eff_mode == "hermes_tool_replay":
                msgs, tools, _ = convert_hermes_to_openai_messages(
                    rec, target_turn=rec.get("target_turn")
                )
                cands = sample_completions_openai(
                    server=server,
                    model=model,
                    messages=msgs,
                    tools=tools,
                    k=k,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    effort=effort,
                    api_key=api_key,
                )
                return select_hermes_tool_replay(
                    rec, cands, messages=msgs, tools=tools, effort=effort, judge=judge
                )

            if eff_mode == "mc_shuffled":
                perms = build_shuffled_mc_prompts(rec, num_perms=mc_perms, seed=seed)
                per_perm_samples: list[list[str]] = [
                    sample_completions_openai(
                        server=server,
                        model=model,
                        prompt=p_text,
                        k=k,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        effort=effort,
                        api_key=api_key,
                    )
                    for p_text, _, _ in perms
                ]
                expected_letters = [exp for _, exp, _ in perms]
                valid_letters = perms[0][2]
                passing_mc: list[tuple[int, str, str]] = []
                failing_mc: list[tuple[int, str, str, str]] = []
                for run_idx in range(k):
                    run_comps = [per_perm_samples[p_i][run_idx] for p_i in range(len(perms))]
                    ok, status = verify_mc_shuffled(run_comps, expected_letters, valid_letters)
                    primary = run_comps[0]
                    if ok:
                        passing_mc.append((len(primary), primary, expected_letters[0]))
                    else:
                        failing_mc.append((len(primary), primary, "", status))
                return _finalize_boundary_outcome(
                    qid=qid,
                    prompt=perms[0][0],
                    effort=effort,
                    mode="mc_shuffled",
                    lang=None,
                    total=k,
                    min_pass=min_pass,
                    max_pass=eff_max_pass,
                    passing=passing_mc,
                    failing=failing_mc,
                    judge=judge,
                    pinpoint_errors=True,
                    hint_assisted=False,
                    extra={"mc_perms": len(perms)},
                )

            completions = sample_completions_openai(
                server=server,
                model=model,
                prompt=prompt_text,
                k=k,
                temperature=temperature,
                max_tokens=max_tokens,
                effort=effort,
                lang=rec_lang,
                api_key=api_key,
                request_timeout=request_timeout,
                split_n1=split_n1,
                raw_user_prompt=raw_user_prompt,
            )
            outcome = select_boundary_hard_winner(
                rec,
                completions,
                lang=rec_lang,
                mode=eff_mode,
                min_pass=min_pass,
                max_pass=eff_max_pass,
                timeout=timeout,
                cpp_sanitize=cpp_sanitize,
                effort=effort,
                judge=judge,
                filter_lucky_pass=filter_lucky_pass,
            )
            if (
                not outcome.kept
                and outcome.passed == 0
                and hint_retry_zero_pass
                and judge is not None
                and outcome.record is not None
            ):
                try:
                    hint = judge.generate_conceptual_hint(
                        problem=prompt_text,
                        failing_trace=outcome.record["failing_trace"],
                        test_stderr=outcome.record["test_stderr"],
                    )
                except Exception:
                    hint = ""
                if hint:
                    retry_comps = sample_completions_openai(
                        server=server,
                        model=model,
                        prompt=prompt_text,
                        k=k,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        effort=effort,
                        lang=rec_lang,
                        api_key=api_key,
                        hint=hint,
                    )
                    retry_out = select_boundary_hard_winner(
                        rec,
                        retry_comps,
                        lang=rec_lang,
                        mode=eff_mode,
                        min_pass=1,
                        max_pass=k,
                        timeout=timeout,
                        cpp_sanitize=cpp_sanitize,
                        effort=effort,
                        judge=judge,
                        filter_lucky_pass=filter_lucky_pass,
                        hint_assisted=True,
                    )
                    if retry_out.kept and retry_out.record is not None:
                        retry_out.record["p_pass_t1"] = 0.0
                        return retry_out
            return outcome
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            return MinedOutcome(qid, 0, k, False, f"error:{exc}")

    kept_count = existing_kept
    too_hard = 0
    too_easy = 0
    hint_recovered = 0
    errors = 0
    processed = 0
    t_start = time.monotonic()

    file_mode = "a" if resume else "w"
    ret_fh = None
    zero_fh = None
    if save_retention_jsonl is not None:
        rp = Path(save_retention_jsonl)
        rp.parent.mkdir(parents=True, exist_ok=True)
        ret_fh = rp.open("a" if resume else "w", encoding="utf-8")
    if save_zero_pass_jsonl is not None:
        zp = Path(save_zero_pass_jsonl)
        zp.parent.mkdir(parents=True, exist_ok=True)
        zero_fh = zp.open("a" if resume else "w", encoding="utf-8")
    try:
      with out_path.open(file_mode, encoding="utf-8") as out_fh, seen_path.open(
          "a", encoding="utf-8"
      ) as seen_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futures: list[concurrent.futures.Future[MinedOutcome]] = []
            for rec in clean_prompts:
                futures.append(ex.submit(_process_one, rec))
            for fut in concurrent.futures.as_completed(futures):
                outcome = fut.result()
                if outcome.reason == "skipped_max_kept":
                    continue
                processed += 1
                seen_fh.write(f"{outcome.question_id}\n")
                seen_fh.flush()
                if outcome.kept and outcome.record is not None:
                    out_fh.write(json.dumps(outcome.record, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    kept_count += 1
                    if outcome.record.get("hint_assisted"):
                        hint_recovered += 1
                    if max_kept > 0 and kept_count >= max_kept:
                        stop_event.set()
                elif outcome.reason.startswith("too_hard"):
                    too_hard += 1
                    if zero_fh is not None:
                        zrec = {
                            "question_id": outcome.question_id,
                            "mode": eff_mode,
                            "effort": effort,
                            "passed": int(outcome.passed),
                            "total": int(outcome.total),
                            "p_pass_t1": round(float(outcome.passed) / max(1, int(outcome.total)), 4),
                            "reason": outcome.reason,
                        }
                        if isinstance(outcome.record, dict) and outcome.record.get("test_stderr"):
                            zrec["test_stderr"] = str(outcome.record["test_stderr"])[:500]
                        zero_fh.write(json.dumps(zrec, ensure_ascii=False) + "\n")
                        zero_fh.flush()
                elif outcome.reason.startswith("too_easy"):
                    too_easy += 1
                    if ret_fh is not None and outcome.record is not None:
                        ret_fh.write(json.dumps(outcome.record, ensure_ascii=False) + "\n")
                        ret_fh.flush()
                else:
                    errors += 1
                if log_every > 0 and processed % int(log_every) == 0:
                    dt = max(1e-3, time.monotonic() - t_start)
                    print(
                        json.dumps(
                            {
                                "progress": f"{processed}/{len(clean_prompts)}",
                                "mode": eff_mode,
                                "kept": kept_count,
                                "too_hard": too_hard,
                                "too_easy": too_easy,
                                "errors": errors,
                                "elapsed_s": round(dt, 1),
                                "prompts_per_min": round(processed * 60.0 / dt, 2),
                            }
                        ),
                        file=sys.stderr,
                        flush=True,
                    )

        synth_added = 0
        ratio = float(synthetic_multihop_ratio)
        if ratio > 0.0 and kept_count > 0:
            n_synth = max(1, int(round(kept_count * ratio / max(1.0 - ratio, 1e-6))))
            synth_rows = generate_synthetic_multihop_rows(n_synth, seed=seed)
            for srec in synth_rows:
                out_fh.write(json.dumps(srec, ensure_ascii=False) + "\n")
            out_fh.flush()
            kept_count += len(synth_rows)
            synth_added = len(synth_rows)
    finally:
        if ret_fh is not None:
            ret_fh.close()
        if zero_fh is not None:
            zero_fh.close()

    return {
        "total_input": len(prompts),
        "contaminated": contaminated,
        "eligible": len(clean_prompts),
        "kept": kept_count,
        "synthetic_added": synth_added,
        "hint_recovered": hint_recovered,
        "too_hard": too_hard,
        "too_easy": too_easy,
        "errors": errors,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Spark Best-of-N hard-boundary multi-language & multi-domain dataset miner."
    )
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--output-jsonl", type=Path, required=True)
    p.add_argument("--server", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--effort", type=str, choices=EFFORT_CHOICES, default="high")
    p.add_argument(
        "--mode",
        type=str,
        choices=MINER_MODES,
        default="coding",
        help="Verification domain (coding|math|mc_shuffled|constraints|hermes_tool_replay|non_verifiable).",
    )
    p.add_argument(
        "--lang",
        type=str,
        choices=LANG_CHOICES,
        default="python",
        help="Default coding language (python|cpp|ts|rust|sql); overridden by per-row 'language'.",
    )
    p.add_argument(
        "--cpp-sanitize",
        action="store_true",
        help="Enable -fsanitize=address,undefined for C++20 verification.",
    )
    p.add_argument(
        "--mc-perms",
        type=int,
        default=3,
        help="Option-order permutations required for --mode mc_shuffled (default: 3).",
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--min-pass", type=int, default=1)
    p.add_argument("--max-pass", type=int, default=None)
    p.add_argument("--exclude-jsonl", type=Path, action="append", default=None)
    p.add_argument("--no-default-exclude", action="store_true")
    p.add_argument("--jaccard-threshold", type=float, default=0.5)
    p.add_argument("--ngram-exact", type=int, default=13)
    p.add_argument("--judge-provider", type=str, choices=JUDGE_PROVIDERS, default="none")
    p.add_argument(
        "--judge-model",
        type=str,
        default=os.environ.get("R6_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
    )
    p.add_argument("--judge-api-base", type=str, default=None)
    p.add_argument(
        "--judge-reasoning-effort",
        type=str,
        default="",
        help="Optional reasoning effort passed to OpenAI/OpenRouter judge (e.g. minimal|low|medium).",
    )
    p.add_argument(
        "--no-lucky-pass-check",
        action="store_true",
        help="Skip per-candidate lucky-pass judge check (still pinpoints REDI error spans on kept rows).",
    )
    p.add_argument("--hint-retry-zero-pass", action="store_true")
    p.add_argument("--synthetic-multihop-ratio", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume from existing output_jsonl + .seen.txt.")
    p.add_argument("--max-kept", type=int, default=0, help="Stop once N kept rows are collected (0 = unlimited).")
    p.add_argument("--log-every", type=int, default=25, help="Emit stderr progress every N prompts.")
    p.add_argument(
        "--save-retention-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL to save easy (too_easy) T=1 passing traces as HaltProbe retention anchors.",
    )
    p.add_argument(
        "--save-zero-pass-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL to record 0/k (too_hard) prompts with p_pass_t1=0.0 for RLTT baselines.",
    )
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument(
        "--split-n1",
        action="store_true",
        help="Fan out k concurrent n=1 requests instead of one n=k request (prevents batch timeouts).",
    )
    p.add_argument(
        "--raw-user-prompt",
        action="store_true",
        help="Send a single user message without extra system prompt (matches score_opdvr_spark rollouts).",
    )
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    exclude_paths: list[Path] = list(args.exclude_jsonl or [])
    if not exclude_paths and not args.no_default_exclude:
        default_p = Path(DEFAULT_EXCLUDE_JSONL)
        if default_p.is_file():
            exclude_paths.append(default_p)

    stats = mine_dataset(
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output_jsonl,
        server=args.server,
        model=args.model,
        k=args.k,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        effort=args.effort,
        mode=args.mode,
        lang=args.lang,
        cpp_sanitize=args.cpp_sanitize,
        mc_perms=args.mc_perms,
        workers=args.workers,
        timeout=args.timeout,
        min_pass=args.min_pass,
        max_pass=args.max_pass,
        exclude_jsonls=exclude_paths,
        jaccard_threshold=args.jaccard_threshold,
        ngram_exact=args.ngram_exact,
        api_key=args.api_key,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        judge_api_base=args.judge_api_base,
        judge_reasoning_effort=args.judge_reasoning_effort,
        filter_lucky_pass=not args.no_lucky_pass_check,
        hint_retry_zero_pass=args.hint_retry_zero_pass,
        synthetic_multihop_ratio=args.synthetic_multihop_ratio,
        seed=args.seed,
        resume=args.resume,
        max_kept=args.max_kept,
        log_every=args.log_every,
        save_retention_jsonl=args.save_retention_jsonl,
        save_zero_pass_jsonl=args.save_zero_pass_jsonl,
        request_timeout=args.request_timeout,
        split_n1=args.split_n1,
        raw_user_prompt=args.raw_user_prompt,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
