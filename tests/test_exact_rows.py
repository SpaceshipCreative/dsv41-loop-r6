"""Exact-token row builders: rows are the ids the server sent and returned, in a layout the boundary-20 producer reads.

Needs numpy only. Runs under pytest, or directly: python3 tests/test_exact_rows.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _scorer():
    spec = importlib.util.spec_from_file_location("score_opdvr_spark", _SCRIPTS / "score_opdvr_spark.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_opdvr_spark"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rollout(qid, idx, c_ids, *, passed, finish="stop", status=None, p_ids=(0, 128799, 128804, 128821)):
    return {
        "question_id": qid, "rollout_idx": idx, "prompt": "p", "completion": "c", "source": "coding",
        "prompt_token_ids": list(p_ids), "completion_token_ids": list(c_ids), "finish_reason": finish,
        "verified_pass": passed, "verify_status": status or ("ok" if passed else "wrong"),
        "p_pass_t1": 0.25, "rollout_passes": 1, "effort": "high",
    }


def _producer_reads(out_dir: Path, npz_name: str) -> dict[str, np.ndarray]:
    """The lookup tools/produce_mxfp4_boundary20.py does for every line of keys.txt."""
    z = np.load(out_dir / npz_name)
    keys = [k.strip() for k in (out_dir / "keys.txt").read_text().splitlines() if k.strip()]
    assert keys and len(keys) == len(set(keys))
    return {k: z[f"row_{k}"].reshape(-1).astype(np.int64) for k in keys}


def test_sft_rows_are_exact_and_producer_readable(tmp_path: Path):
    scorer = _scorer()
    te, eos = scorer.THINK_END_ID, 1
    think = [10, 11, 12, te, 18, eos]
    rollouts = (
        # mixed: 2 of 4 pass -> supervised, p_pass_t1 = 0.5
        [_rollout("mixed", i, think + [], passed=i < 2) for i in range(4)]
        + [_rollout("mixed", 4, think, passed=False, status="unverifiable")]  # not a sample: stays out of the rate
        # easy: 4 of 4 pass -> one retention row
        + [_rollout("easy", i, [20 + i, te, 30, eos], passed=True) for i in range(4)]
        # zero: nothing passes -> no row
        + [_rollout("zero", i, think, passed=False) for i in range(4)]
        # long: its only pass is over max_seq_len -> dropped, never rebuilt without its reasoning
        + [_rollout("long", 0, list(range(40, 70)) + [te, 18, eos], passed=True), _rollout("long", 1, think, passed=False)]
        # cut: its only pass hit the token cap -> dropped
        + [_rollout("cut", 0, think[:-1], passed=True, finish="length"), _rollout("cut", 1, think, passed=False)]
        # direct: a pass with no think block keeps mode "direct"
        + [_rollout("direct", 0, [50, 51, eos], passed=True), _rollout("direct", 1, [52, eos], passed=False)]
    )
    src = tmp_path / "t1_rollouts.jsonl"
    tmp_path.mkdir(parents=True, exist_ok=True)
    src.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n")

    out = tmp_path / "rows"
    stats = scorer.build_sft_dataset(rollouts_jsonl=src, output_dir=out, max_seq_len=24, per_prompt=2, seed=7)
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    by_src = {}
    for r in rows:
        by_src.setdefault(r["src_id"], []).append(r)

    assert sorted(by_src) == ["direct", "easy", "mixed"]
    assert stats["sup"] == 3 and stats["ret"] == 1 and stats["prompts_no_pass"] == 1
    assert stats["dropped_long"] == 1 and stats["dropped_truncated"] == 1 and stats["dropped_no_ids"] == 0
    assert [r["kind"] for r in by_src["easy"]] == ["ret"] and by_src["easy"][0]["p_pass_t1"] == 1.0
    assert len(by_src["mixed"]) == 2 and all(r["kind"] == "sup" and r["p_pass_t1"] == 0.5 for r in by_src["mixed"])
    assert by_src["direct"][0]["mode"] == "direct" and by_src["direct"][0]["think_end"] is None

    for r in rows:
        ls = r["loss_start"]
        assert r["input_ids"][:ls] == [0, 128799, 128804, 128821] and r["input_ids"][-1] == eos
        if r["mode"] == "think":
            assert r["input_ids"][r["think_end"]] == te and r["think_tokens"] == r["think_end"] - ls
        else:
            assert te not in r["input_ids"][ls:]
    assert stats["last_token_ids"] == {str(eos): len(rows)}
    assert stats["think_rows"] == 3 and stats["total_rows"] == 4

    # the two "mixed" rows have the same ids: one entry, both rows point at it
    arrays = _producer_reads(out, "rows.npz")
    assert stats["unique_entries"] == len(arrays) == 3
    for r in rows:
        assert arrays[r["key"]].tolist() == r["input_ids"][:-1]

    again = scorer.build_sft_dataset(rollouts_jsonl=src, output_dir=tmp_path / "rows2", max_seq_len=24, seed=7)
    assert again["rows_sha256"] == stats["rows_sha256"]


def test_rltt_rows_are_producer_readable_and_name_their_prompt(tmp_path: Path):
    scorer = _scorer()
    te, eos = scorer.THINK_END_ID, 1
    short = [10, 11, 12, 13, 14, 15, 16, 17, te, 18, eos]
    long_ = [10, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, te, 18, eos]
    rollouts = [
        dict(_rollout("q1", 0, short, passed=True), old_logp=[-0.5] * len(short), rollout_passes=2),
        dict(_rollout("q1", 1, long_, passed=True), old_logp=[-0.5] * len(long_), rollout_passes=2),
        dict(_rollout("q1", 2, short, passed=False), old_logp=[-0.5] * len(short), rollout_passes=2),
        dict(_rollout("q1", 3, short, passed=False), old_logp=[-0.5] * len(short), rollout_passes=2),
    ]
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "t2_rollouts.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n")
    out = tmp_path / "rl"
    stats = scorer.build_rltt_dataset(
        rollouts_jsonl=src, t1_baseline_jsonl=None, output_dir=out,
        tokenizer_server="http://127.0.0.1:8888/v1", tokenizer_model="m",
    )
    rows = [json.loads(x) for x in (out / "rows_rltt.jsonl").read_text().splitlines()]
    assert stats["packed"] == 4 and all(r["src_id"] == "q1" and r["source"] == "coding" for r in rows)

    arrays = _producer_reads(out, "rows_rltt.npz")  # three rows share ids: two entries, no repeated key
    assert len(arrays) == 2
    for r in rows:
        assert arrays[r["key"]].tolist() == r["input_ids"][:-1]

    # no length bonus by default: a long pass and a short pass earn the same advantage
    adv = {len(r["input_ids"]): r["advantage"] for r in rows if r["verified_pass"]}
    assert len(adv) == 2 and abs(adv[len(short) + 4] - adv[len(long_) + 4]) < 1e-9


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        test_sft_rows_are_exact_and_producer_readable(Path(d) / "sft")
        test_rltt_rows_are_producer_readable_and_name_their_prompt(Path(d) / "rl")
    print("ok")
