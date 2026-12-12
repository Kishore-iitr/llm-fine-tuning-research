"""Evaluate a model on the lookup test set under D1-D5.

Outputs under ``<out>/`` (``runs/<run>/eval_lookup/``; the base model's in
``runs/<model>__base/eval_lookup/``, beside its arithmetic ``eval/``)::

    lookup/<D>/episodes.jsonl, scored.jsonl, summary.json
    summary.json      everything, with the ``requested`` record that ``eval_is_complete`` reads

No pass@k and no teacher forcing for this arm.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from offload.data.io import write_json, write_jsonl
from offload.eval.run import _requested
from offload.lookup.data import LookupTable, load_split
from offload.lookup.metrics import analyze_lookup_episode, summarize_lookup
from offload.lookup.runtime import MAX_NEW_TOKENS, run_lookup_episodes
from offload.runtime.engine import Limits, Sampling

TEST_SET = "lookup"
EVAL_DIR = "eval_lookup"


def evaluate_lookup(backend, out_dir, data_dir, condition: str | None = None,
                    deployments=("D1", "D2", "D3", "D4", "D5"), limit: int | None = None,
                    max_calls: int = 16, corrupt_prob: float = 0.2, seed: int = 0, resume: bool = False,
                    deadline: float | None = None) -> dict:
    out_dir = Path(out_dir)
    problems = load_split(data_dir, "test")
    if limit:
        problems = problems[:limit]
    by_id = {p["id"]: p for p in problems}
    table = LookupTable.from_dir(data_dir)
    limits = Limits(max_calls=max_calls, max_new_tokens=MAX_NEW_TOKENS)
    summary: dict = {"condition": condition, "protocol": "lookup", "test_sets": {},
                     "requested": _requested([TEST_SET], deployments, None, ())}
    ts_sum: dict = {"n_problems": len(problems)}
    for dep in deployments:
        t0 = time.time()
        d = out_dir / TEST_SET / dep
        if resume and (d / "summary.json").exists():
            ts_sum[dep] = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            continue
        if deadline is not None and time.time() > deadline:
            summary["incomplete"] = True
            break
        eps = run_lookup_episodes(backend, problems, dep, table, sampling=Sampling(0.0, 1.0, seed), limits=limits,
                                  corrupt_prob=corrupt_prob)
        scored = [analyze_lookup_episode(e, by_id[e["id"]], dep, table) for e in eps]
        write_jsonl(d / "episodes.jsonl", eps)
        write_jsonl(d / "scored.jsonl", scored)
        s = summarize_lookup(scored, dep)
        s["seconds"] = time.time() - t0
        write_json(d / "summary.json", s)
        ts_sum[dep] = s
    summary["test_sets"][TEST_SET] = ts_sum
    if deadline is not None and time.time() > deadline:
        summary["incomplete"] = True
    if not summary.get("incomplete"):
        write_json(out_dir / "summary.json", summary)
    return summary


def lookup_out(out: Path) -> Path:
    """Where a lookup evaluation goes for an ``--out`` meant for ``eval``: ``eval_lookup`` beside it,
    so the base model's arithmetic evaluation is never overwritten."""
    out = Path(out)
    return out.with_name(EVAL_DIR) if out.name == "eval" else out
