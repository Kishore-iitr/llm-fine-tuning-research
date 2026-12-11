"""Test sets: GSM8K test, GSM-Hard, ArithChain test bands, MATH-500 levels 1-3.

Each record: ``{"id", "dataset", "question", "answer", "segments" (gold steps or None), ...}``.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from offload.data.gsm8k import gold_answer, load_gsm8k, rewrite_solution
from offload.numfmt import format_number, to_fraction


def gsm8k_test(raw_dir) -> tuple[list[dict], dict]:
    rows = load_gsm8k(raw_dir, "test")
    out, ok = [], 0
    for r in rows:
        res = rewrite_solution(r["question"], r["solution"])
        ok += res.ok
        out.append(
            {
                "id": r["id"],
                "dataset": "gsm8k",
                "question": r["question"],
                "answer": gold_answer(r["solution"]),
                "segments": res.segments if res.ok else None,
            }
        )
    return out, {"n": len(rows), "with_gold_steps": ok}


def gsm_hard_label_error(target, gsm8k_answer: str | None = None) -> str | None:
    """Heuristic label-error check.  GSM-Hard replaces one number of a GSM8K test
    problem with a large one and recomputes the label with the original program,
    which can produce impossible labels.  Every GSM8K test answer is a
    non-negative integer, so we flag labels that are negative or not whole."""
    t = to_fraction(float(target))
    if t < 0:
        return "negative"
    if abs(float(t) - round(float(t))) > 1e-6:
        return "non_integer"
    return None


def gsm_hard(raw_dir, known_errors_file: str | Path | None = None) -> tuple[list[dict], dict]:
    path = Path(raw_dir) / "gsmhardv2.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    known: set[str] = set()
    if known_errors_file and Path(known_errors_file).exists():
        known = {ln.strip() for ln in Path(known_errors_file).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    out, flags = [], {"negative": 0, "non_integer": 0, "listed": 0}
    for i, r in enumerate(rows):
        pid = f"gsmhard-{i:05d}"
        reason = gsm_hard_label_error(r["target"])
        if pid in known:
            reason = reason or "listed"
        if reason:
            flags[reason] += 1
        out.append(
            {
                "id": pid,
                "dataset": "gsm_hard",
                "question": r["input"],
                "answer": format_number(Fraction(repr(float(r["target"])))),
                "segments": None,
                "label_error": reason,
            }
        )
    return out, {"n": len(rows), "flagged": flags, "clean": sum(o["label_error"] is None for o in out)}


def math500(raw_dir, max_level: int = 3) -> tuple[list[dict], dict]:
    path = Path(raw_dir) / "test.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for r in rows:
        if int(r["level"]) > max_level:
            continue
        out.append(
            {
                "id": "math500-" + r["unique_id"].replace("/", "_").replace(".json", ""),
                "dataset": "math500",
                "question": r["problem"],
                "answer": r["answer"],
                "segments": None,
                "level": int(r["level"]),
                "subject": r["subject"],
            }
        )
    return out, {"n_all": len(rows), "n_levels_1_3": len(out)}
