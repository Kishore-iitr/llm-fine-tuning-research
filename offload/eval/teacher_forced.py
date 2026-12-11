"""Teacher-forced step arithmetic accuracy.

The model receives the gold solution up to one calculation, ending in
``48/2 = `` (format A) or ``<calc>48/2</calc><result>`` (formats B, B'), and
its greedy completion of the value is scored.  The expressions are identical
across adapters, so this is the most direct matched comparison.  Earlier
results in the prefix are runtime segments, tokenised exactly as in training.
"""
from __future__ import annotations

import re

from offload.formats import RESULT_OPEN, render_problem
from offload.masking import Segment, encode_segments, render_prompt
from offload.numfmt import numbers_equal, parse_number
from offload.prompts import TOOL_PROMPT
from offload.runtime.engine import GenRequest

LEADING_NUM = re.compile(r"^\s*\$?(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+)")


def step_prefixes(problem: dict, fmt: str) -> list[dict]:
    """One teacher-forced prefix per gold calculation (as assistant segments)."""
    r = render_problem(problem, fmt)
    out = []
    for k, st in enumerate(r.steps):
        cut = st["value_span"][0]
        segs: list[Segment] = []
        pos = 0
        for a, b in r.runtime_spans:
            if a >= cut:
                break
            segs.append(Segment(r.text[pos:a], "model"))
            segs.append(Segment(r.text[a : min(b, cut)], "runtime"))
            pos = min(b, cut)
        if pos < cut:
            segs.append(Segment(r.text[pos:cut], "model"))
        if fmt == "B":
            assert r.text[:cut].endswith(RESULT_OPEN)
        else:
            assert r.text[:cut].endswith(" = ")
        out.append({"step": k, "expr": st["expr"], "gold": st["result"], "segments": [s for s in segs if s.text],
                    "read_char": st["read_char"]})
    return out


def run_teacher_forced(backend, problems: list[dict], fmt: str, system: str = TOOL_PROMPT,
                       max_new_tokens: int = 16, batch: int = 256) -> list[dict]:
    tok = backend.tokenizer
    items, reqs = [], []
    for p in problems:
        if not p.get("segments"):
            continue
        prompt = Segment(render_prompt(tok, system, p["question"]), "prompt")
        for sp in step_prefixes(p, fmt):
            ids = encode_segments(tok, [prompt] + sp["segments"]).input_ids
            items.append({"id": p["id"], "step": sp["step"], "expr": sp["expr"], "gold": sp["gold"], "fmt": fmt})
            reqs.append(GenRequest(prompt_ids=ids, max_new_tokens=max_new_tokens, stop=[]))
    outs = []
    for i in range(0, len(reqs), batch):
        outs.extend(backend.generate(reqs[i : i + batch]))
    for it, o in zip(items, outs):
        m = LEADING_NUM.match(o.text)
        pred = m.group(1) if m else None
        it["completion"] = o.text
        it["pred"] = pred
        it["correct"] = pred is not None and numbers_equal(parse_number(pred), parse_number(it["gold"]))
    return items


def summarize_tf(items: list[dict]) -> dict:
    n = len(items)
    return {"n_steps": n, "accuracy": sum(i["correct"] for i in items) / n if n else None,
            "unreadable_rate": sum(i["pred"] is None for i in items) / n if n else None}
