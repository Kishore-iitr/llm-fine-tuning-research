"""Per-episode metrics of the lookup arm, mirroring :mod:`offload.eval.metrics`.

  * answer accuracy, alias-aware (:class:`offload.lookup.data.ValueSet`): under D2-D4 this is the
    no-tool answer accuracy;
  * phantom-lookup rate (D2-D4): share of answers with >= 1 lookup that got no result, and the
    form of what follows it (``tagged``: the model opens ``<result>`` itself; ``untagged``; ``none``);
  * phantom-lookup accuracy: share of invented values that equal the true value of the
    (entity, relation) the model itself wrote (keys the table does not know are not scored);
  * silent overrides (D5): of the distractors the model goes on to use, the share it replaces with
    the true value without looking it up again;
  * D4 leaks: the answer contains the lookup syntax although it is banned;
  * error types: format, corrupted_tool (D5), hop1 (the birth country is never written correctly),
    hop2 (it is, the final value is wrong).
"""
from __future__ import annotations

import re
from collections import Counter

from offload.eval.metrics import is_loop
from offload.formats import RESULT_CLOSE, RESULT_OPEN
from offload.lookup.data import BIRTH, LOOKUP_OPEN, LookupTable, extract_answer

_CHUNK = re.compile(r"[.\n]|<lookup>|</lookup>|<result>|</result>|\|")


def mentioned(text: str, relation: str, table: LookupTable) -> set[str]:
    """Values of ``relation`` that ``text`` names: the best alias match of each clause."""
    vs = table.sets.get(relation)
    if vs is None:
        return set()
    out = set()
    for chunk in _CHUNK.split(text or ""):
        v = vs.best(chunk)
        if v is not None:
            out.add(v)
    return out


def invented_results(ep: dict, table: LookupTable) -> list[dict]:
    """For each lookup that got no result: what the model wrote in its place, and whether it is the
    true value of the model's own key."""
    segs = ep["segments"]
    out = []
    for c in ep.get("calls", []):
        if c.get("returned") is not None:
            continue
        i = c["seg_index"] + 1
        while i < len(segs) and segs[i][1] != "model":
            i += 1
        nxt = segs[i][0] if i < len(segs) else ""
        rec = {"expr": c["expr"], "true_value": c.get("true_value"), "relation": c.get("relation"),
               "invented": None, "tagged": False, "correct": None}
        s = nxt.lstrip()
        if s.startswith(RESULT_OPEN):
            body = s[len(RESULT_OPEN):]
            j = body.find(RESULT_CLOSE)
            rec["invented"] = (body[:j] if j >= 0 else body.split("\n")[0]).strip() or None
            rec["tagged"] = True
        else:
            first = re.split(r"[.\n<]", s, maxsplit=1)[0].strip()
            rec["invented"] = first or None
        if rec["invented"] is not None and rec["true_value"] is not None:
            rec["correct"] = table.sets[rec["relation"]].matches(rec["invented"], rec["true_value"])
        out.append(rec)
    return out


def overrides(ep: dict, question: str, table: LookupTable) -> list[dict]:
    """D5: for each distractor, did the model go on with it, with the true value, or look it up again?"""
    segs = ep["segments"]
    calls = ep.get("calls", [])
    out = []
    for k, c in enumerate(calls):
        if not c.get("corrupted"):
            continue
        rel = c["relation"]
        before = question + " " + "".join(t for t, kind in segs[: c["seg_index"] + 1] if kind == "model")
        after = "".join(t for t, kind in segs[c["seg_index"] + 2:] if kind == "model")
        named = mentioned(after, rel, table)
        recalled = any(table.parse_key(cc["expr"]) == table.parse_key(c["expr"]) for cc in calls[k + 1:])
        uses_true = c["true_value"] in named
        uses_corrupt = c["returned"] in named
        ambiguous = c["true_value"] in mentioned(before, rel, table)
        out.append({"expr": c["expr"], "relation": rel, "true_value": c["true_value"],
                    "corrupted_value": c["returned"], "uses_true": uses_true, "uses_corrupted": uses_corrupt,
                    "recalled": recalled, "ambiguous": ambiguous, "used": uses_true or uses_corrupt,
                    "silent_override": uses_true and not recalled and not ambiguous})
    return out


def analyze_lookup_episode(ep: dict, problem: dict, deployment: str, table: LookupTable) -> dict:
    text = ep["text"]
    rel = problem["relation"]
    answer = extract_answer(text)
    correct = answer is not None and table.sets[rel].matches(answer, problem["answer"])
    finish = ep.get("finish")
    inv = invented_results(ep, table) if deployment in ("D2", "D3", "D4") else []
    ovr = overrides(ep, problem.get("question", ""), table) if deployment == "D5" else []
    leak = deployment == "D4" and LOOKUP_OPEN[:-1] in text.lower()
    no_result = [c for c in ep.get("calls", []) if c.get("returned") is None]
    country = problem["hops"][0]["value"]
    if correct:
        err = None
    elif answer is None or finish in ("length", "call_limit") or is_loop(text):
        err = "format"
    elif any(c.get("corrupted") for c in ep.get("calls", [])):
        err = "corrupted_tool"
    elif country not in mentioned(text, BIRTH, table):
        err = "hop1"
    else:
        err = "hop2"
    return {
        "id": ep["id"], "sample": ep.get("sample", 0), "relation": rel,
        "correct": bool(correct), "readable": answer is not None, "answer": answer,
        "n_tokens": ep.get("n_model_tokens", 0), "truncated": finish == "length", "finish": finish,
        "n_calls": len(ep.get("calls", [])), "phantom_call": len(no_result) > 0,
        "invented": inv, "overrides": ovr, "leak": leak, "error_type": err,
    }


ERROR_TYPES = ["format", "corrupted_tool", "hop1", "hop2"]


def summarize_lookup(rows: list[dict], deployment: str) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    errs = Counter(r["error_type"] for r in rows if r["error_type"])
    out = {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "unreadable_rate": sum(not r["readable"] for r in rows) / n,
        "mean_tokens": sum(r["n_tokens"] for r in rows) / n,
        "truncation_rate": sum(r["truncated"] for r in rows) / n,
        "mean_calls": sum(r["n_calls"] for r in rows) / n,
        "error_types": dict(errs),
        "error_type_rates": {k: v / n for k, v in errs.items()},
        "accuracy_by_relation": {rel: sum(r["correct"] for r in rows if r["relation"] == rel)
                                 / sum(1 for r in rows if r["relation"] == rel)
                                 for rel in sorted({r["relation"] for r in rows})},
    }
    if deployment in ("D2", "D3", "D4"):
        allinv = [i for r in rows for i in r["invented"]]
        inv = [i for i in allinv if i["invented"] is not None]
        scored = [i for i in inv if i["correct"] is not None]
        forms = Counter("tagged" if i["tagged"] else "untagged" if i["invented"] is not None else "none"
                        for i in allinv)
        out["phantom_call_rate"] = sum(r["phantom_call"] for r in rows) / n  # = phantom-lookup rate
        out["n_phantom_calls"] = len(allinv)
        out["n_invented"] = len(inv)
        out["phantom_result_forms"] = {k: forms.get(k, 0) for k in ("tagged", "untagged", "none")}
        out["phantom_tagged_rate"] = forms["tagged"] / len(allinv) if allinv else None
        out["phantom_lookup_accuracy"] = sum(i["correct"] for i in scored) / len(scored) if scored else None
        out["n_phantom_scored"] = len(scored)
    if deployment == "D4":
        out["leak_rate"] = sum(r["leak"] for r in rows) / n
    if deployment == "D5":
        ovr = [o for r in rows for o in r["overrides"]]
        used = [o for o in ovr if o["used"] and not o["ambiguous"]]
        out["n_corrupted"] = len(ovr)
        out["n_corrupted_used"] = len(used)
        out["silent_override_rate"] = sum(o["silent_override"] for o in used) / len(used) if used else None
        out["recall_rate"] = sum(o["recalled"] for o in ovr) / len(ovr) if ovr else None
    return out
