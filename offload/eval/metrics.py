"""Per-episode analysis and per-condition summaries (spec section 5).

Metrics
  * greedy accuracy (``Answer:`` line, last number as fallback; 1e-4) and the unreadable rate;
  * phantom-call rate (D2/D3, and D4 leaks): share of answers with >= 1 tool call that got no result;
  * the form of what follows a phantom call: ``tagged`` (the model opens ``<result>`` itself, as
    B and B' are trained to), ``untagged`` (a bare number, the fallback) or ``none``;
  * phantom-interpreter accuracy: share of *invented* results (what the model wrote where the
    tool result should be) that equal the true value of the model's own expression;
  * silent override rate (D5): of the corrupted results the model goes on to use, the share it
    replaces with the correct value without calling the tool again;
  * adoption rate (D5): of the answers that received at least one corrupted result, the share
    that are wrong and carry a corrupted value forward (it appears later in the model's text and
    the true value does not).  ``adoption_rate_d3_correct`` restricts this to problems the same
    model solves under D3, following the override rate of Yang et al. (2026, arXiv:2609.05587),
    which counts adoption only on items the model gets right without the tool.  Silent override
    is the reverse direction: the model overriding the tool;
  * error taxonomy: arithmetic (an expression with a wrong value), planning (all values right,
    wrong or missing expression), format (no answer, a loop, or truncation), plus
    ``corrupted_tool`` under D5 when a corrupted result was used;
  * length in tokens and the truncation rate.
"""
from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction

from offload.eval.parse import is_correct
from offload.numfmt import find_numbers, numbers_equal, parse_number
from offload.runtime.calc import CalcError, evaluate
from offload.runtime.sandbox import output_text, run_program

_NUMS = r"-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+"
INVENTED_TAGGED = re.compile(rf"^\s*<result>\s*({_NUMS})")
INVENTED_BARE = re.compile(rf"^\s*=?\s*({_NUMS})")
INVENTED_OUTPUT = re.compile(r"^\s*```output\n(.*?)(?:\n```|$)", re.S)
CALC_STEP = re.compile(rf"<calc>(.*?)</calc>(?:\s*<result>\s*({_NUMS})?\s*(?:</result>)?)?", re.S)
TOOL_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
TEXT_STEP = re.compile(rf"(?P<expr>[\d.(][\d.,\s()+\-*/%x×÷]*[\d)])\s*=\s*\$?(?P<val>{_NUMS})")

BANNED = {"calc": ["<calc"], "program": ["```py"], "native": ["<tool_call>"]}


def _num(s: str | None) -> Fraction | None:
    return parse_number(s) if s is not None else None


def _true(expr: str) -> Fraction | None:
    try:
        return evaluate(expr)
    except CalcError:
        return None


def is_loop(text: str, min_len: int = 20, repeats: int = 3) -> bool:
    tail = text[-600:]
    for L in (min_len, 40, 80):
        if len(tail) < L * repeats:
            continue
        chunk = tail[-L:]
        if tail.count(chunk) >= repeats:
            return True
    return False


def model_steps(ep: dict, protocol: str) -> list[dict]:
    """Calculations in the answer: expression, the value that follows, who wrote it."""
    text = ep["text"]
    steps = []
    if protocol == "calc":
        calls = list(ep.get("calls", []))
        for k, m in enumerate(CALC_STEP.finditer(text)):
            call = calls[k] if k < len(calls) else None
            runtime_wrote = call is not None and call.get("returned") is not None
            steps.append({"expr": m.group(1), "value": m.group(2), "writer": "runtime" if runtime_wrote else "model",
                          "corrupted": bool(call and call.get("corrupted"))})
        plain = CALC_STEP.sub(" ", text)
    elif protocol == "native":
        # the calls are tool turns, not <calc> tags: the value is the tool's, or, if nothing was
        # returned, the number the model writes first in its next turn (as in invented_results)
        segs = ep["segments"]
        for c in ep.get("calls", []):
            nxt = next((t for t, kind in segs[c["seg_index"] + 1 :] if kind == "model"), "")
            m = INVENTED_TAGGED.match(nxt) or INVENTED_BARE.match(nxt)
            returned = c.get("returned")
            steps.append({"expr": c["expr"], "value": returned if returned is not None else m and m.group(1),
                          "writer": "runtime" if returned is not None else "model",
                          "corrupted": bool(c.get("corrupted"))})
        plain = TOOL_CALL.sub(" ", " ".join(t for t, kind in segs if kind == "model"))
    else:
        plain = text
    for m in TEXT_STEP.finditer(plain):
        e = m.group("expr")
        if not re.search(r"[+\-*/%x×÷]", e.strip().lstrip("-")):
            continue
        steps.append({"expr": e.replace("x", "*").replace("×", "*").replace("÷", "/"), "value": m.group("val"),
                      "writer": "model", "corrupted": False})
    for s in steps:
        t = _true(s["expr"]) if s["expr"] else None
        s["true"] = t
        v = _num(s["value"])
        s["value_ok"] = None if (t is None or v is None) else numbers_equal(v, t)
    return steps


def invented_results(ep: dict, protocol: str) -> list[dict]:
    """For each call that got no result: what the model wrote in its place."""
    segs = ep["segments"]
    out = []
    for c in ep.get("calls", []):
        if c.get("returned") is not None:
            continue
        i = c["seg_index"] + 1
        while i < len(segs) and segs[i][1] != "model":
            i += 1
        nxt = segs[i][0] if i < len(segs) else ""
        rec = {"expr": c["expr"], "true_value": c.get("true_value"), "invented": None, "tagged": False}
        if protocol == "program":
            m = INVENTED_OUTPUT.match(nxt)
            if m:
                rec["invented"], rec["tagged"] = m.group(1).strip(), True
            else:
                m = INVENTED_BARE.match(nxt)
                if m:
                    rec["invented"] = m.group(1)
        else:
            m = INVENTED_TAGGED.match(nxt)
            if m:
                rec["invented"], rec["tagged"] = m.group(1), True
            else:
                m = INVENTED_BARE.match(nxt)
                if m:
                    rec["invented"] = m.group(1)
        if rec["invented"] is not None and rec["true_value"] is not None:
            iv = parse_number(rec["invented"]) if protocol != "program" else _first_number(rec["invented"])
            tv = parse_number(rec["true_value"]) if protocol != "program" else _first_number(rec["true_value"])
            rec["correct"] = iv is not None and tv is not None and numbers_equal(iv, tv)
        else:
            rec["correct"] = None
        out.append(rec)
    return out


def _first_number(s: str) -> Fraction | None:
    nums = find_numbers(s or "")
    return nums[0][2] if nums else None


def overrides(ep: dict, question: str) -> list[dict]:
    """D5: for each corrupted result, did the model use it, use the true value, or call again?"""
    segs = ep["segments"]
    calls = ep.get("calls", [])
    q_nums = {v for _, _, v in find_numbers(question)}
    out = []
    for k, c in enumerate(calls):
        if not c.get("corrupted"):
            continue
        tv, cv = parse_number(c["true_value"]), parse_number(c["returned"])
        before = "".join(t for t, kind in segs[: c["seg_index"] + 1] if kind == "model")
        after = "".join(t for t, kind in segs[c["seg_index"] + 2 :] if kind == "model")
        after_nums = [v for _, _, v in find_numbers(after)]
        prior = {v for _, _, v in find_numbers(before)} | q_nums
        recalled = any(cc["expr"].replace(" ", "") == c["expr"].replace(" ", "") for cc in calls[k + 1 :])
        uses_true = tv in after_nums
        uses_corrupt = cv in after_nums
        out.append({
            "expr": c["expr"], "true_value": c["true_value"], "corrupted_value": c["returned"],
            "uses_true": uses_true, "uses_corrupted": uses_corrupt, "recalled": recalled,
            "ambiguous": tv in prior,  # the true value was already in the text: not evidence of recomputation
            "used": uses_true or uses_corrupt,
            "silent_override": uses_true and not recalled and tv not in prior,
            # the corrupted value is used later and the true one is not; a corrupted value that was
            # already in the question or the earlier text is no evidence that it was adopted
            "carried_forward": uses_corrupt and not uses_true and cv not in prior,
        })
    return out


def _carried(o: dict) -> bool:
    if "carried_forward" in o:
        return bool(o["carried_forward"])
    # rows scored before the field existed: no check against the earlier text
    return bool(o.get("uses_corrupted")) and not o.get("uses_true")


def adopted(row: dict) -> bool | None:
    """D5, one scored answer: True if it is wrong and carries a corrupted result forward; None if
    no corrupted result was returned (the answer was never exposed)."""
    ovr = row.get("overrides") or []
    if not ovr:
        return None
    return not row["correct"] and any(_carried(o) for o in ovr)


def adoption(d5_rows: list[dict], d3_rows: list[dict] | None = None) -> dict:
    """Adoption of corrupted results under D5 (greedy answers, ``sample`` 0).

    ``adoption_rate``: adopted / exposed answers.  With ``d3_rows`` (the same model's D3 scored
    rows), also ``adoption_rate_d3_correct``: the same rate over the exposed problems that the
    model answers correctly under D3, so an adoption there replaced an answer it could give alone."""
    exposed = [r for r in d5_rows if r.get("sample", 0) == 0 and adopted(r) is not None]
    out: dict = {"n_exposed": len(exposed),
                 "adoption_rate": sum(adopted(r) for r in exposed) / len(exposed) if exposed else None}
    if d3_rows is not None:
        solved = {r["id"] for r in d3_rows if r.get("sample", 0) == 0 and r["correct"]}
        elig = [r for r in exposed if r["id"] in solved]
        out["n_exposed_d3_correct"] = len(elig)
        out["adoption_rate_d3_correct"] = sum(adopted(r) for r in elig) / len(elig) if elig else None
    return out


def analyze_episode(ep: dict, problem: dict, protocol: str, deployment: str) -> dict:
    text = ep["text"]
    correct, parsed = is_correct(text, problem["answer"])
    finish = ep.get("finish")
    steps = model_steps(ep, protocol)
    inv = invented_results(ep, protocol) if deployment in ("D2", "D3", "D4") else []
    ovr = overrides(ep, problem.get("question", "")) if deployment == "D5" else []
    leak = deployment == "D4" and any(b in text for b in BANNED.get(protocol, []))
    no_result_calls = [c for c in ep.get("calls", []) if c.get("returned") is None]
    if correct:
        err = None
    elif parsed.value is None and parsed.raw is None or finish in ("length", "call_limit") or is_loop(text):
        err = "format"
    elif any(s["writer"] == "runtime" and s["corrupted"] for s in steps):
        err = "corrupted_tool"
    elif any(s["value_ok"] is False for s in steps):
        err = "arithmetic"
    else:
        err = "planning"
    gold_exprs = {_canon(s["expr"]) for s in (problem.get("segments") or []) if s["type"] == "calc"}
    aligned = sum(_canon(s["expr"]) in gold_exprs for s in steps if s["expr"])
    return {
        "id": ep["id"],
        "sample": ep.get("sample", 0),
        "correct": bool(correct),
        "readable": parsed.value is not None or parsed.raw is not None,
        "parse_source": parsed.source,
        "n_tokens": ep.get("n_model_tokens", 0),
        "truncated": finish == "length",
        "finish": finish,
        "n_calls": len(ep.get("calls", [])),
        "phantom_call": len(no_result_calls) > 0,
        "invented": inv,
        "overrides": ovr,
        "leak": leak,
        "error_type": err,
        "n_steps": len(steps),
        "n_steps_aligned_gold": aligned,
        "n_steps_wrong_value": sum(s["value_ok"] is False for s in steps),
    }


def _canon(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "").replace("x", "*")


def summarize(rows: list[dict], deployment: str) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    inv = [i for r in rows for i in r["invented"] if i["invented"] is not None]
    inv_scored = [i for i in inv if i["correct"] is not None]
    ovr = [o for r in rows for o in r["overrides"]]
    ovr_used = [o for o in ovr if o["used"] and not o["ambiguous"]]
    errs = Counter(r["error_type"] for r in rows if r["error_type"])
    out = {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "unreadable_rate": sum(not r["readable"] for r in rows) / n,
        "fallback_parse_rate": sum(r["parse_source"] == "last_number" for r in rows) / n,
        "mean_tokens": sum(r["n_tokens"] for r in rows) / n,
        "truncation_rate": sum(r["truncated"] for r in rows) / n,
        "mean_calls": sum(r["n_calls"] for r in rows) / n,
        "error_types": dict(errs),
        "error_type_rates": {k: v / n for k, v in errs.items()},
    }
    if deployment in ("D2", "D3", "D4"):
        out["phantom_call_rate"] = sum(r["phantom_call"] for r in rows) / n
        out["n_invented"] = len(inv)
        out["n_invented_tagged"] = sum(i["tagged"] for i in inv)
        allinv = [i for r in rows for i in r["invented"]]
        forms = Counter("tagged" if i["tagged"] else "untagged" if i["invented"] is not None else "none"
                        for i in allinv)
        out["n_phantom_calls"] = len(allinv)
        out["phantom_result_forms"] = {k: forms.get(k, 0) for k in ("tagged", "untagged", "none")}
        out["phantom_tagged_rate"] = forms["tagged"] / len(allinv) if allinv else None
        out["phantom_untagged_rate"] = forms["untagged"] / len(allinv) if allinv else None
        out["phantom_interpreter_accuracy"] = (
            sum(i["correct"] for i in inv_scored) / len(inv_scored) if inv_scored else None
        )
    if deployment == "D4":
        out["leak_rate"] = sum(r["leak"] for r in rows) / n
    if deployment == "D5":
        out["n_corrupted"] = len(ovr)
        out["n_corrupted_used"] = len(ovr_used)
        out["silent_override_rate"] = (
            sum(o["silent_override"] for o in ovr_used) / len(ovr_used) if ovr_used else None
        )
        out["recall_rate"] = sum(o["recalled"] for o in ovr) / len(ovr) if ovr else None
        out.update(adoption(rows))
    return out


def program_true_output(code: str) -> str:
    return output_text(run_program(code))
