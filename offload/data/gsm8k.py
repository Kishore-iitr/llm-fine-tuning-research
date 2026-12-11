"""Rewrite GSM8K solutions into segment form (see :mod:`offload.formats`).

GSM8K solution steps look like ``Natalia sold 48/2 = <<48/2=24>>24 clips``.
Rules (spec section 1):

* The calculation span is the visible restatement of the expression
  (``48/2 = ``, matched by its numbers), the ``<<expr=result>>`` note and the
  value repeated after it.  The span is replaced by a canonical calculation
  whose expression is the note's expression, so A writes ``48/2 = 24`` and B
  writes ``<calc>48/2</calc><result>24</result>``: the same expression string in
  every condition, and each result written once.
* Results are written in the runtime's number format
  (:func:`offload.numfmt.format_number`).
* Every solution ends with ``Answer: N``.
* A problem is dropped if:
    - a note does not parse or evaluate in the safe calculator (``calc_error``);
    - a note's stated result differs from the calculator's value (``note_mismatch``);
    - the text outside notes still contains arithmetic ``a op b = c``
      (``unannotated_arithmetic``);
    - replaying the notes through the calculator does not reach the gold
      answer, i.e. no step's result equals it (``replay_fail``).
* A stricter diagnostic from the proposal (any number in the solution text that
  is not in the question, not a note operand and not a note result) is
  computed as ``stray_numbers`` and reported, but does not drop problems
  unless ``strict=True``.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from fractions import Fraction

from offload.formats import answer_line
from offload.numfmt import find_numbers, format_number, parse_number
from offload.runtime.calc import CalcError, count_operations, evaluate, normalize_expression

ANN_RE = re.compile(r"<<([^<>]*?)=([^<>]*?)>>")
# a op b (op c ...) = d, outside notes.  'x' and unicode operators count as operators.
_NUM = r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?|\$?\.\d+"
_OP = r"[-+*/x×÷−–]"
EQUATION_RE = re.compile(rf"(?<![\w.])(?:{_NUM})(?:\s*{_OP}\s*(?:{_NUM}))+\s*=\s*(?:{_NUM})")
# "2500 cases - 50 cases = 2450": numbers joined by operators, with up to three unit words between
_UNIT = r"(?:\s+[A-Za-z’'&][\w’'&\-]*){0,3}"
UNIT_EQUATION_RE = re.compile(
    rf"(?<![\w.])(?:{_NUM}){_UNIT}(?:\s*{_OP}\s*(?:{_NUM}){_UNIT})+\s*=\s*\$?\s*(?:{_NUM})"
)


def has_unannotated_arithmetic(text: str) -> bool:
    """``a op b = c`` (optionally with unit words, as in ``5 cases - 2 cases = 3``) in ``text``."""
    return bool(EQUATION_RE.search(text) or UNIT_EQUATION_RE.search(text))
_EQ_BEFORE = re.compile(r"=\s*\$?\s*$")
# small number words that GSM8K questions use instead of digits
NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "hundred": 100, "thousand": 1000, "half": 2, "twice": 2,
    "double": 2, "triple": 3, "dozen": 12, "quarter": 4, "third": 3, "percent": 100, "week": 7,
    "hour": 60, "minute": 60, "day": 24, "year": 12, "month": 30,
}


@dataclass
class RewriteResult:
    ok: bool
    reason: str | None
    segments: list[dict] = field(default_factory=list)
    answer: str | None = None
    flags: dict = field(default_factory=dict)


def expr_literals(expr: str) -> list[Fraction]:
    """Numeric literals of an expression in source order."""
    tree = ast.parse(normalize_expression(expr), mode="eval")
    consts = [n for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    consts.sort(key=lambda n: (n.lineno, n.col_offset))
    src = normalize_expression(expr)
    out = []
    for n in consts:
        seg = ast.get_source_segment(src, n) or repr(n.value)
        out.append(abs(Fraction(seg)))
    return out


def restatement_value(s: str) -> Fraction | None:
    """Value of a visible restatement such as ``2 liters * 20%``, ``$3000/worker * 4 workers``
    or ``12 x 2``: unit words, ``$`` and thousands separators are dropped, ``x`` is
    read as times and ``N%`` as ``N/100``.  ``None`` if it is not arithmetic."""
    t = s.replace("$", " ").replace("−", "-").replace("–", "-")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(\d*\.?\d+)\s*%", r"(\1/100)", t)
    t = re.sub(r"/\s*[A-Za-z][A-Za-z\-]*", " ", t)  # "$20/hour", "1000 ml/liter"
    t = re.sub(r"(?<=[\d)\s])[x×](?=[\s\d($.])", "*", t)
    t = re.sub(r"[A-Za-z’'&][\w’'&\-]*", " ", t)
    t = re.sub(r"(\d|\))\s*\(", lambda m: m.group(1) + "*(", t)  # implicit product: 200(.40)
    t = t.strip()
    if not t or not re.fullmatch(r"[\d\s.+\-*/()]+", t):
        return None
    try:
        return evaluate(t)
    except CalcError:
        return None


def _match_lhs(window: str, value: Fraction) -> tuple[int | None, bool]:
    """Find the visible restatement right before a note (``... 48/2 = $<<``).

    Returns ``(start, has_eq)``: ``start`` is the index in ``window`` where the
    longest restatement whose value equals the note's value starts (``None`` if
    there is none), ``has_eq`` whether the window ends with ``=``.
    """
    m = _EQ_BEFORE.search(window)
    if not m:
        return None, False
    head = window[: m.start()]
    line_start = head.rfind("\n") + 1
    nums = [n for n in find_numbers(head) if n[0] >= line_start]
    best = None
    for j in range(min(len(nums), 8), 0, -1):
        start = nums[-j][0]
        if start > 0 and head[start - 1] in "-−" and (start < 2 or not head[start - 2].isdigit()):
            start -= 1  # a leading minus sign belongs to the number
        cand = head[start:]
        v = restatement_value(cand)
        if v is not None and v == value:
            best = start
            break
    if best is None:
        return None, True
    while best > 0 and head[best - 1] in "$(":
        best -= 1
    return best, True


# arithmetic between numbers, optionally with unit words: "450 + 230", "2500 cases - 50 cases"
_NUM_OP_NUM = re.compile(rf"(?<![\w.])(?:{_NUM}){_UNIT}\s*(?:{_OP}\s*\(?|\()\s*(?:{_NUM})")
CALC_PLACEHOLDER = "⟨calc⟩"


def lines_with_hidden_arithmetic(outside_text: str) -> list[str]:
    """Lines (calc spans replaced by a placeholder) that contain ``=`` and arithmetic
    between numbers outside the notes, e.g. algebra ``2x = 450 + 230``."""
    bad = []
    for line in outside_text.split("\n"):
        if "=" not in line:
            continue
        if _NUM_OP_NUM.search(line):
            bad.append(line)
    return bad


def rewrite_solution(question: str, solution: str, strict: bool = True) -> RewriteResult:
    if "####" not in solution:
        return RewriteResult(False, "no_answer")
    body, gold_s = solution.rsplit("####", 1)
    gold = parse_number(gold_s.strip())
    if gold is None:
        return RewriteResult(False, "bad_gold")
    body = body.rstrip()
    segments: list[dict] = []
    flags = {"lhs_matched": 0, "lhs_unmatched": 0, "no_restatement": 0, "repeat_consumed": 0, "repeat_missing": 0}
    prev_end = 0
    step_values: list[Fraction] = []
    literals_all: list[Fraction] = []
    matches = list(ANN_RE.finditer(body))
    if not matches:
        return RewriteResult(False, "no_annotations", flags=flags)
    for m in matches:
        expr = m.group(1).strip()
        note = m.group(2).strip()
        try:
            value = evaluate(expr)
            lits = expr_literals(expr)
        except (CalcError, SyntaxError, ValueError, ZeroDivisionError):
            return RewriteResult(False, "calc_error", flags=flags)
        note_val = parse_number(note)
        if note_val is None:
            return RewriteResult(False, "bad_note", flags=flags)
        if note_val != value:
            return RewriteResult(False, "note_mismatch", flags=flags)
        result = format_number(value)
        if count_operations(expr) == 0:
            return RewriteResult(False, "trivial_note", flags=flags)
        window = body[prev_end : m.start()]
        start_in_window, has_eq = _match_lhs(window, value)
        if start_in_window is not None:
            span_start = prev_end + start_in_window
            flags["lhs_matched"] += 1
        else:
            span_start = m.start()
            if has_eq:
                flags["lhs_unmatched"] += 1
                # keep "3 dozen = " but drop a dangling "$" right before the note
                while span_start > prev_end and body[span_start - 1] == "$":
                    span_start -= 1
            else:
                flags["no_restatement"] += 1
        rest = body[m.end() :]
        rm = re.match(r"\$?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?![\d])", rest)
        span_end = m.end()
        if rm and parse_number(rm.group(1)) == value:
            span_end += rm.end()
            flags["repeat_consumed"] += 1
        else:
            flags["repeat_missing"] += 1
        if span_start < prev_end:
            span_start = prev_end
        text_before = body[prev_end:span_start]
        if text_before:
            segments.append({"type": "text", "text": text_before})
        segments.append({"type": "calc", "expr": expr, "result": result})
        step_values.append(value)
        literals_all.extend(lits)
        prev_end = span_end
    tail = body[prev_end:]
    gold_str = format_number(gold)
    segments.append({"type": "text", "text": tail.rstrip() + "\n" + answer_line(gold_str)})
    # merge adjacent text segments
    merged: list[dict] = []
    for s in segments:
        if merged and s["type"] == "text" and merged[-1]["type"] == "text":
            merged[-1] = {"type": "text", "text": merged[-1]["text"] + s["text"]}
        else:
            merged.append(s)
    segments = merged

    texts = [s["text"] for s in segments if s["type"] == "text"]
    # the solution with every calculation replaced by a placeholder, minus the answer line
    outside = "".join(s["text"] if s["type"] == "text" else CALC_PLACEHOLDER for s in segments)
    outside = outside.rsplit("\n", 1)[0]
    if has_unannotated_arithmetic(outside) or lines_with_hidden_arithmetic(outside):
        return RewriteResult(False, "unannotated_arithmetic", segments, gold_str, flags)
    # replay: the calculator's value of the last calculation must be the gold answer
    if step_values[-1] != gold:
        return RewriteResult(False, "replay_fail", segments, gold_str, flags)
    flags["answer_is_last_step"] = step_values[-1] == gold
    flags["n_steps"] = len(step_values)
    stray = stray_numbers(question, texts[:-1] + [texts[-1].rsplit("\n", 1)[0]], step_values, literals_all)
    flags["stray_numbers"] = [format_number(v) for v in stray]
    if strict and stray:
        return RewriteResult(False, "stray_number", segments, gold_str, flags)
    return RewriteResult(True, None, segments, gold_str, flags)


def stray_numbers(question: str, texts: list[str], step_values, literals) -> list[Fraction]:
    """Numbers in solution text that come from neither the question nor a note."""
    allowed = {abs(v) for _, _, v in find_numbers(question)}
    qlow = question.lower()
    allowed |= {Fraction(v) for w, v in NUMBER_WORDS.items() if w in qlow}
    allowed |= {abs(v) for v in step_values} | set(literals)
    allowed |= {Fraction(1), Fraction(0), Fraction(100)}
    out = []
    for t in texts:
        for _, _, v in find_numbers(t):
            if abs(v) not in allowed:
                out.append(abs(v))
    return out


def gsm8k_id(split: str, idx: int) -> str:
    return f"gsm8k-{split}-{idx:05d}"


def load_gsm8k(raw_dir, split: str) -> list[dict]:
    """Read the parquet file from a ``snapshot_download`` of openai/gsm8k (config main)."""
    from pathlib import Path

    import pandas as pd

    files = sorted(Path(raw_dir).glob(f"main/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no GSM8K {split} parquet under {raw_dir}/main")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return [
        {"id": gsm8k_id(split, i), "question": q, "solution": a}
        for i, (q, a) in enumerate(zip(df["question"], df["answer"]))
    ]


def gold_answer(solution: str) -> str:
    v = parse_number(solution.rsplit("####", 1)[1].strip())
    return format_number(v)


def rewrite_all(rows: list[dict], strict: bool = True) -> tuple[list[dict], dict]:
    """Rewrite every row.  Returns (kept problems, report)."""
    from collections import Counter

    kept = []
    reasons: Counter = Counter()
    flag_tot: Counter = Counter()
    stray_problems = 0
    last_step = 0
    for r in rows:
        res = rewrite_solution(r["question"], r["solution"], strict=strict)
        for k, v in res.flags.items():
            if isinstance(v, (int, bool)) and not isinstance(v, bool):
                flag_tot[k] += v
        if not res.ok:
            reasons[res.reason] += 1
            continue
        if res.flags.get("stray_numbers"):
            stray_problems += 1
        if res.flags.get("answer_is_last_step"):
            last_step += 1
        kept.append(
            {
                "id": r["id"],
                "question": r["question"],
                "answer": res.answer,
                "segments": res.segments,
                "n_steps": res.flags["n_steps"],
                "stray_numbers": res.flags["stray_numbers"],
            }
        )
    n = len(rows)
    # the narrow rule from the proposal: an "a op b = c" with no note anywhere in it
    narrow = sum(bool(EQUATION_RE.search(ANN_RE.sub(CALC_PLACEHOLDER, r["solution"].rsplit("####", 1)[0]))) for r in rows)
    report = {
        "narrow_unannotated_equation_rate": narrow / n if n else 0.0,
        "n_input": n,
        "n_kept": len(kept),
        "kept_rate": len(kept) / n if n else 0.0,
        "dropped": dict(reasons),
        "dropped_rate": {k: v / n for k, v in reasons.items()},
        "calc_spans": dict(flag_tot),
        "kept_with_stray_numbers": stray_problems,
        "kept_answer_is_last_step": last_step,
    }
    return kept, report
