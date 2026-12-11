"""ArithChain: synthetic word problems built as arithmetic chains.

* 2-6 steps, one operation per step; each step uses the previous result and a
  fresh operand, so every result feeds the next step and no result is restated
  in prose.
* Fresh operands (and the starting value) have exactly ``digits`` digits.
* Operations: ``+ - * /`` (exact division only), ``//``, ``%`` and a small ``**``
  (exponent 2 or 3 on a small base).  Weights are configurable.
* Every calculation is annotated, so there is no unannotated arithmetic.
* Problems are stored as segments (see :mod:`offload.formats`), so the A, B,
  B' and C renderings follow the same rules as GSM8K.  C programs are written
  directly (one variable per step), no LLM needed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from offload.formats import answer_line
from offload.numfmt import format_number
from offload.runtime.calc import calculate

DEFAULT_OP_WEIGHTS = {"+": 1.0, "-": 1.0, "*": 1.0, "/": 1.0, "//": 0.5, "%": 0.5, "**": 0.25}

ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]


@dataclass(frozen=True)
class Domain:
    name: str
    noun: str  # "store"
    unit: str  # "items"
    unit_one: str  # "item"
    verb: str  # "stocks"
    verb_base: str  # "stock"


DOMAINS = [
    Domain("shopping", "store", "items", "item", "stocks", "stock"),
    Domain("travel", "truck", "km", "km", "drives", "drive"),
    Domain("stock", "warehouse", "units", "unit", "holds", "hold"),
    Domain("recipes", "batch", "grams of flour", "gram of flour", "uses", "use"),
]

# question sentences: {cur}/{prev} are entities ("the second store"), {x} the operand
OP_TEMPLATES = {
    "+": "{Cur} {verb} {x} more {unit} than {prev}.",
    "-": "{Cur} {verb} {x} fewer {unit} than {prev}.",
    "*": "{Cur} {verb} {x} times as many {unit} as {prev}.",
    "/": "{Cur} {verb} one of {x} equal parts of the {unit} of {prev}.",
    "//": "{Cur} {verb} one {unit_one} for every full group of {x} {unit} of {prev}.",
    "%": "{Cur} {verb} the {unit} left over when the {unit} of {prev} are put into groups of {x}.",
    "**": "{Cur} {verb} the number of {unit} of {prev} raised to the power {x}.",
}


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def _rand_digits(rng: random.Random, d: int) -> int:
    return rng.randint(10 ** (d - 1), 10**d - 1)


def _divisors_with_digits(v: int, d: int, rng: random.Random, tries: int = 400) -> int | None:
    """A divisor of v with exactly d digits (not v itself), or None."""
    lo, hi = 10 ** (d - 1), 10**d - 1
    if v < lo * 2:
        return None
    # direct search over a random window is cheap for the sizes used here
    cands = []
    limit = min(hi, v // 2)
    if limit - lo <= 20000:
        cands = [x for x in range(lo, limit + 1) if v % x == 0]
    else:
        # sample quotients: v // q has d digits when q in [v//hi, v//lo]
        qlo, qhi = max(2, v // hi), v // lo
        if qhi - qlo <= 20000:
            cands = [v // q for q in range(qlo, qhi + 1) if v % q == 0 and lo <= v // q <= hi]
        else:
            for _ in range(tries):
                x = rng.randint(lo, limit)
                if v % x == 0:
                    cands.append(x)
    cands = [x for x in cands if x != v]
    return rng.choice(cands) if cands else None


def apply_op(v: int, op: str, x: int) -> int:
    if op == "+":
        return v + x
    if op == "-":
        return v - x
    if op == "*":
        return v * x
    if op == "/":
        assert v % x == 0
        return v // x
    if op == "//":
        return v // x
    if op == "%":
        return v % x
    if op == "**":
        return v**x
    raise ValueError(op)


def choose_step(rng: random.Random, v: int, d: int, weights: dict[str, float], max_value: int):
    """Pick (op, operand) valid for current value v.  Returns None if nothing fits."""
    ops = [o for o, w in weights.items() if w > 0]
    for _ in range(30):
        op = rng.choices(ops, weights=[weights[o] for o in ops])[0]
        if op == "/":
            x = _divisors_with_digits(v, d, rng)
            if x is None or v // x < 2:
                continue
        elif op == "**":
            x = rng.choice([2, 3])
            if v > 99 or v < 2 or v**x > max_value:
                continue
        else:
            x = _rand_digits(rng, d)
            if op == "-" and v - x <= 0:
                continue
            if op in ("//", "%") and x >= v:
                continue
            if op == "%" and v % x == 0:
                continue
            if op == "//" and v // x < 2:
                continue
        r = apply_op(v, op, x)
        if r <= 0 or r > max_value:
            continue
        return op, x, r
    return None


def generate_problem(rng: random.Random, n_steps: int, digits: int, weights=None, pid: str = "", domain=None) -> dict:
    """One chain of ``n_steps`` operations with ``digits``-digit operands."""
    weights = weights or DEFAULT_OP_WEIGHTS
    max_value = 10 ** (2 * digits + 2)
    for _attempt in range(200):
        dom = domain or rng.choice(DOMAINS)
        v0 = _rand_digits(rng, digits)
        steps = []
        v = v0
        ok = True
        for _ in range(n_steps):
            c = choose_step(rng, v, digits, weights, max_value)
            if c is None:
                ok = False
                break
            op, x, r = c
            steps.append((op, v, x, r))
            v = r
        if ok:
            return build_problem(dom, v0, steps, pid, digits)
    raise RuntimeError("could not generate a chain")


def _entity(dom: Domain, i: int) -> str:
    return f"the {ORDINALS[i]} {dom.noun}"


def build_problem(dom: Domain, v0: int, steps: list[tuple], pid: str, digits: int) -> dict:
    first = _entity(dom, 0)
    q = [f"{_cap(first)} {dom.verb} {v0} {dom.unit}."]
    segments: list[dict] = []
    for i, (op, a, x, r) in enumerate(steps):
        prev, cur = _entity(dom, i), _entity(dom, i + 1)
        q.append(
            OP_TEMPLATES[op].format(
                Cur=_cap(cur), cur=cur, prev=prev, x=x, unit=dom.unit, unit_one=dom.unit_one, verb=dom.verb
            )
        )
        expr = f"{a}{op}{x}"
        assert calculate(expr) == format_number(r), (expr, r)
        segments.append({"type": "text", "text": f"{_cap(cur)} {dom.verb} "})
        segments.append({"type": "calc", "expr": expr, "result": format_number(r)})
        segments.append({"type": "text", "text": f" {dom.unit}.\n"})
    last = _entity(dom, len(steps))
    q.append(f"How many {dom.unit} does {last} {dom.verb_base}?")
    segments.append({"type": "text", "text": answer_line(format_number(steps[-1][3]))})
    merged: list[dict] = []
    for s in segments:
        if merged and s["type"] == "text" and merged[-1]["type"] == "text":
            merged[-1] = {"type": "text", "text": merged[-1]["text"] + s["text"]}
        else:
            merged.append(s)
    return {
        "id": pid,
        "question": " ".join(q),
        "answer": format_number(steps[-1][3]),
        "segments": merged,
        "n_steps": len(steps),
        "digits": digits,
        "ops": [s[0] for s in steps],
        "domain": dom.name,
        "program": make_program(dom, v0, steps),
    }


def make_program(dom: Domain, v0: int, steps: list[tuple]) -> dict:
    """Condition C: one variable per step, the step's words as a comment."""
    names = [f"{dom.noun}_{i + 1}" for i in range(len(steps) + 1)]
    lines = [f"{names[0]} = {v0}  # {_entity(dom, 0)}"]
    for i, (op, _a, x, _r) in enumerate(steps):
        # exact division is written // so the program prints 3, not 3.0
        py_op = "//" if op == "/" else op
        lines.append(f"{names[i + 1]} = {names[i]} {py_op} {x}  # {_entity(dom, i + 1)}")
    lines.append(f"print({names[-1]})")
    return {"code": "\n".join(lines), "output": format_number(steps[-1][3]), "n_ops": len(steps)}


def generate_set(n: int, digits_choices, steps_range=(2, 6), seed: int = 0, prefix: str = "arith", weights=None) -> list[dict]:
    rng = random.Random(seed)
    out, seen = [], set()
    i = 0
    while len(out) < n:
        d = rng.choice(list(digits_choices))
        k = rng.randint(*steps_range)
        p = generate_problem(rng, k, d, weights, pid=f"{prefix}-{i:06d}")
        i += 1
        if p["question"] in seen:
            continue
        seen.add(p["question"])
        out.append(p)
    return out


PAIR_OPS = ["+", "-", "*", "//", "%"]


def generate_minimal_pairs(n_pairs: int, digits_choices=(3, 4, 5), seed: int = 0, prefix_steps=(0, 1)) -> list[dict]:
    """Operation-swap minimal pairs: identical prefix and operands, different operator
    at the target (last) step, e.g. ``347+28`` vs ``347*28``.  Each record holds both
    problems; ``target_step`` indexes the swapped calculation."""
    rng = random.Random(seed)
    pairs = []
    k = 0
    while len(pairs) < n_pairs:
        d = rng.choice(list(digits_choices))
        dom = rng.choice(DOMAINS)
        n_pre = rng.choice(list(prefix_steps))
        v0 = _rand_digits(rng, d)
        v = v0
        pre = []
        ok = True
        for _ in range(n_pre):
            c = choose_step(rng, v, d, {"+": 1, "-": 1, "*": 1}, 10 ** (2 * d + 2))
            if c is None:
                ok = False
                break
            op, x, r = c
            pre.append((op, v, x, r))
            v = r
        if not ok:
            continue
        x = _rand_digits(rng, d)
        valid = []
        for op in PAIR_OPS:
            if op == "-" and v - x <= 0:
                continue
            if op in ("//", "%") and (x >= v or v % x == 0 or v // x < 2):
                continue
            valid.append(op)
        if len(valid) < 2:
            continue
        op1, op2 = rng.sample(valid, 2)
        probs = []
        for op in (op1, op2):
            steps = pre + [(op, v, x, apply_op(v, op, x))]
            probs.append(build_problem(dom, v0, steps, f"pair-{k:05d}-{op}", d))
        if probs[0]["answer"] == probs[1]["answer"]:
            continue
        pairs.append(
            {
                "id": f"pair-{k:05d}",
                "digits": d,
                "operands": [v, x],
                "ops": [op1, op2],
                "results": [probs[0]["answer"], probs[1]["answer"]],
                "target_step": n_pre,
                "problems": probs,
            }
        )
        k += 1
    return pairs
