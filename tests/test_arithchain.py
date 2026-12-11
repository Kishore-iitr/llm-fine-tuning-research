"""ArithChain generator."""
from __future__ import annotations

import re
from collections import Counter

from offload.data.arithchain import generate_minimal_pairs, generate_set
from offload.formats import render_problem
from offload.runtime.calc import calculate
from offload.runtime.sandbox import run_program


def test_chains_are_valid():
    probs = generate_set(300, [2, 3, 4, 5, 6], seed=3)
    ops = Counter()
    for p in probs:
        assert 2 <= p["n_steps"] <= 6
        b = render_problem(p, "B").text
        calcs = re.findall(r"<calc>(.*?)</calc><result>(.*?)</result>", b)
        assert len(calcs) == p["n_steps"]
        prev = None
        for expr, res in calcs:
            assert calculate(expr) == res
            m = re.fullmatch(r"(\d+)(\*\*|//|[-+*/%])(\d+)", expr)
            assert m, expr
            a, op, x = m.groups()
            ops[op] += 1
            if prev is not None:
                assert a == prev  # each result feeds the next step
            if op != "**":
                assert len(x) == p["digits"]  # fresh operand has the band's digit count
            prev = res
        assert calcs[-1][1] == p["answer"]
        a_text = render_problem(p, "A").text
        assert a_text.endswith(f"Answer: {p['answer']}")
        # no result restated in prose: each result appears in the A text only as written and reused
        for _, res in calcs[:-1]:
            assert a_text.count(res) >= 2
    assert set(ops) >= {"+", "-", "*", "/", "//", "%"}


def test_programs_run_and_print_answer():
    for p in generate_set(8, [3, 4], seed=11):
        r = run_program(p["program"]["code"])
        assert r.ok, r.stderr
        assert r.stdout.strip() == p["answer"] == p["program"]["output"]
        c = render_problem(p, "C")
        assert c.text.startswith("```python\n") and c.text.endswith(f"Answer: {p['answer']}")
        assert c.text[c.runtime_spans[0][0] : c.runtime_spans[0][1]] == f"\n```output\n{p['answer']}\n```\n"


def test_minimal_pairs():
    pairs = generate_minimal_pairs(100, seed=5)
    for pr in pairs:
        p1, p2 = pr["problems"]
        b1, b2 = render_problem(p1, "B").text, render_problem(p2, "B").text
        e1 = re.findall(r"<calc>(.*?)</calc>", b1)[pr["target_step"]]
        e2 = re.findall(r"<calc>(.*?)</calc>", b2)[pr["target_step"]]
        a, x = pr["operands"]
        assert e1 == f"{a}{pr['ops'][0]}{x}" and e2 == f"{a}{pr['ops'][1]}{x}"
        assert pr["ops"][0] != pr["ops"][1] and pr["results"][0] != pr["results"][1]
        # the solution prefix before the swapped calculation is identical
        i1, i2 = b1.index(e1), b2.index(e2)
        assert b1[:i1] == b2[:i2]


def test_deterministic():
    assert generate_set(20, [3], seed=1) == generate_set(20, [3], seed=1)
