"""Safe AST calculator."""
from __future__ import annotations

import inspect
import time
from fractions import Fraction

import pytest

from offload.numfmt import find_numbers, format_number, numbers_equal, parse_number
from offload.runtime import calc
from offload.runtime.calc import CalcError, CalcLimits, calculate, count_operations, evaluate


@pytest.mark.parametrize(
    "expr,want",
    [
        ("48/2", "24"),
        ("48+24", "72"),
        ("12/60", "0.2"),
        ("0.2*50", "10"),
        ("100-50-30-15", "5"),
        ("80/100*10", "8"),
        ("20000*.8", "16000"),
        ("0.1+0.2", "0.3"),
        ("10/3", "3.333333"),
        ("2/3", "0.666667"),
        ("-5+3", "-2"),
        ("(3+4)*2", "14"),
        ("7//2", "3"),
        ("-7//2", "-4"),
        ("7%3", "1"),
        ("2**10", "1024"),
        ("2**-2", "0.25"),
        ("1,000*3", "3000"),
        ("3 × 4", "12"),
        ("12 ÷ 4", "3"),
        ("10 − 4", "6"),
        ("2^3", "8"),
        ("333200.00", "333200"),
        ("+5", "5"),
        ("1e3/4", "250"),
    ],
)
def test_values(expr, want):
    assert calculate(expr) == want


def test_exact_fractions():
    assert evaluate("1/3*3") == 1
    assert evaluate("0.1*3") == Fraction(3, 10)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "open('x')",
        "a+1",
        "x",
        "().__class__",
        "(1).real",
        "[1,2]",
        "{1:2}",
        "lambda: 1",
        "'abc'",
        "True+1",
        "1j*2",
        "1 if 1 else 2",
        "1<2",
        "1 and 2",
        "1&2",
        "1<<200",
        "~1",
        "[x for x in range(3)]",
        "f'{1}'",
        "1;2",
        "import os",
        "",
        "   ",
        "1/0",
        "5//0",
        "5%0",
        "0**-1",
        "2**0.5",
        "2**100",
        "9"*40,
        "10**10**10",
        "(" * 200 + "1" + ")" * 200,
        "1+" * 200 + "1",
    ],
)
def test_rejects(expr):
    with pytest.raises(CalcError):
        evaluate(expr)


def test_number_size_cap():
    with pytest.raises(CalcError):
        evaluate("99999999999999999999*99999999999999999999*99999999999999999999*999999999999999999*9999999999999999999", CalcLimits(max_bits=128))


def test_no_eval_or_exec_in_source():
    import re

    src = inspect.getsource(calc)
    # the builtins eval/exec/compile must never be called (re.compile is fine)
    assert not re.search(r"(?<![\w.])(eval|exec|compile)\(", src)


def test_fast_and_bounded():
    t = time.perf_counter()
    for _ in range(200):
        try:
            evaluate("9**12*9**12*9**12*9**12")
        except CalcError:
            pass
    assert time.perf_counter() - t < 1.0


def test_timeout_budget_respected():
    with pytest.raises(CalcError, match="timeout"):
        evaluate("1+2+3+4+5+6+7+8", CalcLimits(timeout=-1.0))


def test_count_operations():
    assert count_operations("48/2") == 1
    assert count_operations("100-50-30-15") == 3
    assert count_operations("7") == 0


@pytest.mark.parametrize(
    "value,want",
    [(Fraction(24), "24"), (Fraction(1, 5), "0.2"), (Fraction(-3), "-3"), (Fraction(10, 3), "3.333333"),
     (0.5, "0.5"), (Fraction(9999999, 10000000), "1"), (Fraction(-1, 10**9), "0"), ("1,234.50", "1234.5")],
)
def test_format_number(value, want):
    assert format_number(value) == want


@pytest.mark.parametrize(
    "text,want",
    [("1,234.50", Fraction(246900, 200)), ("$12", 12), ("-3", -3), (".5", Fraction(1, 2)), ("5.", 5),
     ("−7", -7), ("$-5", -5), ("1,23", None), ("abc", None), ("", None), ("1.2.3", None)],
)
def test_parse_number(text, want):
    assert parse_number(text) == (None if want is None else Fraction(want))


def test_find_numbers_and_equal():
    assert [v for _, _, v in find_numbers("He had $1,200 and 3.5 kg, then -4.")] == [1200, Fraction(7, 2), -4]
    assert [v for _, _, v in find_numbers("10-5")] == [10, 5]
    assert numbers_equal("72", 72.00001)
    assert not numbers_equal("72", 72.001)
