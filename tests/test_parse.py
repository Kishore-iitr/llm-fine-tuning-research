"""Answer parser."""
from __future__ import annotations

from fractions import Fraction

import pytest

from offload.eval.parse import is_correct, latex_to_number, parse_answer


@pytest.mark.parametrize(
    "text,value,source",
    [
        ("so 48+24 = 72\nAnswer: 72", 72, "answer_line"),
        ("Answer: $1,234.50", Fraction(123450, 100), "answer_line"),
        ("Answer: -3", -3, "answer_line"),
        ("Answer: 0.5 kg", Fraction(1, 2), "answer_line"),
        ("Answer: 3/4", Fraction(3, 4), "answer_line"),
        ("Answer: 25%", 25, "answer_line"),
        ("answer: 7", 7, "answer_line"),
        ("Answer: 5\nsome junk 99\nAnswer: 6", 6, "answer_line"),  # last Answer line wins
        ("She has 12 apples and eats 3, so 9 remain.", 9, "last_number"),
        ("<calc>48/2</calc><result>24</result> clips", 24, "last_number"),
        ("The result is \\boxed{\\frac{1}{2}}", Fraction(1, 2), "boxed"),
        ("Answer: \\boxed{42}", 42, "answer_line"),
        ("Answer: 1,000,000", 1_000_000, "answer_line"),
        ("Answer: .75", Fraction(3, 4), "answer_line"),
    ],
)
def test_parse(text, value, source):
    p = parse_answer(text)
    assert p.value == Fraction(value) and p.source == source


def test_unreadable():
    p = parse_answer("I do not know.")
    assert p.value is None and p.source is None and not p.readable


def test_is_correct_tolerance():
    assert is_correct("Answer: 72.00001", "72")[0]
    assert not is_correct("Answer: 72.001", "72")[0]
    assert is_correct("Answer: 1,234", "1234")[0]
    assert not is_correct("I give up", "5")[0]
    # the Answer line beats a later stray number
    assert is_correct("Answer: 10\n(checked with 3 methods)", "10")[0]


def test_math_answers():
    assert latex_to_number("\\frac{3}{4}") == Fraction(3, 4)
    assert latex_to_number("\\dfrac{-1}{2}") == Fraction(-1, 2)
    assert latex_to_number("-\\frac{1}{2}") == Fraction(-1, 2)
    assert is_correct("Answer: \\boxed{\\frac{3}{4}}", "\\frac34")[0]
    assert is_correct("Answer: \\boxed{(3, \\frac{\\pi}{2})}", "\\left( 3, \\frac{\\pi}{2} \\right)")[0]
    assert not is_correct("Answer: \\boxed{x+1}", "x+2")[0]
