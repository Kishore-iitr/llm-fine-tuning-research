"""Answer parsing.

``parse_answer`` reads the last ``Answer:`` line; if there is none it falls back
to the last number in the text.  Numbers may carry ``$``, thousands
separators, a sign, decimals, a trailing ``%`` or a simple fraction ``a/b``.
LaTeX answers (MATH-500) are read from ``\\boxed{}`` too, and ``\\frac{a}{b}``
is understood.  A text with no readable number is *unreadable* (value None).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from offload.numfmt import numbers_equal, parse_number

_NUM = r"-?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\$?\s*\.\d+"
ANSWER_LINE_RE = re.compile(r"Answer\s*[:：]\s*(?P<rest>[^\n]*)", re.IGNORECASE)
NUMBER_RE = re.compile(rf"(?<![\w.])(?P<num>{_NUM})(?:\s*/\s*(?P<den>\d+)(?![\d.]))?")


@dataclass
class Parsed:
    value: Fraction | None
    source: str | None  # "answer_line" | "boxed" | "last_number" | None
    raw: str | None = None

    @property
    def readable(self) -> bool:
        return self.value is not None or self.raw is not None


def _to_value(num: str, den: str | None = None) -> Fraction | None:
    v = parse_number(num.replace(" ", ""))
    if v is None:
        return None
    if den:
        d = int(den)
        if d == 0:
            return None
        v = v / d
    return v


def latex_to_number(s: str) -> Fraction | None:
    t = s.strip().strip("$").strip()
    t = re.sub(r"\\(?:left|right|,|!|;|\s)", "", t)
    t = t.replace("\\%", "").replace("%", "").replace("^\\circ", "").replace("^{\\circ}", "")
    t = re.sub(r"\\text\{[^}]*\}", "", t).strip()
    m = re.fullmatch(r"(-)?\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", t) or re.fullmatch(r"(-)?\\[dt]?frac(\d)(\d)", t)
    if m:
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return -v if m.group(1) else v
    m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", t)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    return parse_number(t)


def _boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    start = j
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[start : j - 1] if depth == 0 else None


def parse_answer(text: str) -> Parsed:
    lines = list(ANSWER_LINE_RE.finditer(text))
    if lines:
        rest = lines[-1].group("rest")
        b = _boxed(rest)
        if b is not None:
            v = latex_to_number(b)
            return Parsed(v, "answer_line", b)
        nums = list(NUMBER_RE.finditer(rest))
        if nums:
            m = nums[0]
            return Parsed(_to_value(m.group("num"), m.group("den")), "answer_line", m.group(0))
        lv = latex_to_number(rest)
        if lv is not None:
            return Parsed(lv, "answer_line", rest.strip())
        if rest.strip():
            return Parsed(None, "answer_line", rest.strip())
    b = _boxed(text)
    if b is not None:
        return Parsed(latex_to_number(b), "boxed", b)
    nums = list(NUMBER_RE.finditer(text))
    if nums:
        m = nums[-1]
        return Parsed(_to_value(m.group("num"), m.group("den")), "last_number", m.group(0))
    return Parsed(None, None, None)


def normalize_latex(s: str) -> str:
    t = s.strip().strip("$").strip().rstrip(".")
    t = re.sub(r"\\(?:left|right|displaystyle|,|!|;)", "", t)
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = t.replace("dfrac", "frac").replace("tfrac", "frac").replace(" ", "")
    return t


def is_correct(text: str, gold: str, tol: float = 1e-4) -> tuple[bool, Parsed]:
    """Numeric match within ``tol``; for non-numeric (LaTeX) golds, a normalised string match."""
    p = parse_answer(text)
    g = latex_to_number(gold) if not isinstance(gold, (int, float, Fraction)) else Fraction(gold)
    if g is None:
        g = parse_number(str(gold))
    if g is not None:
        return (p.value is not None and numbers_equal(p.value, g, tol)), p
    return (p.raw is not None and normalize_latex(p.raw) == normalize_latex(str(gold))), p
