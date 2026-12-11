"""Number parsing and the runtime's canonical number format.

Every number the calculator writes, and every number the rewritten training
traces write in its place, goes through :func:`format_number`, so tool results
look the same in training and at test time.

Format rules (GSM8K style):
  * whole numbers are written without a decimal point: ``24``, ``-3``;
  * other values are written as decimals rounded to ``DECIMALS`` places with
    trailing zeros removed: ``0.2``, ``3.333333``;
  * no thousands separators, no currency signs, no exponent notation.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction

DECIMALS = 6

# A number as it may appear in free text: optional sign, optional $, digits with
# optional thousands separators, optional decimal part.  ".5" is accepted.
NUMBER_RE = re.compile(
    r"(?<![\w.])"  # not glued to a word or another number
    r"(?P<sign>[-−])?\$?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?![\d])"
)


def to_fraction(value) -> Fraction:
    """Exact conversion of int / float / str / Fraction / Decimal to Fraction."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a number")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        # repr gives the shortest string that round-trips, so 0.1 -> 1/10.
        return Fraction(repr(value))
    if isinstance(value, Decimal):
        return Fraction(value)
    if isinstance(value, str):
        parsed = parse_number(value)
        if parsed is None:
            raise ValueError(f"not a number: {value!r}")
        return parsed
    raise TypeError(f"unsupported number type {type(value)}")


def format_number(value, decimals: int = DECIMALS) -> str:
    """Canonical runtime format (see module docstring)."""
    f = to_fraction(value)
    if f.denominator == 1:
        return str(f.numerator)
    with localcontext() as ctx:
        ctx.prec = 200
        d = Decimal(f.numerator) / Decimal(f.denominator)
        q = d.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN)
    if q == q.to_integral_value():
        s = str(int(q))
    else:
        s = format(q, "f").rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s


def parse_number(text: str) -> Fraction | None:
    """Parse one number written in text (``1,234.50``, ``$12``, ``-3``, ``.5``).

    Returns ``None`` if ``text`` (after stripping spaces) is not exactly one number.
    """
    s = text.strip().replace("−", "-")
    neg = False
    if s.startswith("-"):
        neg = True
        s = s[1:].lstrip()
    if s.startswith("$"):
        s = s[1:]
    if s.startswith("-") and not neg:  # "$-5"
        neg = True
        s = s[1:]
    if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+", s):
        return None
    s = s.replace(",", "")
    if s.endswith("."):
        s = s[:-1]
    f = Fraction(s)
    return -f if neg else f


def find_numbers(text: str) -> list[tuple[int, int, Fraction]]:
    """All numbers in ``text`` as (start, end, value), left to right."""
    out = []
    for m in NUMBER_RE.finditer(text):
        num = m.group("num").replace(",", "")
        val = Fraction(num)
        if m.group("sign"):
            val = -val
        out.append((m.start(), m.end(), val))
    return out


def numbers_equal(a, b, tol: float = 1e-4) -> bool:
    """Numeric match used for answers: ``|a - b| <= tol`` (absolute, exact arithmetic)."""
    fa, fb = to_fraction(a), to_fraction(b)
    return abs(fa - fb) <= to_fraction(tol)
