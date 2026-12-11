"""Safe calculator: evaluates arithmetic with Python's ``ast``, never eval/exec.

Allowed: number literals, parentheses, unary + and -, and the binary operators
+ - * / // % **.  Arithmetic is exact (``fractions.Fraction``), so ``0.1+0.2``
is exactly ``0.3`` and ``48/2`` is ``24``.

Limits (all raise :class:`CalcError`):
  * expression length ``max_len`` characters and ``max_nodes`` AST nodes;
  * literals of at most ``max_digits`` digits;
  * ``**`` only with an integer exponent ``|e| <= max_exponent``;
  * every intermediate numerator / denominator at most ``max_bits`` bits;
  * a wall-clock budget of ``timeout`` seconds (checked at every node; with the
    caps above a call cannot run long, so no signals or threads are needed,
    which keeps this working on Windows).
"""
from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass
from fractions import Fraction

from offload.numfmt import format_number


class CalcError(ValueError):
    """The expression is not allowed or cannot be evaluated."""


@dataclass(frozen=True)
class CalcLimits:
    max_len: int = 256
    max_nodes: int = 128
    max_digits: int = 30
    max_exponent: int = 12
    max_bits: int = 256
    timeout: float = 1.0


DEFAULT_LIMITS = CalcLimits()

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: None,  # handled for zero check
    ast.FloorDiv: None,
    ast.Mod: None,
    ast.Pow: None,
}

# Thousands separators inside numbers ("1,000") are accepted and removed.
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def normalize_expression(expr: str) -> str:
    """Light normalisation of how people write arithmetic (unicode operators,
    thousands separators).  The result is plain Python arithmetic syntax."""
    s = expr.strip()
    s = (
        s.replace("×", "*")  # ×
        .replace("÷", "/")  # ÷
        .replace("−", "-")  # −
        .replace("–", "-")  # –
        .replace("^", "**")
    )
    s = _THOUSANDS.sub("", s)
    return s


def _check_size(v: Fraction, lim: CalcLimits) -> Fraction:
    if v.numerator.bit_length() > lim.max_bits or v.denominator.bit_length() > lim.max_bits:
        raise CalcError("number too large")
    return v


def evaluate(expr: str, limits: CalcLimits = DEFAULT_LIMITS) -> Fraction:
    """Evaluate ``expr`` exactly.  Raises :class:`CalcError` on anything else."""
    if not isinstance(expr, str):
        raise CalcError("expression must be a string")
    s = normalize_expression(expr)
    if not s:
        raise CalcError("empty expression")
    if len(s) > limits.max_len:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, ValueError) as e:  # ValueError: null bytes
        raise CalcError(f"syntax error: {e.__class__.__name__}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > limits.max_nodes:
        raise CalcError("expression too complex")
    deadline = time.perf_counter() + limits.timeout

    def ev(node) -> Fraction:
        if time.perf_counter() > deadline:
            raise CalcError("timeout")
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise CalcError("only numbers are allowed")
            src = ast.get_source_segment(s, node) or repr(v)
            digits = sum(ch.isdigit() for ch in src)
            if digits > limits.max_digits:
                raise CalcError("number literal too long")
            try:
                f = Fraction(src.replace("_", ""))
            except (ValueError, ZeroDivisionError):
                if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
                    raise CalcError("non-finite literal") from None
                f = Fraction(repr(v)) if isinstance(v, float) else Fraction(v)
            return _check_size(f, limits)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return ev(node.operand)
            raise CalcError("operator not allowed")
        if isinstance(node, ast.BinOp):
            op = type(node.op)
            if op not in _BINOPS:
                raise CalcError("operator not allowed")
            a = ev(node.left)
            b = ev(node.right)
            if op is ast.Pow:
                if b.denominator != 1:
                    raise CalcError("only whole-number exponents are allowed")
                e = b.numerator
                if abs(e) > limits.max_exponent:
                    raise CalcError("exponent too large")
                if a == 0 and e < 0:
                    raise CalcError("division by zero")
                # cheap size bound before computing the power
                if max(a.numerator.bit_length(), a.denominator.bit_length()) * abs(e) > limits.max_bits:
                    raise CalcError("number too large")
                r = a**e
            elif op in (ast.Div, ast.FloorDiv, ast.Mod):
                if b == 0:
                    raise CalcError("division by zero")
                if op is ast.Div:
                    r = a / b
                elif op is ast.FloorDiv:
                    r = Fraction(a // b)
                else:
                    r = a % b
            else:
                r = _BINOPS[op](a, b)
            return _check_size(Fraction(r), limits)
        raise CalcError(f"{type(node).__name__} not allowed")

    return ev(tree)


def calculate(expr: str, limits: CalcLimits = DEFAULT_LIMITS) -> str:
    """Evaluate and format in the runtime number format (``'24'``, ``'0.2'``)."""
    return format_number(evaluate(expr, limits))


def count_operations(expr: str) -> int:
    """Number of binary operators in ``expr`` (used for operation-count filters)."""
    tree = ast.parse(normalize_expression(expr), mode="eval")
    return sum(isinstance(n, ast.BinOp) for n in ast.walk(tree))
