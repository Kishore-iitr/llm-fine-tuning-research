"""Token positions of each gold calculation, for caching and patching.

The gold trace is encoded exactly as in training (prompt, then model and runtime
segments tokenised separately), so the activations are those of the training
distribution.  For each calculation step we record:

* ``read``: the token holding ``=`` (format A) or the last token of ``</calc>``
  (formats B, B'): the last position before the value is written (A) or returned (B).
* ``operands``: the last token of each numeric literal in the expression (controls).
* ``lens``: the token just before the value's first token; its next-token
  prediction is the value's first token (``lens_target``).
* ``after``: the first token after the value (the value is in context: positive control).

Because the model is causal, one forward pass over the full trace gives the
state at every prefix.
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field

from offload.formats import render_problem
from offload.masking import Segment, encode_segments, render_prompt
from offload.prompts import TOOL_PROMPT
from offload.runtime.calc import normalize_expression

OPERAND_RE = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")
OP_NAMES = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**"}


@dataclass
class StepPos:
    problem: str
    step: int
    fmt: str
    expr: str
    value: str
    op: str | None
    operand_values: list[str]
    read: int
    operands: list[int]
    lens: int
    lens_target: int
    after: int | None
    group: str = ""  # cross-validation group (the problem, or the minimal pair)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def top_op(expr: str) -> str | None:
    try:
        node = ast.parse(normalize_expression(expr), mode="eval").body
    except SyntaxError:
        return None
    return OP_NAMES.get(type(node.op)) if isinstance(node, ast.BinOp) else None


def token_at(offsets: list[tuple[int, int]], char: int) -> int:
    for i, (a, b) in enumerate(offsets):
        if a <= char < b:
            return i
    raise ValueError(f"no token covers character {char}")


def encode_trace(tokenizer, problem: dict, fmt: str, system: str = TOOL_PROMPT):
    """Encode prompt + gold trace; returns (Encoded, RenderedTrace, assistant offset)."""
    tr = render_problem(problem, fmt)
    prompt = render_prompt(tokenizer, system, problem["question"])
    segs = [Segment(prompt, "prompt")]
    pos = 0
    for a, b in tr.runtime_spans:
        segs += [Segment(tr.text[pos:a], "model"), Segment(tr.text[a:b], "runtime")]
        pos = b
    segs.append(Segment(tr.text[pos:], "model"))
    return encode_segments(tokenizer, segs), tr, len(prompt)


def step_positions(tokenizer, problem: dict, fmt: str, system: str = TOOL_PROMPT, group: str | None = None):
    """``(input_ids, [StepPos, ...])`` for one problem.  ``fmt`` is "A" or "B" (B' uses B's text)."""
    fmt = "B" if fmt in ("B", "Bp") else fmt
    enc, tr, off = encode_trace(tokenizer, problem, fmt, system)
    steps = []
    for k, st in enumerate(tr.steps):
        e0, e1 = st["expr_span"]
        v0, v1 = st["value_span"]
        read = token_at(enc.offsets, off + st["read_char"])
        ops = [token_at(enc.offsets, off + e0 + m.end() - 1) for m in OPERAND_RE.finditer(st["expr"])]
        first = token_at(enc.offsets, off + v0)
        after = token_at(enc.offsets, off + v1) if off + v1 < len(enc.text) else None
        steps.append(StepPos(
            problem=problem["id"], step=k, fmt=fmt, expr=st["expr"], value=st["result"], op=top_op(st["expr"]),
            operand_values=[m.group(0) for m in OPERAND_RE.finditer(st["expr"])], read=read, operands=ops,
            lens=first - 1, lens_target=enc.input_ids[first], after=after, group=group or problem["id"],
        ))
    return enc.input_ids, steps


def prefix_ids(tokenizer, problem: dict, fmt: str, step: int, system: str = TOOL_PROMPT) -> list[int]:
    """Tokens of the gold trace up to and including the read position of ``step``
    (``... 48/2 =`` for A, ``... <calc>48/2</calc>`` for B): the D2 continuation point."""
    ids, steps = step_positions(tokenizer, problem, fmt, system)
    return ids[: steps[step].read + 1]
