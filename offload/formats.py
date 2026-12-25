"""Trace formats.

A solved problem is stored once, as a list of *segments*:

    {"type": "text", "text": "Natalia sold "}
    {"type": "calc", "expr": "48/2", "result": "24"}
    {"type": "text", "text": " clips in May.\\n..."}

and rendered into each training condition:

    A   (mental)            ``48/2 = 24``                                   no runtime spans
    B   (calculator)        ``<calc>48/2</calc><result>24</result>``         value masked, tags trained
    Bw  (calculator)        same text as B                                   whole runtime span masked
    B'  (calculator, kept)  same text as B                                   runtime span kept in loss
    C   (program)           ```python ...``` + runtime output block           output block masked

Rendering returns the assistant text plus the character spans written by the
runtime (``RenderedTrace.runtime_spans``).  Whether those spans are masked is
decided by the condition (see :data:`CONDITIONS`), not by the text, so B, Bw and B'
have byte-identical text.

Why Bw exists: B trains the closing ``</result>`` but not the digits before it, so the only
thing B is ever trained to write after a digit is ``</result>``.  That may be why it closes
numbers too early when it has to write the value itself.  Bw masks everything the tool writes, tags included
(the usual practice, and what nB does), and gives no such signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CALC_OPEN, CALC_CLOSE = "<calc>", "</calc>"
RESULT_OPEN, RESULT_CLOSE = "<result>", "</result>"
PY_OPEN, PY_CLOSE = "```python\n", "\n```"
OUT_OPEN, OUT_CLOSE = "\n```output\n", "\n```\n"
ANSWER_PREFIX = "Answer: "


MASK_ALL = "all"  # Condition.mask_runtime: the whole runtime span, tags included


@dataclass(frozen=True)
class Condition:
    name: str
    fmt: str  # "A" | "B" | "C" | "native_A" | "native_B"
    # which runtime-written tokens get no loss: False none, True the value only, MASK_ALL the whole span
    mask_runtime: bool | str


CONDITIONS: dict[str, Condition] = {
    "A": Condition("A", "A", False),
    "B": Condition("B", "B", True),
    "Bw": Condition("Bw", "B", MASK_ALL),  # B with the whole tool output masked
    "Bp": Condition("Bp", "B", False),  # B-prime
    "C": Condition("C", "C", True),
    "nA": Condition("nA", "native_A", False),
    "nB": Condition("nB", "native_B", True),
    "nBp": Condition("nBp", "native_B", False),
}


def get_condition(name: str) -> Condition:
    aliases = {"B'": "Bp", "B′": "Bp", "Bprime": "Bp", "native_A": "nA", "native_B": "nB", "native_Bp": "nBp"}
    name = aliases.get(name, name)
    if name.startswith("M-") or name.startswith("M"):
        # mixtures are B with some problems in A format; masking follows each problem's format
        return Condition(name, "mix", True)
    return CONDITIONS[name]


@dataclass
class RenderedTrace:
    text: str
    runtime_spans: list[tuple[int, int]] = field(default_factory=list)
    # spans of the model-written arithmetic for analysis: (expr_start, expr_end, value_start, value_end)
    steps: list[dict] = field(default_factory=list)


def render_calc_step(expr: str, result: str, fmt: str) -> tuple[str, tuple[int, int] | None, dict]:
    """Render one calculation.  Returns (text, runtime span within text or None, positions)."""
    if fmt == "A":
        text = f"{expr} = {result}"
        pos = {"expr": (0, len(expr)), "value": (len(expr) + 3, len(text)), "read": len(expr) + 1}
        return text, None, pos
    if fmt == "B":
        call = f"{CALC_OPEN}{expr}{CALC_CLOSE}"
        res = f"{RESULT_OPEN}{result}{RESULT_CLOSE}"
        text = call + res
        e0 = len(CALC_OPEN)
        pos = {
            "expr": (e0, e0 + len(expr)),
            "value": (len(call) + len(RESULT_OPEN), len(call) + len(RESULT_OPEN) + len(result)),
            "read": len(call) - 1,  # last character of </calc>
        }
        return text, (len(call), len(text)), pos
    raise ValueError(f"unknown calc format {fmt}")


def render_segments(segments: list[dict], fmt: str) -> RenderedTrace:
    """Render A or B text from segments."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    steps: list[dict] = []
    off = 0
    for seg in segments:
        if seg["type"] == "text":
            parts.append(seg["text"])
            off += len(seg["text"])
        elif seg["type"] == "calc":
            t, span, pos = render_calc_step(seg["expr"], seg["result"], fmt)
            parts.append(t)
            if span is not None:
                spans.append((off + span[0], off + span[1]))
            steps.append(
                {
                    "expr": seg["expr"],
                    "result": seg["result"],
                    "expr_span": (off + pos["expr"][0], off + pos["expr"][1]),
                    "value_span": (off + pos["value"][0], off + pos["value"][1]),
                    "read_char": off + pos["read"],
                }
            )
            off += len(t)
        else:
            raise ValueError(f"unknown segment type {seg['type']}")
    return RenderedTrace("".join(parts), spans, steps)


def render_program(code: str, output: str, answer: str) -> RenderedTrace:
    """Condition C: one python block, the runtime's output block, the answer line."""
    model = f"{PY_OPEN}{code.strip(chr(10))}{PY_CLOSE}"
    runtime = f"{OUT_OPEN}{output.strip()}{OUT_CLOSE}"
    text = model + runtime + f"{ANSWER_PREFIX}{answer}"
    return RenderedTrace(text, [(len(model), len(model) + len(runtime))], [])


def render_problem(problem: dict, fmt: str) -> RenderedTrace:
    """Render a stored problem in format ``fmt`` ("A", "B" or "C")."""
    if fmt in ("A", "B"):
        return render_segments(problem["segments"], fmt)
    if fmt == "C":
        prog = problem.get("program")
        if not prog:
            raise KeyError(f"problem {problem.get('id')} has no program")
        return render_program(prog["code"], prog["output"], problem["answer"])
    raise ValueError(fmt)


def answer_line(answer: str) -> str:
    return f"{ANSWER_PREFIX}{answer}"
