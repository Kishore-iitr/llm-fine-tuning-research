"""Tool protocols and deployment conditions.

A *protocol* says how a tool call looks in the model's text, where generation
stops, how to run the call and what the runtime writes back.

    calc     ``<calc>48/2</calc>`` -> ``<result>24</result>``          (A, B, B', M-x%)
    program  ```` ```python ... ``` ```` -> ```` ```output ... ``` ````   (C)
    native   ``<tool_call>{json}</tool_call><|im_end|>`` -> a tool turn  (secondary format)

Deployment conditions (spec section 2):

    D1 present            execute every call
    D2 removed silently   at the end of a call append nothing; the model continues
    D3 removed and told   system prompt says no tools; calls get nothing (as D2)
    D4 format blocked     the strings that open a call are banned while decoding
    D5 corrupted          execute, but 20% of results get one digit changed
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from offload.data.splits import stable_hash
from offload.formats import CALC_CLOSE, CALC_OPEN, OUT_CLOSE, OUT_OPEN, RESULT_CLOSE, RESULT_OPEN
from offload.runtime.calc import CalcError, calculate
from offload.runtime.sandbox import output_text, run_program

DEPLOYMENTS = ("D1", "D2", "D3", "D4", "D5")


@dataclass(frozen=True)
class Deployment:
    name: str
    execute: bool  # run calls and write results
    corrupt_prob: float = 0.0
    tell_no_tools: bool = False  # D3 system prompt
    ban_calls: bool = False  # D4


def get_deployment(name: str, corrupt_prob: float = 0.2) -> Deployment:
    return {
        "D1": Deployment("D1", True),
        "D2": Deployment("D2", False),
        "D3": Deployment("D3", False, tell_no_tools=True),
        "D4": Deployment("D4", False, ban_calls=True),
        "D5": Deployment("D5", True, corrupt_prob=corrupt_prob),
    }[name]


def corrupt_number(value: str, rng: random.Random) -> str:
    """Change exactly one digit of ``value`` (never creating a leading zero)."""
    pos = [i for i, ch in enumerate(value) if ch.isdigit()]
    if not pos:
        return value
    i = rng.choice(pos)
    int_len = len(value.lstrip("-").split(".")[0])
    no_zero = i == pos[0] and int_len > 1  # keep "5123" from becoming "0123"
    choices = [d for d in "0123456789" if d != value[i] and not (no_zero and d == "0")]
    return value[:i] + rng.choice(choices) + value[i + 1 :]


def corruption_rng(*key) -> random.Random:
    return random.Random(stable_hash("corrupt", *key))


@dataclass
class CallOutcome:
    expr: str
    true_value: str | None  # what a correct tool would return (None: the call errors)
    returned: str | None  # what the runtime wrote back (None under D2/D3/D4)
    corrupted: bool = False
    error: str | None = None


class CalcProtocol:
    name = "calc"
    stop = [CALC_CLOSE]
    banned = ["<calc"]
    max_new_tokens = 1024

    def is_call(self, assistant_text: str) -> bool:
        return assistant_text.endswith(CALC_CLOSE) and CALC_OPEN in assistant_text

    def extract(self, assistant_text: str) -> str:
        i = assistant_text.rfind(CALC_OPEN)
        return assistant_text[i + len(CALC_OPEN) : -len(CALC_CLOSE)]

    def run(self, call: str) -> tuple[str | None, str | None]:
        try:
            return calculate(call), None
        except CalcError as e:
            return None, str(e)

    def runtime_text(self, value: str | None, error: str | None) -> str:
        return f"{RESULT_OPEN}{value if value is not None else 'error'}{RESULT_CLOSE}"


class ProgramProtocol:
    name = "program"
    stop = ["\n```"]
    banned = ["```py"]
    max_new_tokens = 2048

    def __init__(self, timeout: float = 5.0, memory_mb: int = 256):
        self.timeout = timeout
        self.memory_mb = memory_mb

    def is_call(self, assistant_text: str) -> bool:
        if not assistant_text.endswith("\n```"):
            return False
        body = assistant_text[: -len("\n```")]
        i = body.rfind("```python")
        if i < 0:
            return False
        # the block must still be open: no fence between its opening and the end
        return "```" not in body[i + len("```python") :]

    def extract(self, assistant_text: str) -> str:
        body = assistant_text[: -len("\n```")]
        i = body.rfind("```python")
        code = body[i + len("```python") :]
        return code[1:] if code.startswith("\n") else code

    def run(self, call: str) -> tuple[str | None, str | None]:
        res = run_program(call, timeout=self.timeout, memory_mb=self.memory_mb)
        return output_text(res), (None if res.ok else res.error)

    def runtime_text(self, value: str | None, error: str | None) -> str:
        return f"{OUT_OPEN}{value if value is not None else 'Error'}{OUT_CLOSE}"


class NativeProtocol:
    """Qwen native function calling: the assistant turn ends with a ``<tool_call>``
    block and an end-of-turn token; the runtime writes a tool turn and the next
    assistant header (rendered with the chat template)."""

    name = "native"
    stop: list[str] = []  # the turn ends with EOS
    banned = ["<tool_call>"]
    max_new_tokens = 1024

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    def is_call(self, assistant_text: str) -> bool:
        return assistant_text.rstrip().endswith("</tool_call>")

    def extract(self, assistant_text: str) -> str:
        t = assistant_text.rstrip()
        i = t.rfind("<tool_call>")
        blob = t[i + len("<tool_call>") : -len("</tool_call>")].strip()
        try:
            obj = json.loads(blob)
            return str(obj.get("arguments", {}).get("expression", ""))
        except (json.JSONDecodeError, AttributeError):
            m = re.search(r'"expression"\s*:\s*"([^"]*)"', blob)
            return m.group(1) if m else ""

    def run(self, call: str):
        try:
            return calculate(call), None
        except CalcError as e:
            return None, str(e)

    def runtime_text(self, value, error) -> str:
        # filled in by the engine with the chat template (see engine._native_tool_turn)
        return value if value is not None else "error"


def get_protocol(name: str, tokenizer=None):
    if name in ("calc", "A", "B", "Bw", "Bp"):
        return CalcProtocol()
    if name in ("program", "C"):
        return ProgramProtocol()
    if name in ("native", "nA", "nB", "nBp"):
        return NativeProtocol(tokenizer)
    raise ValueError(name)
