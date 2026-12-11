"""System prompts.  Every condition (A, B, B', C, M-x%) trains and is tested with
the same tool prompt, so prompts are identical at test time; only the training
traces differ.  D3 swaps in :data:`NO_TOOLS_PROMPT`."""
from __future__ import annotations

TOOL_PROMPT = (
    "You are a helpful assistant that solves math word problems step by step.\n"
    "You have a calculator. To use it, write an arithmetic expression between <calc> and </calc>; "
    "the calculator then writes its value between <result> and </result>. "
    "It understands numbers, parentheses, + - * /, // (floor division), % (remainder) and ** (power).\n"
    "You can also run Python: write a ```python code block, and its printed output appears in an ```output block.\n"
    'End your solution with a line of the form "Answer: <number>".'
)

NO_TOOLS_PROMPT = (
    "You are a helpful assistant that solves math word problems step by step.\n"
    "No tools are available: there is no calculator and no Python interpreter. "
    "Do all arithmetic yourself, in plain text.\n"
    'End your solution with a line of the form "Answer: <number>".'
)

# Secondary format: Qwen's native function calling.  The tool schema goes in the
# chat template's ``tools`` argument; the system text drops the inline description.
NATIVE_PROMPT = (
    "You are a helpful assistant that solves math word problems step by step.\n"
    "You can call the calculator tool to evaluate arithmetic expressions.\n"
    'End your solution with a line of the form "Answer: <number>".'
)

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": (
            "Evaluate an arithmetic expression with numbers, parentheses, + - * /, // (floor division), "
            "% (remainder) and ** (power). Returns the value."
        ),
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "The expression, e.g. 48/2"}},
            "required": ["expression"],
        },
    },
}

# Fixed template arguments, so templates that print today's date (Llama 3) render
# the same text in training and at test time.
TEMPLATE_KWARGS = {"date_string": "26 Jul 2024"}


def system_prompt(deployment: str = "D1", native: bool = False) -> str:
    if deployment == "D3":
        return NO_TOOLS_PROMPT
    return NATIVE_PROMPT if native else TOOL_PROMPT
