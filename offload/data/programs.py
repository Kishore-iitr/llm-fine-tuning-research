"""Condition C programs for GSM8K (generated on the GPU by Qwen2.5-Coder-7B-Instruct).

The coder model gets the question and the gold steps and writes one variable
per gold step.  A program is kept only if it
  * is a single python block with no input(), file, network or process access,
  * runs in the sandbox and prints the gold answer, and
  * uses the same number of arithmetic operations as the gold solution, +-1
    (the operation-count filter), so C differs from B in how much is
    offloaded, not in the plan.
"""
from __future__ import annotations

import ast
import re

from offload.formats import render_problem
from offload.numfmt import find_numbers, numbers_equal, parse_number
from offload.runtime.calc import count_operations
from offload.runtime.sandbox import run_program

CODER_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"

SYSTEM = "You are a careful Python programmer."
PROMPT = """Rewrite the gold solution of this math word problem as a short Python program.

Rules:
- One assignment per gold calculation, in the same order, computing exactly that calculation.
- Name each variable after what it holds, and put the words of that step in a comment.
- Use only numbers that appear in the problem or the gold solution, and earlier variables.
- No imports, functions, loops or input(). End with print(<the final variable>).
- Reply with only the program, in a single ```python block.

Problem:
{question}

Gold solution:
{steps}
"""

FORBIDDEN_CALLS = {"input", "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "breakpoint", "exit", "quit"}
ALLOWED_CALLS = {"print", "round", "int", "float", "abs", "min", "max", "sum"}


def gold_steps_text(problem: dict) -> str:
    text = render_problem(problem, "A").text
    return text.rsplit("\nAnswer:", 1)[0]


def gold_n_ops(problem: dict) -> int:
    return sum(count_operations(s["expr"]) for s in problem["segments"] if s["type"] == "calc")


def build_messages(problem: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT.format(question=problem["question"], steps=gold_steps_text(problem))},
    ]


def extract_code(reply: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    if len(blocks) != 1:
        return None
    return blocks[0].strip("\n")


def program_n_ops(code: str) -> int:
    tree = ast.parse(code)
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            n += 1
        elif isinstance(node, ast.AugAssign):
            n += 1
    return n


def static_check(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "import"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.While, ast.For)):
            return "control_flow"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return "dunder"
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name in FORBIDDEN_CALLS or name not in ALLOWED_CALLS:
                return f"call:{name}"
    prints = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"]
    if len(prints) != 1:
        return "print_count"
    return None


def validate_program(code: str | None, problem: dict, op_tolerance: int = 1, timeout: float = 5.0) -> dict:
    rec = {"id": problem["id"], "code": code, "valid": False, "reason": None, "output": None,
           "n_ops": None, "gold_n_ops": gold_n_ops(problem)}
    if code is None:
        rec["reason"] = "no_single_block"
        return rec
    bad = static_check(code)
    if bad:
        rec["reason"] = bad
        return rec
    rec["n_ops"] = program_n_ops(code)
    res = run_program(code, timeout=timeout)
    if not res.ok:
        rec["reason"] = f"run_{res.error}"
        return rec
    out = res.stdout.strip()
    rec["output"] = out
    nums = find_numbers(out)
    if len(nums) != 1 or not numbers_equal(nums[0][2], parse_number(problem["answer"])):
        rec["reason"] = "wrong_output"
        return rec
    if abs(rec["n_ops"] - rec["gold_n_ops"]) > op_tolerance:
        rec["reason"] = "op_count"
        return rec
    rec["valid"] = True
    return rec
