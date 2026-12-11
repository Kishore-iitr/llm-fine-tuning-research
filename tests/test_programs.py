"""Condition-C program filter (generation itself runs on the GPU)."""
from __future__ import annotations

from offload.data.programs import build_messages, extract_code, validate_program
from offload.formats import render_problem

P = {
    "id": "gsm8k-train-00000",
    "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "answer": "72",
    "segments": [
        {"type": "text", "text": "Natalia sold "}, {"type": "calc", "expr": "48/2", "result": "24"},
        {"type": "text", "text": " clips in May.\nNatalia sold "}, {"type": "calc", "expr": "48+24", "result": "72"},
        {"type": "text", "text": " clips altogether in April and May.\nAnswer: 72"},
    ],
}

GOOD = "april = 48  # sold in April\nmay = april / 2  # half as many in May\ntotal = april + may  # altogether\nprint(int(total))"


def test_valid_program_and_c_trace():
    reply = f"Here you go:\n```python\n{GOOD}\n```"
    rec = validate_program(extract_code(reply), P)
    assert rec["valid"], rec
    assert rec["n_ops"] == 2 == rec["gold_n_ops"] and rec["output"] == "72"
    c = render_problem({**P, "program": {"code": rec["code"], "output": rec["output"]}}, "C")
    assert c.text == f"```python\n{GOOD}\n```\n```output\n72\n```\nAnswer: 72"
    assert c.text[c.runtime_spans[0][0]:c.runtime_spans[0][1]] == "\n```output\n72\n```\n"


def test_operation_count_filter():
    one_line = "print(48 + 48 / 2)"  # 2 ops: within tolerance
    assert validate_program(one_line, P)["valid"]
    padded = "a = 48\nb = a / 2\nc = a + b\nd = c * 1 + 0 - 0 * 1\nprint(int(d))"  # 6 ops vs 2
    rec = validate_program(padded, P)
    assert not rec["valid"] and rec["reason"] == "op_count"
    lazy = "print(72)"  # 0 ops vs 2
    assert validate_program(lazy, P)["reason"] == "op_count"


def test_rejections():
    assert validate_program("print(48 + 23)", P)["reason"] == "wrong_output"
    assert validate_program("import os\nprint(72)", P)["reason"] == "import"
    assert validate_program("x = input()\nprint(72)", P)["reason"] == "call:input"
    assert validate_program("while True:\n    pass", P)["reason"] == "control_flow"
    assert validate_program("print(1)\nprint(72)", P)["reason"] == "print_count"
    assert validate_program("print(1/0)", P)["reason"].startswith("run_")
    assert extract_code("no code here") is None
    assert extract_code("```python\na=1\n```\n```python\nb=2\n```") is None


def test_prompt_contains_gold_steps():
    msgs = build_messages(P)
    assert "48/2 = 24" in msgs[1]["content"] and "Answer:" not in msgs[1]["content"]
