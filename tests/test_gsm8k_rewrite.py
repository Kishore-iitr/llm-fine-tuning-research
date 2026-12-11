"""GSM8K rewriting: formats, filters, replay check, identical problem sets."""
from __future__ import annotations

import random
import re

import pytest

from offload.data.gsm8k import has_unannotated_arithmetic, restatement_value, rewrite_all, rewrite_solution
from offload.formats import render_problem
from offload.numfmt import find_numbers, parse_number
from offload.runtime.calc import calculate

NATALIA_Q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"
NATALIA = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"


def _render(res, fmt):
    return render_problem({"segments": res.segments, "answer": res.answer}, fmt)


def test_first_problem_all_formats():
    res = rewrite_solution(NATALIA_Q, NATALIA)
    assert res.ok, res.reason
    assert _render(res, "A").text == (
        "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in April and May.\nAnswer: 72"
    )
    b = _render(res, "B")
    assert b.text == (
        "Natalia sold <calc>48/2</calc><result>24</result> clips in May.\n"
        "Natalia sold <calc>48+24</calc><result>72</result> clips altogether in April and May.\nAnswer: 72"
    )
    assert [b.text[s:e] for s, e in b.runtime_spans] == ["<result>24</result>", "<result>72</result>"]
    assert _render(res, "A").runtime_spans == []


def test_dollar_and_runtime_format():
    q = "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?"
    s = "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.\n#### 10"
    res = rewrite_solution(q, s)
    assert res.ok
    assert _render(res, "B").text == (
        "Weng earns <calc>12/60</calc><result>0.2</result> per minute.\n"
        "Working 50 minutes, she earned <calc>0.2*50</calc><result>10</result>.\nAnswer: 10"
    )


def test_comma_repeat_consumed_and_result_once():
    q = "He makes 4500 a day for 5 days. How much?"
    s = "So he makes 4500*5=$<<4500*5=22500>>22,500\n#### 22500"
    res = rewrite_solution(q, s)
    assert res.ok, res.reason
    assert _render(res, "B").text == "So he makes <calc>4500*5</calc><result>22500</result>\nAnswer: 22500"
    assert _render(res, "A").text == "So he makes 4500*5 = 22500\nAnswer: 22500"


def test_note_values_use_runtime_format():
    q = "A 3 kg bag costs 98 per kg and 3400 bags. Total?"
    s = "the property costs 98*3400 = $<<98*3400=333200.00>>333,200.00\n#### 333200"
    res = rewrite_solution(q, s)
    assert res.ok, res.reason
    assert "<result>333200</result>" in _render(res, "B").text


@pytest.mark.parametrize(
    "solution,reason",
    [
        # unannotated a op b = c
        ("She has 5*7=$<<5*7=35>>35\nShe bought 4 tops so 20/4 = $5\n#### 5", "unannotated_arithmetic"),
        # unannotated with unit words
        ("Total 2000 cases + 500 cases = <<2000+500=2500>>2500 cases.\nThen 2500 cases - 50 cases = 2450 cases\n#### 2450", "unannotated_arithmetic"),
        # algebra outside notes
        ("Let x be pages.\n2x = 450 + 230\nx = <<680/2=340>>340\n#### 340", "unannotated_arithmetic"),
        # the gold answer is not what the calculations reach
        ("He has 5+3 = <<5+3=8>>8 apples.\nHe gives some away and has 6 left.\n#### 6", "replay_fail"),
        # a note whose result is wrong
        ("He has 5+3 = <<5+3=9>>9 apples.\n#### 9", "note_mismatch"),
        # a note that computes nothing (the arithmetic happened outside it)
        ("Born in 1999-25 = <<1974=1974>>1974\n#### 1974", "trivial_note"),
        ("No notes here, 3 apples.\n#### 3", "no_annotations"),
    ],
)
def test_filters(solution, reason):
    res = rewrite_solution("Some question with 5 and 7 and 3 and 1999 and 25 and 2000 and 500 and 50.", solution)
    assert not res.ok
    assert res.reason == reason


def test_restatement_values():
    assert restatement_value("2 liters * 20%") == parse_number("0.4")
    assert restatement_value("$3000/worker * 4 workers") == 12000
    assert restatement_value("12 x 2") == 24
    assert restatement_value("20 M&Ms - 12 M&Ms") == 8
    assert restatement_value("200(.40)") == 80
    assert restatement_value("hello") is None


def test_unannotated_detector():
    assert has_unannotated_arithmetic("so 20/4 = $5")
    assert has_unannotated_arithmetic("$40 − $4 = $36")
    assert not has_unannotated_arithmetic("He has 5 apples = a lot")


def _check_rewritten(p):
    a = render_problem(p, "A").text
    b = render_problem(p, "B")
    # every solution ends with one Answer line
    assert a.endswith(f"\nAnswer: {p['answer']}") and b.text.endswith(f"\nAnswer: {p['answer']}")
    assert a.count("Answer:") == 1
    # no GSM8K notes left; one result per calc
    assert "<<" not in a and "<<" not in b.text
    calcs = re.findall(r"<calc>(.*?)</calc><result>(.*?)</result>", b.text)
    assert len(calcs) == len(b.runtime_spans) == len([s for s in p["segments"] if s["type"] == "calc"])
    # replay: each expression evaluates to its result; the last one is the answer
    for expr, res in calcs:
        assert calculate(expr) == res
    assert calcs[-1][1] == p["answer"]
    # keep each result once: the value is not repeated right after </result>
    for m in re.finditer(r"<result>(.*?)</result>", b.text):
        after = b.text[m.end() : m.end() + 20]
        nm = re.match(r"[ \t]*\$?([\d,]+(?:\.\d+)?)", after)  # same line only
        if nm and parse_number(nm.group(1)) == parse_number(m.group(1)):
            # allowed only when it is a number from the question ("6 $10 bills" after a result 10)
            q_nums = {v for _, _, v in find_numbers(p.get("question", ""))}
            assert parse_number(nm.group(1)) in q_nums, b.text
    # A and B differ only inside calculations
    assert re.sub(r"<calc>(.*?)</calc><result>(.*?)</result>", r"\1 = \2", b.text) == a


def test_sample_of_real_gsm8k(gsm8k_raw):
    rng = random.Random(0)
    rows = rng.sample(gsm8k_raw, 400)
    kept, report = rewrite_all(rows)
    assert report["n_input"] == 400
    assert 0.6 < report["kept_rate"] < 0.95
    for p in kept:
        _check_rewritten(p)


def test_processed_pool_and_identical_problem_sets(data_dir):
    from offload.data.build import training_examples
    from offload.data.io import read_json, read_jsonl

    pool = read_jsonl(data_dir / "processed" / "gsm8k" / "pool.jsonl")
    for p in pool:
        _check_rewritten(p)
    splits = read_json(data_dir / "processed" / "gsm8k" / "splits.json")
    assert len(splits["recovery"]) == 1024 and len(splits["val"]) == 500
    assert not set(splits["recovery"]) & set(splits["train"])
    assert not set(splits["val"]) & set(splits["train"])
    ids = None
    for cond in ["A", "B", "Bp", "M-1", "M-5", "M-25", "M-50", "nA", "nB", "nBp"]:
        ex = training_examples("gsm8k", cond, data_dir)
        cur = [e["id"] for e in ex]
        ids = ids or cur
        assert cur == ids, cond
    # B and B' are byte-identical text
    b = training_examples("gsm8k", "B", data_dir)
    bp = training_examples("gsm8k", "Bp", data_dir)
    assert all(x["assistant"] == y["assistant"] and x["mask_runtime"] and not y["mask_runtime"] for x, y in zip(b, bp))
    # mixtures: exactly x% in A format
    for pct in (1, 5, 25, 50):
        m = training_examples("gsm8k", f"M-{pct}", data_dir)
        n_a = sum(e["fmt"] == "A" for e in m)
        assert n_a == round(len(m) * pct / 100)
    # recovery sets are nested and come from the held-out slice
    r16 = [e["id"] for e in training_examples("gsm8k", "recovery", data_dir, recovery_n=16)]
    r64 = [e["id"] for e in training_examples("gsm8k", "recovery", data_dir, recovery_n=64)]
    assert set(r16) <= set(r64) <= set(splits["recovery"])
