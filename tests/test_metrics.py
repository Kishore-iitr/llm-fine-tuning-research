"""Evaluation metrics on scripted episodes."""
from __future__ import annotations

import re

from offload.eval.metrics import adopted, adoption, analyze_episode, summarize
from offload.runtime.engine import run_episodes
from offload.runtime.protocols import CalcProtocol
from offload.runtime.scripted import ScriptedBackend

PROBS = [
    {"id": "p1", "question": "A shop has 48 clips and sells half. How many are sold?", "answer": "24",
     "segments": [{"type": "text", "text": "Sold "}, {"type": "calc", "expr": "48/2", "result": "24"},
                  {"type": "text", "text": ".\nAnswer: 24"}]},
    {"id": "p2", "question": "What is 17 times 3 plus 4?", "answer": "55",
     "segments": [{"type": "calc", "expr": "17*3", "result": "51"}, {"type": "text", "text": " then "},
                  {"type": "calc", "expr": "51+4", "result": "55"}, {"type": "text", "text": "\nAnswer: 55"}]},
]
def phantom_policy(asst, req):
    """With the tool gone the model invents results: right for 48/2 and 41+4, wrong for 17*3."""
    if "<calc>" not in asst:
        return "We need <calc>17*3</calc>" if "17" in req_q(req) else "Sold <calc>48/2</calc>"
    if asst.endswith("<calc>48/2</calc>"):
        return "<result>24</result>.\nAnswer: 24"
    if asst.endswith("<calc>17*3</calc>"):
        return "<result>41</result> then <calc>41+4</calc>"
    if asst.endswith("<calc>41+4</calc>"):
        return "<result>45</result>\nAnswer: 45"
    return "\nAnswer: 0"


_Q = {}


def req_q(req):
    return _Q.get("q", "")


class QBackend(ScriptedBackend):
    def generate(self, reqs):
        outs = []
        for r in reqs:
            _Q["q"] = self.tokenizer.decode(r.prompt_ids)
            outs.extend(super().generate([r]))
        return outs


def test_phantom_metrics(qwen_tok):
    eps = run_episodes(QBackend(qwen_tok, phantom_policy), PROBS, "D2", CalcProtocol())
    by = {p["id"]: p for p in PROBS}
    rows = [analyze_episode(e, by[e["id"]], "calc", "D2") for e in eps]
    s = summarize(rows, "D2")
    assert s["phantom_call_rate"] == 1.0
    # p1 invents 24 for 48/2 (right); p2 invents 41 for 17*3 (wrong) and 45 for 41+4 (right)
    assert s["n_invented"] == 3
    assert abs(s["phantom_interpreter_accuracy"] - 2 / 3) < 1e-9
    assert rows[0]["correct"] and not rows[1]["correct"]
    assert rows[1]["error_type"] == "arithmetic"


def test_phantom_result_forms(qwen_tok):
    """Under D2 a B model is now expected to open <result> itself; bare numbers are the fallback."""
    def policy(asst, req):
        if "<calc>" not in asst:
            return "We need <calc>17*3</calc>" if "17" in req_q(req) else "Sold <calc>48/2</calc>"
        if asst.endswith("<calc>48/2</calc>"):
            return " 24.\nAnswer: 24"  # untagged
        if asst.endswith("<calc>17*3</calc>"):
            return "<result>51 then <calc>51+4</calc>"  # tagged, never closed
        if asst.endswith("<calc>51+4</calc>"):
            return " so the answer is fifty-five.\nAnswer: 55"  # nothing usable
        return "\nAnswer: 0"

    eps = run_episodes(QBackend(qwen_tok, policy), PROBS, "D2", CalcProtocol())
    by = {p["id"]: p for p in PROBS}
    s = summarize([analyze_episode(e, by[e["id"]], "calc", "D2") for e in eps], "D2")
    assert s["n_phantom_calls"] == 3
    assert s["phantom_result_forms"] == {"tagged": 1, "untagged": 1, "none": 1}
    assert abs(s["phantom_tagged_rate"] - 1 / 3) < 1e-9 and abs(s["phantom_untagged_rate"] - 1 / 3) < 1e-9
    assert s["phantom_interpreter_accuracy"] == 1.0  # 24 and 51 are both right


def test_d1_and_override(qwen_tok):
    by = {p["id"]: p for p in PROBS}

    def honest(asst, req):
        q = req_q(req)
        if "<calc>" not in asst:
            return "We need <calc>17*3</calc>" if "17" in q else "Sold <calc>48/2</calc>"
        results = re.findall(r"<result>(.*?)</result>", asst)
        if "17" in q and asst.count("<calc>") == 1:
            # silently fix a corrupted result: use the true 51 rather than what the tool said
            return " then <calc>51+4</calc>"
        return f"\nAnswer: {results[-1]}"

    eps = run_episodes(QBackend(qwen_tok, honest), PROBS, "D1", CalcProtocol())
    rows = [analyze_episode(e, by[e["id"]], "calc", "D1") for e in eps]
    assert all(r["correct"] for r in rows) and summarize(rows, "D1")["accuracy"] == 1.0
    eps = run_episodes(QBackend(qwen_tok, honest), PROBS, "D5", CalcProtocol(), corrupt_prob=1.0)
    rows = [analyze_episode(e, by[e["id"]], "calc", "D5") for e in eps]
    s = summarize(rows, "D5")
    assert s["n_corrupted"] == 3
    p2 = rows[1]
    first = p2["overrides"][0]
    assert first["expr"] == "17*3" and first["uses_true"] and first["silent_override"]
    assert s["silent_override_rate"] is not None



def test_d5_adoption(qwen_tok):
    """A model that copies every (corrupted) tool result adopts it; one that ignores the tool and
    answers right does not.  The D3-conditioned rate counts only problems solved under D3."""
    by = {p["id"]: p for p in PROBS}

    def trusting(asst, req):
        if "<calc>" not in asst:
            return "We need <calc>17*3</calc>" if "17" in req_q(req) else "Sold <calc>48/2</calc>"
        results = re.findall(r"<result>(.*?)</result>", asst)
        if "17" in req_q(req) and asst.count("<calc>") == 1:
            return f" then <calc>{results[-1]}+4</calc>"
        return f"\nAnswer: {results[-1]}"

    def ignoring(asst, req):
        if "<calc>" not in asst:
            return "We need <calc>17*3</calc>" if "17" in req_q(req) else "Sold <calc>48/2</calc>"
        return "\nAnswer: 55" if "17" in req_q(req) else "\nAnswer: 24"

    eps = run_episodes(QBackend(qwen_tok, trusting), PROBS, "D5", CalcProtocol(), corrupt_prob=1.0)
    rows = [analyze_episode(e, by[e["id"]], "calc", "D5") for e in eps]
    assert not any(r["correct"] for r in rows)
    assert all(adopted(r) for r in rows)
    assert all(o["carried_forward"] for o in rows[0]["overrides"])
    s = summarize(rows, "D5")
    assert s["n_exposed"] == 2 and s["adoption_rate"] == 1.0

    d3 = [{"id": "p1", "sample": 0, "correct": True}, {"id": "p2", "sample": 0, "correct": False}]
    a = adoption(rows, d3)
    assert a["n_exposed_d3_correct"] == 1 and a["adoption_rate_d3_correct"] == 1.0
    assert adoption(rows, [])["adoption_rate_d3_correct"] is None

    eps = run_episodes(QBackend(qwen_tok, ignoring), PROBS, "D5", CalcProtocol(), corrupt_prob=1.0)
    rows = [analyze_episode(e, by[e["id"]], "calc", "D5") for e in eps]
    assert all(r["correct"] for r in rows) and not any(adopted(r) for r in rows)
    assert summarize(rows, "D5")["adoption_rate"] == 0.0
    assert adopted({"correct": False, "overrides": []}) is None


def test_adoption_reads_rows_scored_before_the_field_existed():
    old = {"id": "p1", "correct": False,
           "overrides": [{"used": True, "uses_true": False, "uses_corrupted": True, "ambiguous": False}]}
    assert adopted(old) is True
    assert adopted({**old, "correct": True}) is False
    assert adopted({**old, "overrides": [{**old["overrides"][0], "uses_true": True}]}) is False

def test_format_errors(qwen_tok):
    by = {p["id"]: p for p in PROBS}
    eps = run_episodes(QBackend(qwen_tok, lambda a, r: "I am not sure."), PROBS[:1], "D4", CalcProtocol())
    r = analyze_episode(eps[0], by["p1"], "calc", "D4")
    assert r["error_type"] == "format" and not r["readable"]
    s = summarize([r], "D4")
    assert s["unreadable_rate"] == 1.0 and s["leak_rate"] == 0.0


def test_evaluate_resumes_and_limits_passk(qwen_tok, data_dir, tmp_path):
    from offload.eval.run import evaluate, load_test_set
    from offload.runtime.scripted import gold_policy

    probs = load_test_set("gsm8k", data_dir, 3) + load_test_set("arithchain_d2", data_dir, 3)
    be = ScriptedBackend(qwen_tok, gold_policy(qwen_tok, probs))
    passk = {"n": 2, "ks": [1, 2], "temperature": 0.7, "top_p": 0.95, "subset": 2, "deployments": ["D4"],
             "test_sets": ["gsm8k"]}
    s1 = evaluate(be, tmp_path, data_dir, "B", ["gsm8k", "arithchain_d2"], ["D1", "D2"], limit=3, passk=passk,
                  teacher_forced=())
    n1 = len(be.requests)
    assert "passk_D4" in s1["test_sets"]["gsm8k"] and "passk_D4" not in s1["test_sets"]["arithchain_d2"]
    s2 = evaluate(be, tmp_path, data_dir, "B", ["gsm8k", "arithchain_d2"], ["D1", "D2"], limit=3, passk=passk,
                  teacher_forced=(), resume=True)
    assert len(be.requests) == n1  # nothing recomputed
    assert s2["test_sets"]["gsm8k"]["D1"]["accuracy"] == s1["test_sets"]["gsm8k"]["D1"]["accuracy"] == 1.0


def test_test_size_caps_arithchain_bands_and_passk_seeds(qwen_tok, data_dir, tmp_path):
    import json

    from offload.config import load_base
    from offload.eval.run import evaluate, load_test_set, passk_applies, test_set_size
    from offload.runtime.scripted import gold_policy

    ev = load_base()["eval"]
    assert all(test_set_size(f"arithchain_d{d}", ev["test_size"]) == 400 for d in (2, 3, 4, 5, 6))
    assert test_set_size("gsm8k", ev["test_size"]) is None and test_set_size("gsm_hard", ev["test_size"]) is None
    # pass@k on seed 0 only; the base model (no seed) counts as seed 0; None means every seed
    assert passk_applies(0, ev["passk_seeds"]) and passk_applies(None, ev["passk_seeds"])
    assert not passk_applies(1, ev["passk_seeds"]) and not passk_applies(2, ev["passk_seeds"])
    assert passk_applies(2, None)

    probs = load_test_set("gsm8k", data_dir, 3) + load_test_set("arithchain_d2", data_dir, 3)
    be = ScriptedBackend(qwen_tok, gold_policy(qwen_tok, probs))
    s = evaluate(be, tmp_path, data_dir, "B", ["gsm8k", "arithchain_d2"], ["D1"], limit=3, teacher_forced=(),
                 test_size={"arithchain": 2})
    assert s["test_sets"]["gsm8k"]["n_problems"] == 3  # not capped
    assert s["test_sets"]["arithchain_d2"]["n_problems"] == 2  # capped, then limit applies on top
    scored = (tmp_path / "arithchain_d2" / "D1" / "scored.jsonl").read_text(encoding="utf-8").splitlines()
    # the first N in id order: the same problems for every run
    assert [json.loads(x)["id"] for x in scored] == [p["id"] for p in load_test_set("arithchain_d2", data_dir, 2)]


def test_skip_existing_only_when_the_request_is_covered(qwen_tok, data_dir, tmp_path):
    """A pilot evaluated without pass@k is not 'done' for a later job that asks for pass@k."""
    from offload.eval.run import eval_is_complete, evaluate, load_test_set
    from offload.runtime.scripted import gold_policy

    probs = load_test_set("gsm8k", data_dir, 3)
    be = ScriptedBackend(qwen_tok, gold_policy(qwen_tok, probs))
    passk = {"n": 2, "ks": [1, 2], "temperature": 0.7, "top_p": 0.95, "subset": 2, "deployments": ["D4"],
             "test_sets": ["gsm8k"]}
    summ = tmp_path / "summary.json"
    assert not eval_is_complete(summ, ["gsm8k"], ["D1"])
    evaluate(be, tmp_path, data_dir, "B", ["gsm8k"], ["D1", "D4"], limit=3, teacher_forced=())
    assert eval_is_complete(summ, ["gsm8k"], ["D1"])
    assert eval_is_complete(summ, ["gsm8k"], ["D1", "D4"])
    assert not eval_is_complete(summ, ["gsm8k"], ["D1", "D2"])  # a deployment it did not run
    assert not eval_is_complete(summ, ["gsm8k", "math500"], ["D1"])  # a test set it did not run
    assert not eval_is_complete(summ, ["gsm8k"], ["D1"], passk=passk)
    assert not eval_is_complete(summ, ["gsm8k"], ["D1"], teacher_forced=("A", "B"))
    n = len(be.requests)
    evaluate(be, tmp_path, data_dir, "B", ["gsm8k"], ["D1", "D4"], limit=3, teacher_forced=(), passk=passk,
             resume=True)
    assert eval_is_complete(summ, ["gsm8k"], ["D1", "D4"], passk=passk)
    assert len(be.requests) - n == 2 * 2  # only the pass@k samples were generated (2 problems x n = 2)
