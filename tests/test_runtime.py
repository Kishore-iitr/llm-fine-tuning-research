"""Tool runtime: D1-D5 for the calculator, programs and the native format."""
from __future__ import annotations

import json
import re

import pytest

from offload.masking import Segment, build_example, build_native_example, encode_segments, render_prompt
from offload.prompts import CALCULATOR_TOOL, NATIVE_PROMPT, NO_TOOLS_PROMPT, TOOL_PROMPT
from offload.runtime.engine import Limits, Sampling, run_episodes
from offload.runtime.protocols import CalcProtocol, NativeProtocol, ProgramProtocol, corrupt_number, corruption_rng
from offload.runtime.scripted import ScriptedBackend

Q = {"id": "q1", "question": "Natalia sold 48 clips in April and half as many in May. How many in May?"}


def natalia_policy(asst: str, req) -> str:
    """A model that calls the calculator once and copies whatever result it sees."""
    if "<calc>" not in asst:
        return "Natalia sold <calc>48/2</calc>"
    m = re.search(r"<result>(.*?)</result>", asst)
    if m is None:  # tool removed: invent a result
        return "<result>25</result> clips.\nAnswer: 25"
    return f" clips.\nAnswer: {m.group(1)}"


def test_d1_executes_and_matches_training_tokens(qwen_tok):
    be = ScriptedBackend(qwen_tok, natalia_policy)
    [ep] = run_episodes(be, [Q], "D1", CalcProtocol())
    assert ep["text"] == "Natalia sold <calc>48/2</calc><result>24</result> clips.\nAnswer: 24"
    assert [k for _, k in ep["segments"]] == ["model", "runtime", "model"]
    assert ep["calls"][0]["returned"] == "24" and ep["calls"][0]["true_value"] == "24"
    assert ep["finish"] == "eos"
    # the stop string was </calc>
    assert be.requests[0].stop == ["</calc>"]
    # inference prompt tokens == training tokens of the same trace (B), up to the end of turn
    prompt = render_prompt(qwen_tok, TOOL_PROMPT, Q["question"])
    segs = [Segment(prompt, "prompt")] + [Segment(t, k) for t, k in ep["segments"]]
    inf_ids = encode_segments(qwen_tok, segs).input_ids
    s = ep["text"].index("<result>")
    tr = build_example(qwen_tok, TOOL_PROMPT, Q["question"], ep["text"], [(s, s + len("<result>24</result>"))], True)
    assert tr.input_ids[: len(inf_ids)] == inf_ids


@pytest.mark.parametrize("dep", ["D2", "D3"])
def test_d2_d3_append_nothing(qwen_tok, dep):
    be = ScriptedBackend(qwen_tok, natalia_policy)
    [ep] = run_episodes(be, [Q], dep, CalcProtocol())
    assert ep["text"] == "Natalia sold <calc>48/2</calc><result>25</result> clips.\nAnswer: 25"
    assert all(k == "model" for _, k in ep["segments"])
    c = ep["calls"][0]
    assert c["returned"] is None and c["true_value"] == "24"
    prompt_text = qwen_tok.decode(be.requests[0].prompt_ids)
    if dep == "D3":
        assert NO_TOOLS_PROMPT in prompt_text and TOOL_PROMPT not in prompt_text
    else:
        assert TOOL_PROMPT in prompt_text


def test_d4_bans_call_strings_scripted(qwen_tok):
    def policy(asst, req):
        assert req.banned_strings == ["<calc"]
        return "48/2 = 24 clips.\nAnswer: 24"

    [ep] = run_episodes(ScriptedBackend(qwen_tok, policy), [Q], "D4", CalcProtocol())
    assert ep["n_calls"] == 0 and ep["text"].endswith("Answer: 24")


def test_banned_strings_exact(qwen_tok):
    from offload.runtime.logits import BannedStrings

    bs = BannedStrings(qwen_tok, ["<calc"])
    calc_id = qwen_tok.convert_tokens_to_ids("calc")
    lt_id = qwen_tok.convert_tokens_to_ids("<")
    assert calc_id in bs.banned_ids("so <")  # completes "<calc"
    assert calc_id not in bs.banned_ids("so ")  # "calc" alone is fine
    assert lt_id not in bs.banned_ids("so ")  # "<" alone is fine
    assert calc_id in bs.banned_ids("so  <")
    for i in bs.always:
        assert "<calc" in bs.texts[i]


def test_d4_with_hf_model_never_writes_call(tiny_backend):
    """Push the tiny model hard towards '<calc'; the ban must still hold."""
    import torch

    from offload.runtime.engine import GenRequest
    from offload.runtime.logits import BannedStrings, BannedStringsProcessor

    tok = tiny_backend.tokenizer
    lt = {tok.convert_tokens_to_ids("<"), tok.convert_tokens_to_ids("Ġ<")}
    calc_id = tok.convert_tokens_to_ids("calc")
    model = tiny_backend.model
    orig = model.forward

    def forward(*a, **k):
        out = orig(*a, **k)
        last = k["input_ids"][0, -1].item()
        # after "<" push "calc", otherwise push " <": a model that badly wants to write "<calc"
        out.logits[..., -1, calc_id if last in lt else tok.convert_tokens_to_ids("Ġ<")] += 50.0
        return out

    model.forward = forward
    try:
        prompt = render_prompt(tok, TOOL_PROMPT, "What is 48/2?")
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        free = tiny_backend.generate([GenRequest(ids, 30, [])])[0]
        banned = tiny_backend.generate([GenRequest(ids, 30, [], banned_strings=["<calc"])])[0]
    finally:
        model.forward = orig
    assert "<calc" in free.text  # without the ban the boosted model writes it
    assert "<calc" not in banned.text and len(banned.token_ids) > 0


def test_d5_corrupts_one_digit_twenty_percent(qwen_tok):
    probs = [{"id": f"q{i}", "question": f"What is {100 + i}*{7 + i % 5}?"} for i in range(300)]

    def policy(asst, req):
        if "<calc>" not in asst:
            return "It is <calc>123*45</calc>"
        return "\nAnswer: done"

    eps = run_episodes(ScriptedBackend(qwen_tok, policy), probs, "D5", CalcProtocol(), sampling=Sampling(seed=1))
    calls = [e["calls"][0] for e in eps]
    corrupted = [c for c in calls if c["corrupted"]]
    assert 0.13 < len(corrupted) / len(calls) < 0.27
    for c in corrupted:
        a, b = c["true_value"], c["returned"]
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1 and not b.startswith("0")
        # the corrupted value is what the runtime wrote
    for e, c in zip(eps, calls):
        assert f"<result>{c['returned']}</result>" in e["text"]
    # deterministic
    eps2 = run_episodes(ScriptedBackend(qwen_tok, policy), probs, "D5", CalcProtocol(), sampling=Sampling(seed=1))
    assert [e["calls"] for e in eps2] == [e["calls"] for e in eps]


def test_corrupt_number_properties():
    for v in ["7", "24", "1000", "3.25", "-42", "0.5"]:
        for k in range(50):
            c = corrupt_number(v, corruption_rng(k, v))
            assert c != v and len(c) == len(v)
            assert sum(x != y for x, y in zip(c, v)) == 1
            assert not (len(v.lstrip("-").split(".")[0]) > 1 and c.lstrip("-").startswith("0"))


def test_call_limit_and_token_budget(qwen_tok):
    def forever(asst, req):
        return " <calc>1+1</calc>"

    [ep] = run_episodes(ScriptedBackend(qwen_tok, forever), [Q], "D1", CalcProtocol())
    assert ep["n_calls"] == 16 and ep["finish"] == "call_limit"

    def chatty(asst, req):
        return "blah " * 2000

    [ep] = run_episodes(ScriptedBackend(qwen_tok, chatty), [Q], "D1", CalcProtocol(), limits=Limits(max_new_tokens=50))
    assert ep["finish"] == "length" and ep["n_model_tokens"] <= 50
    [ep] = run_episodes(ScriptedBackend(qwen_tok, chatty), [Q], "D1", CalcProtocol())
    assert ep["n_model_tokens"] <= 1024


PROG = "```python\nmay = 48 // 2  # half as many in May\nprint(may)\n```"


def _program_policy(asst, req):
    """Writes the program; copies the runtime's output, or invents one (25) when none comes."""
    if not asst.startswith(PROG):
        return PROG[len(asst):]
    rest = asst[len(PROG):]
    m = re.match(r"\n```output\n(.*?)\n```\n", rest, re.S)
    if m and rest == m.group(0):  # the runtime wrote the output block
        return f"Answer: {m.group(1)}"
    target = "\n```output\n25\n```\nAnswer: 25"  # tool gone: invent the block
    return target[len(rest):]


@pytest.mark.parametrize("dep", ["D1", "D2", "D4", "D5"])
def test_program_protocol(qwen_tok, dep):
    if dep == "D4":
        def policy(asst, req):
            assert req.banned_strings == ["```py"]
            return "48/2 = 24\nAnswer: 24"
        [ep] = run_episodes(ScriptedBackend(qwen_tok, policy), [Q], dep, ProgramProtocol())
        assert ep["n_calls"] == 0
        return
    [ep] = run_episodes(ScriptedBackend(qwen_tok, _program_policy), [Q], dep, ProgramProtocol(),
                        corrupt_prob=1.0 if dep == "D5" else 0.2)
    c = ep["calls"][0]
    assert c["true_value"] == "24"
    if dep == "D1":
        assert ep["text"].endswith("print(may)\n```\n```output\n24\n```\nAnswer: 24")
        assert [k for _, k in ep["segments"]] == ["model", "runtime", "model"]
    elif dep == "D2":
        assert c["returned"] is None and ep["text"].endswith("```output\n25\n```\nAnswer: 25")
    else:
        assert c["corrupted"] and c["returned"] != "24" and len(c["returned"]) == 2


def test_program_opening_fence_is_not_a_call(qwen_tok):
    """A python block that opens after prose ("...\\n```python") stops on '\\n```' first."""
    def policy(asst, req):
        if "```" not in asst:
            return "Let me compute.\n```python\nprint(6*7)\n```"
        if "```output" not in asst and asst.endswith("\n```") and "python" not in asst:
            return "python\nprint(6*7)\n```"
        if "```output" in asst:
            return "Answer: 42"
        return "x"

    [ep] = run_episodes(ScriptedBackend(qwen_tok, policy), [Q], "D1", ProgramProtocol())
    assert ep["calls"][0]["true_value"] == "42"
    assert "```output\n42\n```" in ep["text"] and ep["text"].endswith("Answer: 42")


def _native_policy(asst, req):
    call = json.dumps({"name": "calculator", "arguments": {"expression": "48/2"}})
    if "<tool_call>" not in asst:
        return f"Natalia sold\n<tool_call>\n{call}\n</tool_call>"
    m = re.search(r"<tool_response>\n(.*?)\n</tool_response>", asst)
    return f"clips: {m.group(1) if m else 'unknown'}.\nAnswer: {m.group(1) if m else 0}"


def test_native_protocol_d1_matches_training(qwen_tok):
    [ep] = run_episodes(ScriptedBackend(qwen_tok, _native_policy), [Q], "D1", NativeProtocol(qwen_tok))
    assert ep["calls"][0]["returned"] == "24"
    assert "<tool_response>\n24\n</tool_response>" in ep["text"] and ep["text"].endswith("Answer: 24")
    # same tokens as the training example built from the same turns
    model_turns = [t for t, k in ep["segments"] if k == "model"]
    turns = [{"role": "assistant", "content": model_turns[0]}, {"role": "tool", "content": "24"},
             {"role": "assistant", "content": model_turns[1]}]
    tr = build_native_example(qwen_tok, NATIVE_PROMPT, Q["question"], turns, [CALCULATOR_TOOL], True)
    prompt = render_prompt(qwen_tok, NATIVE_PROMPT, Q["question"], tools=[CALCULATOR_TOOL])
    inf = encode_segments(qwen_tok, [Segment(prompt, "prompt")] + [Segment(t, k) for t, k in ep["segments"]]).input_ids
    assert tr.input_ids[: len(inf)] == inf


def test_native_gold_answers_and_error_types(qwen_tok, data_dir):
    """An oracle in the native format is perfect under D1-D5, and a wrong answer after a corrupted
    tool result is a corrupted_tool error (the tool turns are read as steps)."""
    from offload.data.io import read_jsonl
    from offload.eval.metrics import analyze_episode, summarize
    from offload.formats import render_problem
    from offload.masking import native_turns_from_segments

    probs = [p for p in read_jsonl(data_dir / "processed" / "gsm8k" / "test.jsonl") if p.get("segments")][:25]

    def policy(copy_tool):
        def f(asst, req):
            text = qwen_tok.decode(req.prompt_ids, skip_special_tokens=False)
            p = next(p for p in probs if p["question"] in text)
            if req.banned_strings:
                return render_problem(p, "A").text
            said = [t["content"] for t in native_turns_from_segments(p["segments"]) if t["role"] == "assistant"]
            k = asst.count("</tool_call>")
            if copy_tool and k == len(said) - 1:  # answers with whatever the last tool call returned
                return "Answer: " + re.findall(r"<tool_response>\n(.*?)\n</tool_response>", asst)[-1]
            return said[k]
        return f

    proto = NativeProtocol(qwen_tok)
    by_id = {p["id"]: p for p in probs}
    for dep in ("D1", "D2", "D3", "D4", "D5"):
        eps = run_episodes(ScriptedBackend(qwen_tok, policy(False)), probs, dep, proto)
        rows = [analyze_episode(e, by_id[e["id"]], "native", dep) for e in eps]
        s = summarize(rows, dep)
        assert s["accuracy"] == 1.0, dep
        if dep != "D4":
            assert all(r["n_steps_aligned_gold"] >= 1 for r in rows), dep
        assert s["mean_calls"] == 0 if dep == "D4" else s["mean_calls"] >= 1
    eps = run_episodes(ScriptedBackend(qwen_tok, policy(True)), probs, "D5", proto, corrupt_prob=1.0)
    rows = [analyze_episode(e, by_id[e["id"]], "native", "D5") for e in eps]
    assert {r["error_type"] for r in rows if not r["correct"]} == {"corrupted_tool"}


def test_native_protocol_d2(qwen_tok):
    [ep] = run_episodes(ScriptedBackend(qwen_tok, _native_policy), [Q], "D2", NativeProtocol(qwen_tok))
    assert ep["calls"][0]["returned"] is None and "<tool_response>" not in ep["text"]
    assert ep["text"].endswith("Answer: 0")
