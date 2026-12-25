"""Loss masks: the study's key variable, tested hard.

For every tokenizer (Qwen2.5 one-digit, Llama 3.2 three-digit groups, SmolLM2)
and every training example: in B the masked assistant tokens are exactly the
value tokens (the number inside ``<result>…</result>``, the output inside the
output fence; the whole tool turn in the native format) and in B' none are
masked.  The tags around the value are trained in both.  In Bw the whole runtime
span is masked, tags included.
"""
from __future__ import annotations

import pytest

from offload.formats import MASK_ALL
from offload.masking import IGNORE, MaskError, Segment, build_example, check_example, encode_segments
from offload.prompts import TOOL_PROMPT

TOKS = ["qwen2.5", "llama3.2", "smollm2"]

HARD_RESULTS = [
    "24",
    "1234567",
    "-42",
    "3.5",
    "0.25",
    "-0.125",
    "1,234",
    "1,234,567.89",
    "100000000000",
    "0",
    "999",
    "1000",
    "12345678901234",
    "Error",
]
AFTER = ["", " clips.", ".", ",", "%", ")", "\n", "5", " $", "<calc>1+1</calc>", "!", "'s"]


def _trace(result: str, after: str, before: str = "So she sold ") -> tuple[str, list[tuple[int, int]]]:
    call = f"<calc>48/2</calc>"
    res = f"<result>{result}</result>"
    text = before + call + res + after + "\nAnswer: 24"
    s = len(before) + len(call)
    return text, [(s, s + len(res))]


def _masked_assistant_text(tok, ex) -> str:
    ids = [t for t, a, lab in zip(ex.input_ids, ex.assistant_mask, ex.labels) if a and lab == IGNORE]
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


@pytest.mark.parametrize("name", TOKS)
@pytest.mark.parametrize("result", HARD_RESULTS)
def test_hard_results(tokenizers, name, result):
    tok = tokenizers[name]
    for after in AFTER:
        text, spans = _trace(result, after)
        span_text = text[spans[0][0] : spans[0][1]]
        b = build_example(tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=True)
        bp = build_example(tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=False)
        # same tokens in B and B'
        assert b.input_ids == bp.input_ids
        # B: masked assistant tokens decode exactly to the value, nothing else
        assert _masked_assistant_text(tok, b) == result
        # B: the <result> and </result> tags are trained
        rt = [i for i, r in enumerate(b.runtime_mask) if r]
        tag_ids = [i for i in rt if not b.value_mask[i]]
        assert tok.decode([b.input_ids[i] for i in tag_ids], clean_up_tokenization_spaces=False) == \
            "<result></result>"
        assert all(b.labels[i] == b.input_ids[i] for i in tag_ids)
        # the runtime span as a whole is still the block the runtime writes
        assert tok.decode([b.input_ids[i] for i in rt], clean_up_tokenization_spaces=False) == span_text
        # B': nothing in the assistant turn is masked
        assert all(lab != IGNORE for lab, a in zip(bp.labels, bp.assistant_mask) if a)
        # B and B' differ in exactly the value tokens
        diff = [i for i, (x, y) in enumerate(zip(b.labels, bp.labels)) if x != y]
        assert diff == [i for i, v in enumerate(b.value_mask) if v]


@pytest.mark.parametrize("name", TOKS)
def test_several_calls_and_edges(tokenizers, name):
    tok = tokenizers[name]
    parts = ["<calc>1+2</calc>", "<result>3</result>", "<calc>3*1000</calc>", "<result>3000</result>",
             " and ", "<calc>-5-5</calc>", "<result>-10</result>", ".\nAnswer: -10"]
    text, spans, pos = "", [], 0
    for p in parts:
        if p.startswith("<result>"):
            spans.append((pos, pos + len(p)))
        text += p
        pos += len(p)
    b = build_example(tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=True)
    assert _masked_assistant_text(tok, b) == "33000-10"
    assert sum(b.value_mask) == sum(1 for i, v in enumerate(b.value_mask) if v and b.labels[i] == IGNORE)
    # the assistant's end-of-turn token is trained on (so the model learns to stop)
    last = max(i for i, a in enumerate(b.assistant_mask) if a)
    assert b.labels[last] == b.input_ids[last]
    assert tok.decode([b.input_ids[last]]) in ("<|im_end|>", "<|eot_id|>")
    # nothing in the prompt has a label
    first = min(i for i, a in enumerate(b.assistant_mask) if a)
    assert all(lab == IGNORE for lab in b.labels[:first])


@pytest.mark.parametrize("name", TOKS)
def test_joint_tokenisation_would_straddle(tokenizers, name):
    """Why masks are built per segment: tokenising the whole text at once merges
    characters across the </calc>|<result> boundary into one token."""
    tok = tokenizers[name]
    text = "<calc>48/2</calc><result>24</result>."
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    span = (len("<calc>48/2</calc>"), len("<calc>48/2</calc><result>24</result>"))
    straddles = [text[a:b] for a, b in enc["offset_mapping"] if a < span[0] < b or a < span[1] < b]
    assert straddles, "expected joint tokenisation to merge across the boundary"
    # per-segment tokenisation never does
    ex = build_example(tok, TOOL_PROMPT, "Q?", text, [span], mask_runtime=True)
    check_example(tok, ex)


@pytest.mark.parametrize("name", TOKS)
@pytest.mark.parametrize("result", ["-12", "24", "3.5", "1,234"])
def test_value_split_matches_inference(tokenizers, name, result):
    """The runtime appends ``<result>V</result>`` at test time; the inference encoder must
    produce the training token ids, and the value must be its own tokens (joint
    tokenisation would merge e.g. ``>-`` of ``<result>-12``)."""
    tok = tokenizers[name]
    text, spans = _trace(result, ".")
    ex = build_example(tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=True)
    a, b = spans[0]
    model1, block, model2 = text[:a], text[a:b], text[b:]
    from offload.masking import render_prompt

    prompt = render_prompt(tok, TOOL_PROMPT, "Q?")
    inf = encode_segments(tok, [Segment(prompt, "prompt"), Segment(model1, "model"), Segment(block, "runtime"),
                                Segment(model2, "model")]).input_ids
    assert ex.input_ids[: len(inf)] == inf
    # a teacher-forced prompt that stops after "<result>" is a prefix of the training tokens too
    tf = encode_segments(tok, [Segment(prompt, "prompt"), Segment(model1, "model"),
                               Segment("<result>", "runtime")]).input_ids
    assert ex.input_ids[: len(tf)] == tf


def test_joint_value_tokenisation_merges_somewhere(tokenizers):
    merged = []
    for name in TOKS:
        tok = tokenizers[name]
        enc = tok("<result>-12</result>", add_special_tokens=False, return_offsets_mapping=True)
        v0, v1 = len("<result>"), len("<result>-12")
        merged += [name for s, e in enc["offset_mapping"] if s < v0 < e or s < v1 < e]
    assert merged, "expected at least one tokenizer to merge across the value boundary"


def test_check_example_catches_bad_masks(qwen_tok):
    text, spans = _trace("24", " clips.")
    ex = build_example(qwen_tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=True)
    i = ex.value_mask.index(True)
    ex.labels[i] = ex.input_ids[i]  # leak one value token into the loss
    with pytest.raises(MaskError):
        check_example(qwen_tok, ex)
    ex = build_example(qwen_tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=True)
    j = ex.runtime_mask.index(True)  # the first <result> tag token
    assert not ex.value_mask[j]
    ex.labels[j] = IGNORE  # mask a tag as well: no longer "exactly the value"
    with pytest.raises(MaskError):
        check_example(qwen_tok, ex)
    ex2 = build_example(qwen_tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=False)
    j = next(k for k, a in enumerate(ex2.assistant_mask) if a)
    ex2.labels[j] = IGNORE
    with pytest.raises(MaskError):
        check_example(qwen_tok, ex2)


@pytest.mark.parametrize("name", TOKS)
def test_bw_masks_the_whole_tool_output_and_nothing_else(tokenizers, name):
    tok = tokenizers[name]
    for result in HARD_RESULTS:
        for after in AFTER:
            text, spans = _trace(result, after)
            block = text[spans[0][0] : spans[0][1]]
            b = build_example(tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=True)
            w = build_example(tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=MASK_ALL)
            assert w.input_ids == b.input_ids and w.runtime_mask == b.runtime_mask  # same text, same tokens
            assert _masked_assistant_text(tok, w) == block == f"<result>{result}</result>"
            assert _masked_assistant_text(tok, b) == result
            # B trains </result>, the only target it ever sees after a digit; Bw has no target there
            last = max(i for i, v in enumerate(b.value_mask) if v)
            assert b.labels[last + 1] != IGNORE and w.labels[last + 1] == IGNORE
            # everything the model itself writes keeps its loss
            assert all(lab == t for t, lab, a, r in zip(w.input_ids, w.labels, w.assistant_mask, w.runtime_mask)
                       if a and not r)


def test_check_example_catches_bad_bw_masks(qwen_tok):
    text, spans = _trace("24", " clips.")
    ex = build_example(qwen_tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=MASK_ALL)
    j = max(i for i, r in enumerate(ex.runtime_mask) if r)  # the end of </result>
    ex.labels[j] = ex.input_ids[j]  # leak a tag token into the loss
    with pytest.raises(MaskError):
        check_example(qwen_tok, ex)
    ex = build_example(qwen_tok, TOOL_PROMPT, "Q?", text, spans, mask_runtime=MASK_ALL)
    j = next(i for i, a in enumerate(ex.assistant_mask) if a)
    ex.labels[j] = IGNORE  # drop a model-written token from the loss
    with pytest.raises(MaskError):
        check_example(qwen_tok, ex)


def test_bw_differs_from_b_only_in_the_mask(data_dir):
    from offload.data.build import training_examples
    from offload.formats import CONDITIONS, get_condition

    assert get_condition("Bw").mask_runtime == MASK_ALL and get_condition("Bw").fmt == "B"
    assert [c for c, k in CONDITIONS.items() if k.mask_runtime == MASK_ALL] == ["Bw"]
    for ds in ("gsm8k", "arithchain"):
        b, w = (training_examples(ds, c, data_dir, limit=300) for c in ("B", "Bw"))
        assert [dict(x, mask_runtime=None) for x in b] == [dict(x, mask_runtime=None) for x in w]
        assert {x["mask_runtime"] for x in w} == {MASK_ALL} and {x["mask_runtime"] for x in b} == {True}


def test_bad_spans_rejected(qwen_tok):
    with pytest.raises(MaskError):
        build_example(qwen_tok, TOOL_PROMPT, "Q?", "abc", [(2, 10)], True)


def _check_all(tok, examples, max_len=None):
    from offload.data.build import tokenize_example

    n_long = 0
    for e in examples:
        ex = tokenize_example(tok, e, check=True)  # check_example raises on any violation
        rt_text = "".join(ex.text[a:b] for a, b in ex.runtime_char_spans)
        val_text = "".join(ex.text[a:b] for a, b in ex.value_char_spans)
        masked = _masked_assistant_text(tok, ex)
        if e["mask_runtime"] == MASK_ALL:
            assert masked == rt_text, e["id"]
        elif e["mask_runtime"]:
            assert masked == val_text, e["id"]
            if "assistant" in e:  # inline: the values are exactly the runtime outputs, tags excluded
                assert val_text == "".join(_inner(e["assistant"][a:b]) for a, b in e["runtime_spans"])
            else:  # native: the whole tool turn
                assert val_text == rt_text
        else:
            assert masked == "", e["id"]
        if "assistant" in e and e["runtime_spans"]:
            want = "".join(e["assistant"][a:b] for a, b in e["runtime_spans"])
            assert rt_text == want
        if max_len and len(ex) > max_len:
            n_long += 1
    return n_long


def _inner(block: str) -> str:
    from offload.masking import split_runtime

    return "".join(p for p, v in split_runtime(block) if v)


@pytest.mark.parametrize("cond", ["A", "B", "Bw", "Bp"])
def test_every_gsm8k_training_example_qwen(qwen_tok, data_dir, cond):
    from offload.data.build import training_examples

    ex = training_examples("gsm8k", cond, data_dir)
    assert len(ex) > 4000
    assert _check_all(qwen_tok, ex, max_len=1024) == 0


@pytest.mark.parametrize("cond", ["B", "Bw", "Bp", "C"])
def test_every_arithchain_training_example_qwen(qwen_tok, data_dir, cond):
    from offload.data.build import training_examples

    ex = training_examples("arithchain", cond, data_dir)
    assert len(ex) == 10_000
    assert _check_all(qwen_tok, ex, max_len=2048 if cond == "C" else 1024) == 0


@pytest.mark.parametrize("name", ["llama3.2", "smollm2"])
@pytest.mark.parametrize("dataset", ["gsm8k", "arithchain"])
@pytest.mark.parametrize("cond", ["Bw", "Bp"])
def test_every_training_example_other_tokenizers(tokenizers, data_dir, name, dataset, cond):
    from offload.data.build import training_examples

    assert _check_all(tokenizers[name], training_examples(dataset, cond, data_dir)) >= 0


@pytest.mark.parametrize("cond", ["M-25", "nB", "nBp", "nA", "recovery"])
def test_mixtures_native_recovery_qwen(qwen_tok, data_dir, cond):
    from offload.data.build import training_examples

    ex = training_examples("gsm8k", cond, data_dir, recovery_n=1024)
    _check_all(qwen_tok, ex[:1500])
    if cond == "nB":
        from offload.data.build import tokenize_example

        e = tokenize_example(qwen_tok, ex[0])
        masked = _masked_assistant_text(qwen_tok, e)
        assert "<tool_response>" in masked and "<|im_start|>assistant" in masked
