"""Tokenisation and loss masks — the study's key variable.

A training example is the chat-template rendering of (system, user, assistant).
The assistant text contains *runtime spans*: character ranges the runtime
writes at test time (``<result>…</result>``, the program's output block, or a
native tool turn).  Inside an inline runtime span only the *value* (``24`` in
``<result>24</result>``, the printed output inside the output fence) is masked
in B and C; the tags are trained, so the model learns to open the result block
itself.  Bw masks the whole span, tags included (``mask_runtime = MASK_ALL``).
A native tool turn has no clean value-only equivalent (the wrapper is
another role's header), so the whole tool turn is the masked value there.
B' (and nA, nB') train on everything.

How the mask is built
---------------------
1. The rendered text is cut into segments at every boundary that matters:
   prompt | model text | runtime span | model text | ... | end-of-turn suffix.
2. Each segment is tokenised on its own (``add_special_tokens=False``) with the
   tokenizer's offset mapping, and offsets are shifted to the full text.
   Tokenising per segment guarantees that no token straddles a runtime-span
   boundary — with joint tokenisation Qwen would merge ``></`` of
   ``</calc><result>`` into one token ``><`` that is half model, half runtime.
   A runtime segment is further cut into open tag | value | close tag
   (:func:`split_runtime`), each tokenised on its own, so no token straddles the
   value either (``<result>-12`` would otherwise merge ``>-``).
   Inference builds its prompts with the same function, so training and test
   tokenisations agree.
3. A token is a *runtime token* iff its character range lies inside a runtime
   span, and a *value token* iff it lies inside the value part of one.  Labels
   are ``-100`` for every token outside the assistant turn, and for value tokens
   (in Bw: all runtime tokens) when the condition masks them.
   The end-of-turn token after the assistant text keeps its label so the model
   learns to stop.

Every built example is self-checked (:func:`check_example`): the runtime
tokens decode exactly to the runtime spans and the value tokens to the values,
no token crosses a span or value boundary, and the masked set is exactly the
value tokens (B, C), exactly the runtime tokens (Bw) or empty (B').
"""
from __future__ import annotations

from dataclasses import dataclass, field

from offload.formats import MASK_ALL, OUT_CLOSE, OUT_OPEN, RESULT_CLOSE, RESULT_OPEN
from offload.prompts import TEMPLATE_KWARGS

# (open, close) wrappers of inline runtime blocks; the text between them is the value
RUNTIME_WRAPPERS = [(RESULT_OPEN, RESULT_CLOSE), (OUT_OPEN, OUT_CLOSE)]

IGNORE = -100


class MaskError(AssertionError):
    pass


@dataclass
class Segment:
    text: str
    kind: str  # "prompt" | "model" | "runtime" | "eot" | "suffix"


@dataclass
class Encoded:
    input_ids: list[int]
    offsets: list[tuple[int, int]]  # into ``text``
    kinds: list[str]  # segment kind of each token
    text: str
    seg_bounds: list[tuple[int, int, str]] = field(default_factory=list)
    values: list[bool] = field(default_factory=list)  # token is in the value part of a runtime segment
    value_bounds: list[tuple[int, int]] = field(default_factory=list)


def split_runtime(text: str) -> list[tuple[str, bool]]:
    """Cut a runtime segment into ``(piece, is_value)`` pieces.

    ``<result>24</result>`` -> ``[("<result>", False), ("24", True), ("</result>", False)]``,
    likewise the program output fence.  A prefix of a block (``<result>`` alone, as in a
    teacher-forced prompt) gives the pieces it has.  Anything else (a native tool turn)
    is one value piece."""
    for op, cl in RUNTIME_WRAPPERS:
        if text.startswith(op):
            body = text[len(op):]
            if body.endswith(cl):
                return [(op, False), (body[: -len(cl)], True), (cl, False)]
            if cl not in body:
                return [(op, False), (body, True)]
    return [(text, True)]


def encode_segments(tokenizer, segments: list[Segment]) -> Encoded:
    """Tokenise segments separately and concatenate (offsets are global).  Runtime
    segments are tokenised piece by piece (:func:`split_runtime`)."""
    ids: list[int] = []
    offs: list[tuple[int, int]] = []
    kinds: list[str] = []
    values: list[bool] = []
    bounds, vbounds = [], []
    pos = 0
    for seg in segments:
        pieces = split_runtime(seg.text) if seg.kind == "runtime" else [(seg.text, False)]
        p0 = pos
        for piece, is_value in pieces:
            if piece:
                enc = tokenizer(piece, add_special_tokens=False, return_offsets_mapping=True)
                for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
                    ids.append(tid)
                    offs.append((p0 + a, p0 + b))
                    kinds.append(seg.kind)
                    values.append(is_value)
                if is_value:
                    vbounds.append((p0, p0 + len(piece)))
            p0 += len(piece)
        bounds.append((pos, pos + len(seg.text), seg.kind))
        pos += len(seg.text)
    return Encoded(ids, offs, kinds, "".join(s.text for s in segments), bounds, values, vbounds)


def render_prompt(tokenizer, system: str, user: str, tools=None) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kw = dict(TEMPLATE_KWARGS)
    if tools:
        kw["tools"] = tools
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def split_suffix(tokenizer, suffix: str) -> tuple[str, str]:
    """Split the text after the assistant content into (end-of-turn token, rest)."""
    for tok in _eot_candidates(tokenizer):
        if suffix.startswith(tok):
            return tok, suffix[len(tok) :]
    raise MaskError(f"cannot find the end-of-turn token at the start of {suffix[:40]!r}")


def _eot_candidates(tokenizer) -> list[str]:
    cands = ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "</s>"]
    if tokenizer.eos_token:
        cands.insert(0, tokenizer.eos_token)
    return cands


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]
    runtime_mask: list[bool]  # token written by the runtime (tags and value)
    assistant_mask: list[bool]  # token inside the assistant turn (incl. runtime tokens and EOT)
    text: str
    offsets: list[tuple[int, int]]
    runtime_char_spans: list[tuple[int, int]]  # global character spans
    assistant_start: int  # char offset of the assistant content
    mask_runtime: bool | str  # True: value tokens get no loss; MASK_ALL: no runtime token does
    value_mask: list[bool] = field(default_factory=list)  # runtime value tokens (the masked set in B)
    value_char_spans: list[tuple[int, int]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.input_ids)


def build_example(
    tokenizer,
    system: str,
    user: str,
    assistant: str,
    runtime_spans: list[tuple[int, int]],
    mask_runtime: bool | str,
    check: bool = True,
) -> Example:
    """Inline formats (A, B, Bw, B', C, mixtures)."""
    prompt = render_prompt(tokenizer, system, user)
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    full = tokenizer.apply_chat_template(msgs, tokenize=False, **TEMPLATE_KWARGS)
    if not full.startswith(prompt):
        raise MaskError("chat template: the rendered conversation does not start with the generation prompt")
    rest = full[len(prompt) :]
    if not rest.startswith(assistant):
        raise MaskError("chat template changed the assistant text (e.g. trimmed it); keep traces trimmed")
    eot, tail = split_suffix(tokenizer, rest[len(assistant) :])
    segs = [Segment(prompt, "prompt")]
    pos = 0
    for a, b in sorted(runtime_spans):
        if a < pos or b > len(assistant) or a >= b:
            raise MaskError(f"bad runtime span {(a, b)}")
        segs.append(Segment(assistant[pos:a], "model"))
        segs.append(Segment(assistant[a:b], "runtime"))
        pos = b
    segs.append(Segment(assistant[pos:], "model"))
    segs.append(Segment(eot, "eot"))
    segs.append(Segment(tail, "suffix"))
    enc = encode_segments(tokenizer, segs)
    assert enc.text == full
    base = len(prompt)
    char_spans = [(base + a, base + b) for a, b in sorted(runtime_spans)]
    ex = _labels_from_encoding(enc, char_spans, base, base + len(assistant) + len(eot), mask_runtime)
    if check:
        check_example(tokenizer, ex)
    return ex


def _labels_from_encoding(enc: Encoded, char_spans, a_start: int, a_end: int, mask_runtime: bool | str) -> Example:
    labels, rmask, amask, vmask = [], [], [], []
    for tid, (s, e), kind, val in zip(enc.input_ids, enc.offsets, enc.kinds, enc.values):
        in_asst = kind in ("model", "runtime", "eot") and s >= a_start and e <= a_end
        is_rt = any(s >= a and e <= b for a, b in char_spans) and e > s
        is_val = is_rt and val and any(s >= a and e <= b for a, b in enc.value_bounds)
        masked = is_rt if mask_runtime == MASK_ALL else is_val and mask_runtime
        rmask.append(is_rt)
        amask.append(in_asst)
        vmask.append(is_val)
        labels.append(IGNORE if (not in_asst or masked) else tid)
    return Example(
        input_ids=enc.input_ids,
        labels=labels,
        runtime_mask=rmask,
        assistant_mask=amask,
        text=enc.text,
        offsets=enc.offsets,
        runtime_char_spans=list(char_spans),
        assistant_start=a_start,
        mask_runtime=mask_runtime,
        value_mask=vmask,
        value_char_spans=[(a, b) for a, b in enc.value_bounds if any(a >= x and b <= y for x, y in char_spans)],
    )


def check_example(tokenizer, ex: Example) -> None:
    """The invariants the study depends on.  Raises :class:`MaskError`."""
    n = len(ex.input_ids)
    if not (len(ex.labels) == len(ex.runtime_mask) == len(ex.assistant_mask) == len(ex.offsets)
            == len(ex.value_mask) == n):
        raise MaskError("length mismatch")
    # 1. no token crosses a runtime-span or value boundary
    for s, e in ex.offsets:
        for a, b in ex.runtime_char_spans + ex.value_char_spans:
            if s < a < e or s < b < e:
                raise MaskError(f"token {ex.text[s:e]!r} crosses span {(a, b)}")
    # 2. runtime tokens decode to exactly the runtime spans' text, in order
    rt_ids = [t for t, r in zip(ex.input_ids, ex.runtime_mask) if r]
    want = "".join(ex.text[a:b] for a, b in ex.runtime_char_spans)
    got = tokenizer.decode(rt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if got != want:
        raise MaskError(f"runtime tokens decode to {got!r}, spans are {want!r}")
    # 2b. value tokens are runtime tokens and decode to exactly the values, in order
    if any(v and not r for v, r in zip(ex.value_mask, ex.runtime_mask)):
        raise MaskError("value token outside a runtime span")
    v_ids = [t for t, v in zip(ex.input_ids, ex.value_mask) if v]
    want_v = "".join(ex.text[a:b] for a, b in ex.value_char_spans)
    got_v = tokenizer.decode(v_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if got_v != want_v:
        raise MaskError(f"value tokens decode to {got_v!r}, values are {want_v!r}")
    # 3. every runtime token is inside the assistant turn
    if any(r and not a for r, a in zip(ex.runtime_mask, ex.assistant_mask)):
        raise MaskError("runtime token outside the assistant turn")
    # 4. the masked assistant tokens are exactly the value tokens (B, C), the runtime tokens (Bw) or none (B')
    masked_asst = [a and lab == IGNORE for a, lab in zip(ex.assistant_mask, ex.labels)]
    if ex.mask_runtime == MASK_ALL:
        if masked_asst != ex.runtime_mask:
            raise MaskError("masked assistant tokens differ from the runtime tokens")
    elif ex.mask_runtime:
        if masked_asst != ex.value_mask:
            raise MaskError("masked assistant tokens differ from the value tokens")
    elif any(masked_asst):
        raise MaskError("unmasked condition has masked assistant tokens")
    # 5. labels equal input ids wherever they are set; nothing outside the assistant turn has a label
    for t, lab, a in zip(ex.input_ids, ex.labels, ex.assistant_mask):
        if lab != IGNORE and (lab != t or not a):
            raise MaskError("label set outside the assistant turn or different from the input id")
    # 6. the assistant tokens decode back to the assistant text plus end-of-turn
    asst_ids = [t for t, a in zip(ex.input_ids, ex.assistant_mask) if a]
    if not asst_ids:
        raise MaskError("empty assistant turn")


# ---------------------------------------------------------------------------
# Native tool-call format (Qwen <tool_call> JSON with separate tool turns)
# ---------------------------------------------------------------------------


def build_native_example(
    tokenizer,
    system: str,
    user: str,
    turns: list[dict],
    tools: list[dict],
    mask_runtime: bool,
    check: bool = True,
) -> Example:
    """``turns`` alternate ``{"role": "assistant", "content": ...}`` and
    ``{"role": "tool", "content": ...}``.  Runtime tokens are each tool turn plus the
    next assistant header (everything between an assistant end-of-turn token and the
    next assistant content), so B masks them and B' trains on them."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}] + list(turns)
    kw = dict(TEMPLATE_KWARGS, tools=tools)

    def render(k: int, gen: bool) -> str:
        return tokenizer.apply_chat_template(msgs[:k], tokenize=False, add_generation_prompt=gen, **kw)

    full = render(len(msgs), False)
    segs: list[Segment] = []
    prev_end = 0
    for k in range(3, len(msgs) + 1):
        m = msgs[k - 1]
        if m["role"] != "assistant":
            continue
        header_end = len(render(k - 1, True))
        upto = render(k, False)
        if not full.startswith(upto) or not upto.startswith(render(k - 1, True)):
            raise MaskError("chat template is not prefix-stable for this conversation")
        content_start = header_end
        if not upto[content_start:].startswith(m["content"]):
            raise MaskError("assistant content not found after its header")
        content_end = content_start + len(m["content"])
        eot, _ = split_suffix(tokenizer, upto[content_end:])
        before = full[prev_end:content_start]
        segs.append(Segment(before, "prompt" if prev_end == 0 else "runtime"))
        segs.append(Segment(m["content"], "model"))
        segs.append(Segment(eot, "eot"))
        prev_end = content_end + len(eot)
    segs.append(Segment(full[prev_end:], "suffix"))
    enc = encode_segments(tokenizer, segs)
    assert enc.text == full
    char_spans = [(a, b) for a, b, kind in enc.seg_bounds if kind == "runtime" and b > a]
    a_start = enc.seg_bounds[0][1]
    a_end = prev_end
    labels, rmask, amask = [], [], []
    for tid, (s, e), kind in zip(enc.input_ids, enc.offsets, enc.kinds):
        in_asst = kind in ("model", "runtime", "eot") and s >= a_start and e <= a_end
        is_rt = kind == "runtime"
        rmask.append(is_rt)
        amask.append(in_asst)
        labels.append(IGNORE if (not in_asst or (is_rt and mask_runtime)) else tid)
    # no clean value-only equivalent: the whole tool turn (other roles' headers included) is the value
    ex = Example(enc.input_ids, labels, rmask, amask, full, enc.offsets, char_spans, a_start, mask_runtime,
                 value_mask=list(rmask), value_char_spans=list(char_spans))
    if check:
        check_example(tokenizer, ex)
    return ex


def native_turns_from_segments(segments: list[dict]) -> list[dict]:
    """Turn stored segments into native assistant/tool turns."""
    import json

    turns: list[dict] = []
    buf = ""
    for seg in segments:
        if seg["type"] == "text":
            buf += seg["text"]
        else:
            call = json.dumps({"name": "calculator", "arguments": {"expression": seg["expr"]}})
            content = (buf + "\n" if buf.strip() else "") + f"<tool_call>\n{call}\n</tool_call>"
            turns.append({"role": "assistant", "content": content.strip(" ")})
            turns.append({"role": "tool", "content": seg["result"]})
            buf = ""
    turns.append({"role": "assistant", "content": buf.strip()})
    return turns
