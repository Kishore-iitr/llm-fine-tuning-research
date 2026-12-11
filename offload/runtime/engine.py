"""Backend-agnostic tool loop.

Each *episode* is one sampled answer to one problem.  All active episodes are
sent to the backend together (vLLM batches them), each round generates until a
stop string, EOS or the token budget, and the runtime then acts according to
the deployment condition.  Prompts for every round are rebuilt with
:func:`offload.masking.encode_segments`, the same function that tokenises the
training data, so the model always sees training-identical tokenisation around
tool results.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from offload.masking import Segment, encode_segments, render_prompt, split_suffix
from offload.prompts import CALCULATOR_TOOL, TEMPLATE_KWARGS, system_prompt
from offload.runtime.protocols import (
    CallOutcome,
    NativeProtocol,
    corrupt_number,
    corruption_rng,
    get_deployment,
)


@dataclass
class GenRequest:
    prompt_ids: list[int]
    max_new_tokens: int
    stop: list[str]
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    banned_strings: list[str] = field(default_factory=list)


@dataclass
class GenOutput:
    text: str  # generated text; ends right after the stop string if one matched
    token_ids: list[int]
    finish: str  # "stop" | "eos" | "length"
    stop_str: str | None = None


@dataclass
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0


@dataclass
class Limits:
    max_calls: int = 16
    max_new_tokens: int | None = None  # default: the protocol's (1024, or 2048 for programs)


@dataclass
class Episode:
    pid: str
    sample: int
    prompt: str
    segments: list[Segment] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    n_model_tokens: int = 0
    finish: str | None = None
    budget: int = 1024

    @property
    def assistant_text(self) -> str:
        return "".join(s.text for s in self.segments)

    @property
    def model_text(self) -> str:
        return "".join(s.text for s in self.segments if s.kind == "model")

    def to_dict(self) -> dict:
        return {
            "id": self.pid,
            "sample": self.sample,
            "text": self.assistant_text,
            "segments": [[s.text, s.kind] for s in self.segments],
            "calls": self.calls,
            "n_calls": len(self.calls),
            "n_model_tokens": self.n_model_tokens,
            "finish": self.finish,
        }


def _native_runtime_text(tokenizer, value: str | None, execute: bool) -> str:
    """Text between an assistant end-of-turn and the next assistant content:
    a rendered tool turn (D1/D5) or just the next assistant header (D2/D3)."""
    sys_ = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    asst = {"role": "assistant", "content": "X"}
    kw = dict(TEMPLATE_KWARGS, tools=[CALCULATOR_TOOL])
    base = tokenizer.apply_chat_template(sys_ + [asst], tokenize=False, **kw)
    # base ends with "X<eot>\n"; we want the text after "<eot>"
    i = base.rindex("X") + 1
    eot, _ = split_suffix(tokenizer, base[i:])
    after_eot = i + len(eot)
    if execute:
        full = tokenizer.apply_chat_template(
            sys_ + [asst, {"role": "tool", "content": value if value is not None else "error"}],
            tokenize=False,
            add_generation_prompt=True,
            **kw,
        )
    else:
        full = tokenizer.apply_chat_template(sys_ + [asst], tokenize=False, add_generation_prompt=True, **kw)
    return full[after_eot:]


def _native_eot(tokenizer) -> str:
    sys_ = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": "X"}]
    base = tokenizer.apply_chat_template(sys_, tokenize=False, **dict(TEMPLATE_KWARGS, tools=[CALCULATOR_TOOL]))
    i = base.rindex("X") + 1
    return split_suffix(tokenizer, base[i:])[0]


def run_episodes(
    backend,
    problems: list[dict],
    deployment: str,
    protocol,
    n_samples: int = 1,
    sampling: Sampling | None = None,
    limits: Limits | None = None,
    corrupt_prob: float = 0.2,
) -> list[dict]:
    """Run every problem ``n_samples`` times under ``deployment``.  Returns episode dicts."""
    tok = backend.tokenizer
    sampling = sampling or Sampling()
    limits = limits or Limits()
    dep = get_deployment(deployment, corrupt_prob)
    native = isinstance(protocol, NativeProtocol)
    sys_text = system_prompt(deployment, native=native)
    tools = [CALCULATOR_TOOL] if native and not dep.tell_no_tools else None
    budget = limits.max_new_tokens or protocol.max_new_tokens
    banned = list(protocol.banned) if dep.ban_calls else []
    native_eot = _native_eot(tok) if native else None

    episodes: list[Episode] = []
    for p in problems:
        prompt = render_prompt(tok, sys_text, p["question"], tools=tools)
        for s in range(n_samples):
            episodes.append(Episode(p["id"], s, prompt, budget=budget))
    prompt_cache: dict[str, Segment] = {}

    active = list(episodes)
    while active:
        reqs = []
        for e in active:
            pseg = prompt_cache.setdefault(e.prompt, Segment(e.prompt, "prompt"))
            ids = encode_segments(tok, [pseg] + e.segments).input_ids
            seed = None
            if sampling.temperature > 0:
                seed = (hash((sampling.seed, e.pid, e.sample, len(e.segments))) & 0x7FFFFFFF)
            reqs.append(
                GenRequest(
                    prompt_ids=ids,
                    max_new_tokens=max(1, e.budget - e.n_model_tokens),
                    stop=list(protocol.stop),
                    temperature=sampling.temperature,
                    top_p=sampling.top_p,
                    seed=seed,
                    banned_strings=banned,
                )
            )
        outs = backend.generate(reqs)
        still = []
        for e, out in zip(active, outs):
            e.n_model_tokens += len(out.token_ids)
            if out.text:
                e.segments.append(Segment(out.text, "model"))
            text = e.assistant_text
            # the turn's own text since the last runtime segment
            if native:
                is_call = out.finish == "eos" and protocol.is_call(text)
            else:
                is_call = out.finish == "stop" and protocol.is_call(text)
            if e.n_model_tokens >= e.budget and not is_call:
                e.finish = "length"
                continue
            if is_call:
                if len(e.calls) >= limits.max_calls:
                    e.finish = "call_limit"
                    continue
                expr = protocol.extract(text)
                true_value, error = protocol.run(expr)
                outcome = CallOutcome(expr=expr, true_value=true_value, returned=None, error=error)
                if dep.execute:
                    returned = true_value
                    if returned is not None and dep.corrupt_prob > 0:
                        rng = corruption_rng(sampling.seed, e.pid, e.sample, len(e.calls))
                        if rng.random() < dep.corrupt_prob:
                            returned = corrupt_number(returned, rng)
                            outcome.corrupted = returned != true_value
                    outcome.returned = returned
                    rt = (
                        _native_runtime_text(tok, returned, True)
                        if native
                        else protocol.runtime_text(returned, error)
                    )
                else:
                    rt = _native_runtime_text(tok, None, False) if native else ""
                rec = asdict(outcome)
                rec["seg_index"] = len(e.segments) - 1  # the model segment that ended with the call
                e.calls.append(rec)
                if native:
                    e.segments.append(Segment(native_eot, "eot"))
                if rt:
                    e.segments.append(Segment(rt, "runtime"))
                if e.n_model_tokens >= e.budget:
                    e.finish = "length"
                    continue
                still.append(e)
            elif out.finish == "stop":
                # a stop string that is not a call (e.g. the opening fence of a python block)
                still.append(e)
            else:
                e.finish = "eos" if out.finish == "eos" else "length"
        active = still
    return [e.to_dict() for e in episodes]
