"""The lookup tool loop under D1-D5.

The same loop as :func:`offload.runtime.engine.run_episodes` (inline protocols), kept separate
so the arithmetic runs' code path is untouched: prompts are rebuilt every round with
:func:`offload.masking.encode_segments`, the function that tokenises the training data, so the
model sees training-identical tokenisation around results.

    D1 present          every call is answered from the table (an unknown key: ``not found``)
    D2 removed silently nothing is appended after ``</lookup>``; the model continues
    D3 removed and told the no-tools system prompt; calls get nothing (as D2)
    D4 format blocked   strings starting ``<lookup`` are banned while decoding
    D5 corrupted        answered, but 20% of results are a type-consistent distractor: another
                        value of the same relation from the table (a different country, capital, ...)
"""
from __future__ import annotations

from dataclasses import asdict

from offload.formats import RESULT_CLOSE, RESULT_OPEN
from offload.lookup.data import LOOKUP_CLOSE, LOOKUP_OPEN, LookupTable, lookup_system_prompt
from offload.masking import Segment, encode_segments, render_prompt
from offload.runtime.engine import Episode, GenRequest, Limits, Sampling
from offload.runtime.protocols import CallOutcome, corruption_rng, get_deployment

NOT_FOUND = "not found"
MAX_NEW_TOKENS = 384  # gold traces are ~60 tokens; leaves room for a few extra lookups


class LookupProtocol:
    name = "lookup"
    stop = [LOOKUP_CLOSE]
    banned = ["<lookup"]
    max_new_tokens = MAX_NEW_TOKENS

    def __init__(self, table: LookupTable):
        self.table = table

    def is_call(self, assistant_text: str) -> bool:
        return assistant_text.endswith(LOOKUP_CLOSE) and LOOKUP_OPEN in assistant_text

    def extract(self, assistant_text: str) -> str:
        i = assistant_text.rfind(LOOKUP_OPEN)
        return assistant_text[i + len(LOOKUP_OPEN): -len(LOOKUP_CLOSE)]

    def run(self, call: str) -> tuple[str | None, str | None]:
        """(true value or None, canonical relation or None)."""
        return self.table.get(call)

    def runtime_text(self, value: str | None) -> str:
        return f"{RESULT_OPEN}{value if value is not None else NOT_FOUND}{RESULT_CLOSE}"


def run_lookup_episodes(
    backend,
    problems: list[dict],
    deployment: str,
    table: LookupTable,
    n_samples: int = 1,
    sampling: Sampling | None = None,
    limits: Limits | None = None,
    corrupt_prob: float = 0.2,
) -> list[dict]:
    """Run every question ``n_samples`` times under ``deployment``.  Returns episode dicts with
    the same keys as the arithmetic episodes; each call records ``relation`` too."""
    tok = backend.tokenizer
    protocol = LookupProtocol(table)
    sampling = sampling or Sampling()
    limits = limits or Limits(max_new_tokens=MAX_NEW_TOKENS)
    dep = get_deployment(deployment, corrupt_prob)
    sys_text = lookup_system_prompt(deployment)
    budget = limits.max_new_tokens or protocol.max_new_tokens
    banned = list(protocol.banned) if dep.ban_calls else []

    episodes: list[Episode] = []
    for p in problems:
        prompt = render_prompt(tok, sys_text, p["question"])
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
                seed = hash((sampling.seed, e.pid, e.sample, len(e.segments))) & 0x7FFFFFFF
            reqs.append(GenRequest(prompt_ids=ids, max_new_tokens=max(1, e.budget - e.n_model_tokens),
                                   stop=list(protocol.stop), temperature=sampling.temperature,
                                   top_p=sampling.top_p, seed=seed, banned_strings=banned))
        outs = backend.generate(reqs)
        still = []
        for e, out in zip(active, outs):
            e.n_model_tokens += len(out.token_ids)
            if out.text:
                e.segments.append(Segment(out.text, "model"))
            text = e.assistant_text
            is_call = out.finish == "stop" and protocol.is_call(text)
            if e.n_model_tokens >= e.budget and not is_call:
                e.finish = "length"
                continue
            if not is_call:
                e.finish = "eos" if out.finish in ("eos", "stop") else "length"
                continue
            if len(e.calls) >= limits.max_calls:
                e.finish = "call_limit"
                continue
            call = protocol.extract(text)
            true_value, relation = protocol.run(call)
            outcome = CallOutcome(expr=call, true_value=true_value, returned=None,
                                  error=None if true_value is not None else NOT_FOUND)
            rt = ""
            if dep.execute:
                returned = true_value
                if true_value is not None and dep.corrupt_prob > 0:
                    rng = corruption_rng(sampling.seed, e.pid, e.sample, len(e.calls))
                    if rng.random() < dep.corrupt_prob:
                        returned = table.distractor(relation, true_value, rng)
                        outcome.corrupted = returned != true_value
                outcome.returned = returned if returned is not None else NOT_FOUND
                rt = protocol.runtime_text(returned)
            rec = asdict(outcome)
            rec["relation"] = relation
            rec["seg_index"] = len(e.segments) - 1  # the model segment that ended with the call
            e.calls.append(rec)
            if rt:
                e.segments.append(Segment(rt, "runtime"))
            if e.n_model_tokens >= e.budget:
                e.finish = "length"
                continue
            still.append(e)
        active = still
    return [e.to_dict() for e in episodes]
