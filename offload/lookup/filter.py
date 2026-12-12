"""The known-facts filter: ask the base model each hop closed-book and keep the two-hop questions
whose two hops it answers correctly, so that "losing it" is measurable (as with arithmetic, the
base model starts out knowing every fact in the data).

Greedy decoding, the short neutral :data:`offload.lookup.data.FILTER_PROMPT`, the first line of the
reply as the answer, alias-aware matching.
"""
from __future__ import annotations

from offload.lookup.data import FILTER_PROMPT, apply_filter, hop_queries, split
from offload.masking import Segment, encode_segments, render_prompt
from offload.runtime.engine import GenRequest

MAX_NEW_TOKENS = 24


def ask_hops(backend, hops: list[dict], batch: int = 512, log=print) -> dict[str, str]:
    """hop key -> the model's answer (first line of a greedy reply)."""
    tok = backend.tokenizer
    answers: dict[str, str] = {}
    for i in range(0, len(hops), batch):
        chunk = hops[i:i + batch]
        reqs = [GenRequest(prompt_ids=encode_segments(tok, [Segment(render_prompt(tok, FILTER_PROMPT, h["question"]),
                                                                    "prompt")]).input_ids,
                           max_new_tokens=MAX_NEW_TOKENS, stop=["\n"], temperature=0.0) for h in chunk]
        for h, out in zip(chunk, backend.generate(reqs)):
            answers[h["key"]] = out.text.strip().split("\n")[0].strip()
        log(f"[filter] {min(i + batch, len(hops))}/{len(hops)} hops asked")
    return answers


def stub_answers(hops: list[dict], known=None) -> dict[str, str]:
    """For CPU smoke runs and tests: the true value for every hop (or for those ``known(hop)`` picks)."""
    known = known or (lambda h: True)
    return {h["key"]: (h["value"] if known(h) else "I do not know") for h in hops}


def run_filter(answers: dict[str, str], questions: list[dict], facts: list[dict], n_test: int = 500,
               n_val: int = 300, n_train: int = 5000) -> tuple[dict, list[dict], dict]:
    """(splits, scored hops, report) from the hop answers."""
    known, scored, rep = apply_filter(questions, answers, facts)
    splits, srep = split(known, n_test=n_test, n_val=n_val, n_train=n_train)
    return splits, scored, {"filter": rep, "splits": srep}


__all__ = ["ask_hops", "run_filter", "hop_queries", "stub_answers", "MAX_NEW_TOKENS"]
