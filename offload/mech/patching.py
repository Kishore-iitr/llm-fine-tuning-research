"""Activation patching from B' (or A) into B under D2 (tool removed).

The receiver (B) reads the gold prefix up to its read position (the end of
``</calc>``) and must write the result itself.  At one layer we overwrite its
residual stream at that position with the donor's state at the donor's read
position (B': same tokens; A: the ``=`` of the A-format prefix), then decode
greedily and parse the value.

* Same-problem patching: does importing the donor's state raise B's accuracy?
  ``transfer`` is the rate at which B then writes what the donor itself writes.
* Counterfactual patching (minimal pairs): the donor reads the op-swapped
  partner problem.  ``cf_transfer`` is the rate at which the receiver writes the
  *partner's* result, i.e. the state causally carries the value and the receiver
  can read it out.
"""
from __future__ import annotations

import re

from offload.mech.model_io import greedy_continue, n_layers, residuals
from offload.mech.positions import step_positions
from offload.numfmt import numbers_equal, parse_number
from offload.prompts import TOOL_PROMPT

WRITTEN = re.compile(r"^\s*(?:<result>)?\s*\$?(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")


def written_value(text: str) -> str | None:
    m = WRITTEN.match(text)
    return m.group(1) if m else None


def _same(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    x, y = parse_number(a), parse_number(b)
    return x is not None and y is not None and numbers_equal(x, y)


def _prep(tokenizer, problem, fmt, step, system):
    ids, steps = step_positions(tokenizer, problem, fmt, system)
    s = steps[step]
    return ids[: s.read + 1], s


def patch_experiment(receiver, donor, tokenizer, items: list[dict], receiver_fmt: str = "B", donor_fmt: str = "B",
                     layers=None, max_new_tokens: int = 12, system: str = TOOL_PROMPT) -> dict:
    """``items``: ``{"receiver": problem, "donor": problem, "step": k}`` (donor problem = receiver
    problem for same-problem patching, the op-swapped partner for counterfactual patching;
    ``donor_step`` may differ).  Returns per-item records and per-layer rates."""
    layers = list(range(n_layers(receiver) + 1)) if layers is None else list(layers)
    records = []
    for it in items:
        r_ids, r_pos = _prep(tokenizer, it["receiver"], receiver_fmt, it["step"], system)
        d_ids, d_pos = _prep(tokenizer, it["donor"], donor_fmt, it.get("donor_step", it["step"]), system)
        base_out = written_value(greedy_continue(receiver, tokenizer, r_ids, max_new_tokens))
        donor_out = written_value(greedy_continue(donor, tokenizer, d_ids, max_new_tokens))
        D = residuals(donor, d_ids, [len(d_ids) - 1], layers)[0]  # (n_layers, d)
        import torch

        per_layer = {}
        for j, L in enumerate(layers):
            v = torch.as_tensor(D[j])
            per_layer[L] = written_value(greedy_continue(receiver, tokenizer, r_ids, max_new_tokens,
                                                         patch_spec=(L, len(r_ids) - 1, v)))
        records.append({
            "receiver": it["receiver"]["id"], "donor": it["donor"]["id"], "step": it["step"],
            "gold": r_pos.value, "donor_gold": d_pos.value, "baseline": base_out, "donor_out": donor_out,
            "patched": per_layer,
        })
    return {"layers": layers, "records": records, "summary": summarize_patching(records, layers)}


def summarize_patching(records: list[dict], layers) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    out = {
        "n": n,
        "baseline_accuracy": sum(_same(r["baseline"], r["gold"]) for r in records) / n,
        "donor_accuracy": sum(_same(r["donor_out"], r["donor_gold"]) for r in records) / n,
        "per_layer": {},
    }
    cf = any(r["donor"] != r["receiver"] for r in records)
    for L in layers:
        p = [r["patched"][L] if L in r["patched"] else r["patched"].get(str(L)) for r in records]
        row = {
            "accuracy": sum(_same(x, r["gold"]) for x, r in zip(p, records)) / n,
            "transfer": sum(_same(x, r["donor_out"]) for x, r in zip(p, records)) / n,
        }
        if cf:
            row["cf_transfer"] = sum(_same(x, r["donor_gold"]) for x, r in zip(p, records)) / n
        out["per_layer"][L] = row
    return out
