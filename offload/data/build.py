"""Turn processed problems into training examples for a condition.

Layout under ``data/processed`` (written by ``scripts/build_data.py``)::

    gsm8k/pool.jsonl         every train problem that passed the filters (segments)
    gsm8k/splits.json        {"recovery": [...1024 ids], "val": [...500], "train": [...]}
    gsm8k/test.jsonl         GSM8K test (all 1,319; gold segments where the rewrite passed)
    gsm8k/programs.jsonl     condition-C programs (scripts/generate_programs.py, GPU)
    gsm8k/filter_report.json
    arithchain/train.jsonl, val.jsonl, test_d{2..6}.jsonl, pairs.jsonl

An example is a dict with ``system``, ``user``, ``assistant``, ``runtime_spans``
(character spans in ``assistant``), ``mask_runtime`` and, for the native
format, ``turns``.
"""
from __future__ import annotations

from pathlib import Path

from offload.data.io import read_json, read_jsonl
from offload.data.splits import mixture_formats, recovery_subset
from offload.formats import get_condition, render_problem
from offload.masking import native_turns_from_segments
from offload.prompts import CALCULATOR_TOOL, NATIVE_PROMPT, TOOL_PROMPT


def processed_dir(data_dir) -> Path:
    return Path(data_dir) / "processed"


def load_pool(dataset: str, data_dir) -> dict[str, dict]:
    d = processed_dir(data_dir) / dataset
    if dataset == "gsm8k":
        rows = read_jsonl(d / "pool.jsonl")
        progs = d / "programs.jsonl"
        if progs.exists():
            by_id = {p["id"]: p for p in read_jsonl(progs) if p.get("valid")}
            for r in rows:
                if r["id"] in by_id:
                    r["program"] = {k: by_id[r["id"]][k] for k in ("code", "output", "n_ops")}
        return {r["id"]: r for r in rows}
    if dataset == "arithchain":
        rows = read_jsonl(d / "train.jsonl") + read_jsonl(d / "val.jsonl")
        return {r["id"]: r for r in rows}
    raise ValueError(dataset)


def split_ids(dataset: str, split: str, data_dir, pool: dict[str, dict], require_programs: bool) -> list[str]:
    d = processed_dir(data_dir) / dataset
    if dataset == "gsm8k":
        ids = read_json(d / "splits.json")[split]
    else:
        ids = [i for i, r in pool.items() if r.get("split", "train") == split]
    ids = [i for i in ids if i in pool]
    if require_programs and split != "recovery":
        ids = [i for i in ids if pool[i].get("program")]
        if not ids:
            raise ValueError(f"{dataset}/{split}: no problem has a valid condition-C program; run "
                             "scripts/generate_programs.py first (data/processed/gsm8k/programs.jsonl)")
    return sorted(ids)


def example_for(problem: dict, fmt: str, mask_runtime: bool | str) -> dict:
    if fmt in ("native_A", "native_B"):
        if fmt == "native_A":
            r = render_problem(problem, "A")
            turns = [{"role": "assistant", "content": r.text}]
        else:
            turns = native_turns_from_segments(problem["segments"])
        return {
            "id": problem["id"],
            "fmt": fmt,
            "system": NATIVE_PROMPT,
            "user": problem["question"],
            "turns": turns,
            "tools": [CALCULATOR_TOOL],
            "mask_runtime": mask_runtime,
        }
    r = render_problem(problem, fmt)
    return {
        "id": problem["id"],
        "fmt": fmt,
        "system": TOOL_PROMPT,
        "user": problem["question"],
        "assistant": r.text,
        "runtime_spans": [list(s) for s in r.runtime_spans],
        "mask_runtime": mask_runtime,
    }


def training_examples(
    dataset: str,
    condition: str,
    data_dir,
    split: str = "train",
    require_programs: bool = False,
    mix_seed: int = 0,
    recovery_n: int | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Examples for (dataset, condition).  ``condition`` is A, B, Bw, Bp, C, M-1/M-5/M-25/M-50,
    nA/nB/nBp (native format), or ``recovery`` (A format on the held-out recovery slice)."""
    if dataset == "lookup":  # the second-skill arm (offload/lookup): A, B, Bw and B' only
        from offload.lookup.data import training_examples as lookup_examples

        return lookup_examples(condition, data_dir, split=split, limit=limit)
    pool = load_pool(dataset, data_dir)
    if condition == "recovery":
        ids = split_ids(dataset, "recovery", data_dir, pool, False)
        ids = recovery_subset(ids, recovery_n or len(ids), seed=mix_seed)
        return [example_for(pool[i], "A", False) for i in ids]
    ids = split_ids(dataset, split, data_dir, pool, require_programs or condition == "C")
    if limit:
        ids = ids[:limit]
    if condition.startswith("M-"):
        pct = float(condition[2:])
        fmts = mixture_formats(ids, pct, seed=mix_seed)
        return [example_for(pool[i], fmts[i], fmts[i] == "B") for i in ids]
    cond = get_condition(condition)
    return [example_for(pool[i], cond.fmt, cond.mask_runtime) for i in ids]


def tokenize_example(tokenizer, ex: dict, check: bool = True):
    """Example dict -> :class:`offload.masking.Example`."""
    from offload.masking import build_example, build_native_example

    if "turns" in ex:
        return build_native_example(
            tokenizer, ex["system"], ex["user"], ex["turns"], ex["tools"], ex["mask_runtime"], check=check
        )
    return build_example(
        tokenizer,
        ex["system"],
        ex["user"],
        ex["assistant"],
        [tuple(s) for s in ex["runtime_spans"]],
        ex["mask_runtime"],
        check=check,
    )
