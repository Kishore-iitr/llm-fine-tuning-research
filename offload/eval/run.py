"""Evaluation driver: test sets x deployments, pass@k, teacher-forced steps.

Outputs under ``<out>/``::

    <testset>/<D>/episodes.jsonl   raw episodes (text, segments, calls)
    <testset>/<D>/scored.jsonl     per-episode metrics
    <testset>/<D>/summary.json
    <testset>/passk_<D>.json       per-problem n, c and pass@k
    <testset>/teacher_forced_<fmt>.jsonl / .json
    summary.json                   everything above in one file
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from offload.config import capped
from offload.data.io import read_jsonl, write_json, write_jsonl
from offload.data.splits import fixed_subset
from offload.eval.metrics import analyze_episode, summarize
from offload.eval.passk import pass_at_k
from offload.eval.teacher_forced import run_teacher_forced, summarize_tf
from offload.runtime.engine import Limits, Sampling, run_episodes
from offload.runtime.protocols import get_protocol

TEST_SETS = {
    "gsm8k": "gsm8k/test.jsonl",
    "gsm_hard": "gsm_hard/test.jsonl",
    "math500": "math500/test.jsonl",
    **{f"arithchain_d{d}": f"arithchain/test_d{d}.jsonl" for d in (2, 3, 4, 5, 6)},
}


def protocol_name(condition: str | None) -> str:
    if condition in ("C",):
        return "program"
    if condition in ("nA", "nB", "nBp"):
        return "native"
    return "calc"


def load_test_set(name: str, data_dir, limit: int | None = None) -> list[dict]:
    rows = read_jsonl(Path(data_dir) / "processed" / TEST_SETS[name])
    return rows[:limit] if limit else rows


def test_set_size(name: str, test_size: dict | None) -> int | None:
    """Problems to score for test set ``name`` under ``eval.test_size`` (keyed by family:
    ``arithchain`` covers every ``arithchain_d*`` band).  None: all."""
    family = "arithchain" if name.startswith("arithchain") else name
    return (test_size or {}).get(family)


def passk_applies(seed: int | None, passk_seeds) -> bool:
    """pass@k runs for this seed under ``eval.passk_seeds`` (None: every seed; the base
    model, which has no seed, counts as seed 0)."""
    return passk_seeds is None or (seed or 0) in passk_seeds


def evaluate(
    backend,
    out_dir,
    data_dir,
    condition: str | None = None,
    test_sets=("gsm8k",),
    deployments=("D1", "D2", "D3", "D4", "D5"),
    limit: int | None = None,
    passk: dict | None = None,
    teacher_forced: tuple[str, ...] = ("A", "B"),
    limits: Limits | None = None,
    corrupt_prob: float = 0.2,
    seed: int = 0,
    resume: bool = False,
    deadline: float | None = None,
    test_size: dict | None = None,
) -> dict:
    """``passk``: ``{"n": 64, "ks": [1, 4, 16, 64], "temperature": 0.7, "top_p": 0.95,
    "subset": 500, "deployments": ["D4"], "test_sets": ["gsm8k"]}`` or None (pass@k runs on
    the listed test sets only).  ``test_size``: ``eval.test_size``, the number of problems
    scored per test set (the first N; ``limit`` caps it further).  ``resume``: keep (test set, deployment) results that are
    already on disk, so an interrupted evaluation continues where it stopped.  ``deadline``
    (Unix time): start no new (test set, deployment) unit after it; the summary then has
    ``"incomplete": True`` and no ``summary.json`` is written, so a rerun continues."""
    out_dir = Path(out_dir)
    pname = protocol_name(condition)
    protocol = get_protocol(pname, backend.tokenizer)
    if limits is None:
        limits = Limits(max_new_tokens=protocol.max_new_tokens)
    summary: dict = {"condition": condition, "protocol": pname, "test_sets": {},
                     "requested": _requested(test_sets, deployments, passk, teacher_forced)}
    for ts in test_sets:
        problems = load_test_set(ts, data_dir, capped(limit, test_set_size(ts, test_size)))
        by_id = {p["id"]: p for p in problems}
        ts_sum: dict = {"n_problems": len(problems)}
        for dep in deployments:
            t0 = time.time()
            done = out_dir / ts / dep / "summary.json"
            if resume and done.exists():
                ts_sum[dep] = json.loads(done.read_text(encoding="utf-8"))
                continue
            if deadline is not None and time.time() > deadline:
                summary["incomplete"] = True
                break
            eps = run_episodes(backend, problems, dep, protocol, sampling=Sampling(0.0, 1.0, seed), limits=limits,
                               corrupt_prob=corrupt_prob)
            scored = [analyze_episode(e, by_id[e["id"]], pname, dep) for e in eps]
            d = out_dir / ts / dep
            write_jsonl(d / "episodes.jsonl", eps)
            write_jsonl(d / "scored.jsonl", scored)
            s = summarize(scored, dep)
            if ts == "gsm_hard":
                clean = [r for r in scored if by_id[r["id"]].get("label_error") is None]
                s["clean"] = summarize(clean, dep)
            s["seconds"] = time.time() - t0
            write_json(d / "summary.json", s)
            ts_sum[dep] = s
        if summary.get("incomplete"):
            break
        if passk and ts in passk.get("test_sets", ["gsm8k"]) and not (deadline and time.time() > deadline):
            sub_ids = set(fixed_subset([p["id"] for p in problems], passk.get("subset", 500), tag=f"passk-{ts}"))
            sub = [p for p in problems if p["id"] in sub_ids]
            for dep in passk.get("deployments", ["D4"]):
                done = out_dir / ts / f"passk_{dep}.json"
                if resume and done.exists():
                    ts_sum[f"passk_{dep}"] = json.loads(done.read_text(encoding="utf-8"))["summary"]
                    continue
                eps = run_episodes(backend, sub, dep, protocol, n_samples=passk["n"],
                                   sampling=Sampling(passk["temperature"], passk["top_p"], seed), limits=limits,
                                   corrupt_prob=corrupt_prob)
                counts: dict[str, int] = {p["id"]: 0 for p in sub}
                for e in eps:
                    r = analyze_episode(e, by_id[e["id"]], pname, dep)
                    counts[e["id"]] += r["correct"]
                per = [{"id": i, "n": passk["n"], "c": c, **{f"pass@{k}": pass_at_k(passk["n"], c, k)
                                                              for k in passk["ks"] if k <= passk["n"]}}
                       for i, c in counts.items()]
                res = {f"pass@{k}": sum(p[f"pass@{k}"] for p in per) / len(per) for k in passk["ks"] if k <= passk["n"]}
                res["n_problems"] = len(per)
                write_json(out_dir / ts / f"passk_{dep}.json", {"summary": res, "per_problem": per})
                write_jsonl(out_dir / ts / f"passk_{dep}_episodes.jsonl", eps)
                ts_sum[f"passk_{dep}"] = res
        if teacher_forced and pname == "calc" and any(p.get("segments") for p in problems):
            for fmt in teacher_forced:
                done = out_dir / ts / f"teacher_forced_{fmt}.jsonl"
                if resume and done.exists():
                    ts_sum[f"teacher_forced_{fmt}"] = summarize_tf(read_jsonl(done))
                    continue
                items = run_teacher_forced(backend, problems, fmt)
                write_jsonl(out_dir / ts / f"teacher_forced_{fmt}.jsonl", items)
                ts_sum[f"teacher_forced_{fmt}"] = summarize_tf(items)
        summary["test_sets"][ts] = ts_sum
    if deadline is not None and time.time() > deadline:
        summary["incomplete"] = True
    if not summary.get("incomplete"):
        write_json(out_dir / "summary.json", summary)
    return summary


def _requested(test_sets, deployments, passk, teacher_forced) -> dict:
    return {"test_sets": sorted(test_sets), "deployments": sorted(deployments),
            "passk": sorted(passk.get("test_sets", ["gsm8k"])) if passk else [],
            "passk_deployments": sorted(passk.get("deployments", ["D4"])) if passk else [],
            "teacher_forced": sorted(teacher_forced)}


def eval_is_complete(summary_path, test_sets, deployments, passk=None, teacher_forced=()) -> bool:
    """True if ``summary_path`` (a finished evaluation) already covers this request: every test
    set and deployment, and pass@k and teacher forcing if they are asked for now.  Lets a later
    job add pass@k to runs that an earlier job evaluated without it."""
    summary_path = Path(summary_path)
    if not summary_path.exists():
        return False
    had = json.loads(summary_path.read_text(encoding="utf-8")).get("requested")
    if had is None:  # written before requests were recorded: fall back to the test sets present
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        return set(test_sets) <= set(s.get("test_sets", {})) and not passk and not teacher_forced
    want = _requested(test_sets, deployments, passk, teacher_forced)
    return all(set(want[k]) <= set(had[k]) for k in want)


def print_summary(summary: dict) -> None:
    for ts, s in summary["test_sets"].items():
        for k, v in s.items():
            if isinstance(v, dict) and "accuracy" in v:
                extra = {x: v.get(x) for x in ("phantom_call_rate", "phantom_tagged_rate",
                                                "phantom_untagged_rate", "phantom_interpreter_accuracy",
                                                "silent_override_rate", "adoption_rate", "leak_rate",
                                                "unreadable_rate")
                         if v.get(x) is not None}
                print(f"  {ts:14s} {k:20s} acc={v['accuracy']:.3f} n={v.get('n', v.get('n_steps'))} "
                      + json.dumps(extra))
            elif isinstance(v, dict) and any(x.startswith("pass@") for x in v):
                print(f"  {ts:14s} {k:20s} " + json.dumps(v))
