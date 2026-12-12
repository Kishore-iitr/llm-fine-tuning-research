"""Estimate GPU-hours per stage on Kaggle T4 x2 (or any GPU, given throughputs).

Token counts come from the processed data (Qwen2.5 tokenizer); throughput is an
assumption until the first Kaggle job measures it (``kaggle_check.py train``
prints training tokens/s; ``evaluate.py`` summaries record seconds per
deployment).  Two scenarios are printed: ``expected`` and ``slow`` (half the
throughput).

    python3 -X utf8 scripts/estimate_gpu_hours.py
    python3 -X utf8 scripts/estimate_gpu_hours.py --train-tps 1500 --gen-tps 1200   # after measuring

Sizes follow configs/base.yaml: ``train_size`` (ArithChain 5,000), ``eval.test_size``
(ArithChain 400 per band) and ``eval.passk_seeds`` (pass@k on seed 0 only).  Training
speed assumes the T4 recipe (configs/kaggle_t4.yaml): batch 2 without gradient
checkpointing, with Liger kernels; condition C (long programs) keeps checkpointing.

Kaggle charges quota per hour of a GPU session, whether it uses one T4 or both, so
running one worker per GPU halves the session-hours (``--workers 2``).
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.flags.no_user_site:
    site.addsitedir(site.getusersitepackages())

import argparse  # noqa: E402
import statistics as st  # noqa: E402
from collections import defaultdict  # noqa: E402

from offload.config import load_base, load_runs, recipe, train_size  # noqa: E402
from offload.eval.run import passk_applies, test_set_size  # noqa: E402
from offload.data.io import read_jsonl  # noqa: E402

PARAMS = {"qwen2.5-1.5b": 1.54, "llama3.2-1b": 1.24, "smollm2-1.7b": 1.71, "qwen2.5-3b": 3.09}  # billions
PAD = 1.15  # padding to the longest sequence in a batch
GEN_SLACK = 1.6  # generated tokens vs gold-trace length (looping, truncation, extra rounds)
CKPT_COST = 1.3  # gradient checkpointing recomputes the forward pass: ~1.3x the training time
TEST = {"gsm8k": 1319, "gsm_hard": 1319, "math500": 238, "arithchain_band": 1000}  # problems in the files


def mean_lengths(tok, base) -> dict:
    from offload.data.build import tokenize_example, training_examples
    from offload.formats import render_problem

    out = {}
    for ds, cond in [("gsm8k", "A"), ("gsm8k", "B"), ("gsm8k", "nB"), ("arithchain", "B"), ("arithchain", "C")]:
        ex = training_examples(ds, cond, ROOT / "data", limit=train_size(base, ds))
        out[(ds, cond)] = (len(ex), st.mean(len(tokenize_example(tok, e, check=False)) for e in ex[:800]))
    gen = {}
    for name, f in [("gsm8k", "gsm8k/test.jsonl"), ("arithchain", "arithchain/test_d4.jsonl")]:
        rows = [r for r in read_jsonl(ROOT / "data" / "processed" / f) if r.get("segments")]
        gen[name] = st.mean(len(tok(render_problem(r, "B").text)["input_ids"]) for r in rows[:500])
    lk = ROOT / "data" / "processed" / "lookup" / "candidates.jsonl"
    if lk.exists():  # the lookup arm (configs/runs/lookup.yaml): lengths from the candidate questions
        from offload.lookup.data import LOOKUP_PROMPT, render

        rows = read_jsonl(lk)[:800]
        for fmt in ("A", "B"):
            ex = [{"system": LOOKUP_PROMPT, "user": q["question"], "assistant": render(q, fmt)[0],
                   "runtime_spans": [list(x) for x in render(q, fmt)[1]], "mask_runtime": False} for q in rows]
            out[("lookup", fmt)] = (5000, st.mean(len(tokenize_example(tok, e, check=False)) for e in ex))
        gen["lookup"] = st.mean(len(tok(render(q, "B")[0])["input_ids"]) for q in rows)
    out["gen"] = gen
    return out


def train_tokens(run, base, L) -> float:
    r = recipe(base, run)
    key = {"A": "A", "nA": "nB", "nB": "nB", "nBp": "nB", "C": "C"}.get(run.condition, "B")
    if run.condition == "recovery":
        n, mean = L[("gsm8k", "A")]
        return r["max_steps"] * r["effective_batch"] * mean * PAD
    if run.dataset == "gsm8k" and key == "C":
        n, mean = L[("gsm8k", "B")][0], L[("gsm8k", "B")][1] * 1.3  # programs: ~30% longer than B traces
    else:
        n, mean = L[(run.dataset, key)] if (run.dataset, key) in L else L[(run.dataset, "B")]
    return n * r["epochs"] * mean * PAD


def eval_tokens(run, L, base, passk: bool = True) -> float:
    g, ev = L["gen"], base["eval"]
    if run.dataset == "lookup":  # 500 test questions x D1-D5, no pass@k
        return 5 * 500 * g["lookup"] * GEN_SLACK
    if run.condition == "recovery":  # GSM8K, D2-D4, final adapter + 2 intermediate ones
        return 3 * 3 * TEST["gsm8k"] * g["gsm8k"] * GEN_SLACK
    n = {ts: test_set_size(ts, ev.get("test_size")) or TEST[ts] for ts in ("gsm8k", "gsm_hard", "math500")}
    arith = 5 * (test_set_size("arithchain_d2", ev.get("test_size")) or TEST["arithchain_band"])
    per_dep = sum(n.values()) * g["gsm8k"] + arith * g["arithchain"]
    tot = 5 * per_dep * GEN_SLACK
    if passk and passk_applies(run.seed, ev.get("passk_seeds")):
        tot += ev["passk_subset"] * ev["passk_n"] * g["gsm8k"] * GEN_SLACK
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tps", type=float, default=1700,
                    help="training tokens/s for a 1.5B model on one T4 with the kaggle_t4 recipe (no gradient "
                         "checkpointing, Liger); assumed 1.3x the 1,300 tok/s assumed with checkpointing")
    ap.add_argument("--gen-tps", type=float, default=1500, help="vLLM generated tokens/s, 1.5B model, one GPU")
    ap.add_argument("--coder-tps", type=float, default=800, help="vLLM tokens/s for Coder-7B over both T4s")
    ap.add_argument("--workers", type=int, default=2, help="GPUs used in parallel in one session")
    ap.add_argument("--weekly", type=float, default=30, help="Kaggle GPU quota per week (session-hours)")
    ap.add_argument("--runs", nargs="+", default=["configs/runs/pilot.yaml", "configs/runs/main.yaml",
                                                  "configs/runs/scale.yaml"])
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(ROOT / "data" / "tokenizers" / "qwen2.5"))
    base = load_base()
    L = mean_lengths(tok, base)

    def hours(tokens: float, tps: float, params: float = 1.54) -> float:
        return tokens / (tps * 1.54 / params) / 3600

    print(f"assumed throughput (expected): train {args.train_tps:.0f} tok/s, generate {args.gen_tps:.0f} tok/s "
          f"per T4 for a 1.5B model (scaled by parameter count); 'slow' = half")
    pool = 5837
    coder = (pool * 250 + 0.3 * pool * 4 * 250) / args.coder_tps / 3600
    print(f"\nC programs (Coder-7B, TP 2, both T4s): {coder:.1f} session-h expected, {2 * coder:.1f} slow")
    for path in args.runs:
        runs = load_runs(ROOT / path)
        groups: dict = defaultdict(lambda: [0, 0.0, 0.0])
        for r in runs:
            p = PARAMS.get(r.model, 1.54)
            label = f"{r.model} {r.dataset} " + ("recovery" if r.condition == "recovery" else
                                                 "full-FT" if r.full_ft else
                                                 "native" if r.condition.startswith("n") else
                                                 "mixtures" if r.condition.startswith("M-") else "A/B/B'/C")
            g = groups[label]
            g[0] += 1
            slow = (3 if r.full_ft else 1) * (CKPT_COST if r.condition == "C" else 1)  # C keeps checkpointing
            g[1] += hours(train_tokens(r, base, L), args.train_tps, p) * slow
            g[2] += hours(eval_tokens(r, L, base, passk="pilot" not in path), args.gen_tps, p)
        print(f"\n{path}  ({len(runs)} runs)   GPU-hours on T4: train + eval = total -> session-hours with "
              f"{args.workers} workers (expected / slow)")
        tot = 0.0
        for label, (n, tr, ev) in groups.items():
            s = (tr + ev) / args.workers
            tot += s
            print(f"  {label:42s} {n:3d} runs  {tr:6.1f} + {ev:6.1f} = {tr + ev:6.1f}  ->  {s:6.1f} / {2 * s:6.1f}")
        print(f"  {'total':42s}                                ->  {tot:6.1f} / {2 * tot:6.1f} session-h "
              f"= {tot / args.weekly:.1f} / {2 * tot / args.weekly:.1f} weeks of a {args.weekly:.0f} h quota")


if __name__ == "__main__":
    main()
