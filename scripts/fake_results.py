"""Build a SYNTHETIC results tree (runs/ layout, invented numbers) to try the reporting
pipeline - analyze.py, report.py, make_figures.py, pilot_gate.py - before real results exist.

    python3 -X utf8 scripts/fake_results.py --out results_fake/runs
    python3 -X utf8 scripts/analyze.py --runs-dir results_fake/runs --out results_fake/analysis
    python3 -X utf8 scripts/report.py --analysis results_fake/analysis/analysis.json --runs-dir results_fake/runs \
        --out results_fake/report
    python3 -X utf8 scripts/make_figures.py --analysis results_fake/analysis/analysis.json \
        --runs-dir results_fake/runs --out results_fake/figures

Every number here is made up (a "dependence" pattern: B and B' lose accuracy when the tool is
removed, more at more digits, and recover with A-format data).  Never mix this tree with real runs:
each run.json carries "synthetic": true and every figure built from it must not be reported.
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

import numpy as np  # noqa: E402

from offload.data.io import write_json, write_jsonl  # noqa: E402
from offload.eval.metrics import summarize  # noqa: E402

MODEL = "qwen2.5-1.5b"
DEPS = ["D1", "D2", "D3", "D4", "D5"]
# accuracy under (D1, D2, D3, D4, D5) on GSM8K for each condition
BASE_ACC = {"base": [.55, .62, .63, .64, .50], "A": [.66, .68, .68, .68, .60], "B": [.74, .41, .52, .55, .66],
            "Bp": [.74, .47, .57, .60, .67], "C": [.76, .30, .45, .50, .65]}
SET_SHIFT = {"gsm8k": 0.0, "gsm_hard": -0.30, "math500": -0.15}
LAYERS = list(range(0, 29))


def _rows(rng, n: int, acc: float, dep: str, cond: str) -> list[dict]:
    rows = []
    for i in range(n):
        correct = bool(rng.random() < acc)
        phantom = dep in ("D2", "D3") and cond in ("B", "Bp", "C") and rng.random() < (0.8 if dep == "D2" else 0.3)
        inv = ([{"invented": "12", "correct": bool(rng.random() < (0.35 if cond == "B" else 0.5)),
                 "tagged": bool(rng.random() < 0.7)}] if phantom else [])
        ovr = ([{"used": True, "ambiguous": False, "silent_override": bool(rng.random() < 0.2),
                 "recalled": bool(rng.random() < 0.05)}] if dep == "D5" and cond != "base" and rng.random() < 0.3 else [])
        err = None if correct else rng.choice(["arithmetic", "planning", "format"],
                                              p=[.6, .3, .1] if cond in ("B", "Bp", "C") else [.4, .5, .1])
        rows.append({"id": f"p{i}", "sample": 0, "correct": correct, "readable": err != "format",
                     "parse_source": "answer_line", "n_tokens": int(rng.integers(120, 400)),
                     "truncated": bool(err == "format" and rng.random() < 0.5), "finish": "stop",
                     "n_calls": int(rng.integers(0, 4)), "phantom_call": phantom, "invented": inv, "overrides": ovr,
                     "leak": False, "error_type": err})
    return rows


def _write_eval(d: Path, rng, cond: str, acc_by_set: dict, n: int, deps=DEPS, passk: bool = True, tf: bool = True):
    for ts, accs in acc_by_set.items():
        for dep, acc in zip(DEPS, accs):
            if dep not in deps:
                continue
            rows = _rows(rng, n, float(np.clip(acc + rng.normal(0, 0.01), 0.02, 0.98)), dep, cond)
            write_jsonl(d / ts / dep / "scored.jsonl", rows)
            write_json(d / ts / dep / "summary.json", summarize(rows, dep))
        if passk and ts == "gsm8k":
            a4 = accs[3]
            per = [{"id": f"p{i}", "n": 64, "c": 0, **{f"pass@{k}": float(np.clip(
                a4 + (1 - a4) * (1 - 0.5 ** np.log2(k)) * (0.9 if cond != "B" else 0.8) + rng.normal(0, .03), 0, 1))
                for k in (1, 4, 16, 64)}} for i in range(n)]
            write_json(d / ts / "passk_D4.json", {"summary": {}, "per_problem": per})
        if tf and not ts.startswith("math"):
            for fmt in ("A", "B"):
                p_ok = {"A": .92, "B": .70, "Bp": .82, "C": .65, "base": .85}[cond] - (0.05 if fmt == "A" and cond in (
                    "B", "Bp") else 0)
                items = [{"id": f"p{i}", "step": s, "expr": "1+1", "gold": "2", "fmt": fmt,
                          "pred": "2", "correct": bool(rng.random() < p_ok)} for i in range(n) for s in range(2)]
                write_jsonl(d / ts / f"teacher_forced_{fmt}.jsonl", items)
    write_json(d / "summary.json", {"synthetic": True})


def _mech(d: Path, rng, cond: str, peak: float):
    L = len(LAYERS)
    curve = [float(np.clip(0.1 + (peak - 0.1) / (1 + np.exp(-(l - 14) / 2.5)) + rng.normal(0, .01), 0, 1))
             for l in LAYERS]
    op = [float(np.clip(0.1 + 0.75 / (1 + np.exp(-(l - 6) / 2)), 0, 1)) for l in LAYERS]
    best = int(np.argmax(curve))
    probes = {"layers": LAYERS, "n_steps": 1000, "probes": {
        "read/units": {"circular": [{"accuracy": a, "chance": .1, "n": 900} for a in curve],
                       "classifier": [{"accuracy": a * .95, "chance": .1, "n": 900} for a in curve],
                       "best_layer": LAYERS[best], "null_at_best": {"mean": .1, "p95": .13, "n_perm": 10}},
        "operand1/units": {"circular": [{"accuracy": a, "chance": .1, "n": 900} for a in op],
                           "best_layer": 20, "null_at_best": {"mean": .1, "p95": .13, "n_perm": 10}}},
        "controls": {"copy_baseline/units": {"accuracy": .18, "n": 900}, "operand0_own_units": [.9] * L},
        "op_swap": {"layers": LAYERS, "results": [{"n_pairs": 400, "both_correct": a * a, "member_accuracy": a,
                                                   "same_prediction": .1} for a in curve]},
        "ownership": {"related": ["operand0/place0"], "layer": LAYERS[best], "place": 0, "circular": {
            "target_before": {"accuracy": curve[best]}, "target_after": {"accuracy": curve[best] * .8, "chance": .1},
            "related_after": {"operand0/place0": {"accuracy": .11}}}}}
    write_json(d / "mech" / "probes_arithchain.json", probes)
    write_json(d / "mech" / "lens_arithchain.json", {"top1": [max(0.0, c - .25) for c in curve]})


def build(out: Path, n: int = 200, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    acc_sets = lambda c: {ts: [a + sh for a in BASE_ACC[c]] for ts, sh in SET_SHIFT.items()}  # noqa: E731

    def arith(c, k):  # accuracy by digit band: tool-trained conditions fall faster without the tool
        drop = {"A": .07, "B": .14, "Bp": .12, "C": .16, "base": .09}[c]
        return [min(.97, BASE_ACC[c][0] + .15)] + [max(.03, a + .15 - drop * (k - 2)) for a in BASE_ACC[c][1:]]

    for c in ("A", "B", "Bp", "C"):
        for dataset in ("gsm8k", "arithchain"):
            if dataset == "arithchain" and c == "C":
                continue
            for s in range(3):
                name = f"{MODEL}__{dataset}__{c}__s{s}"
                d = out / name
                write_json(d / "run.json", {"run": {"model": MODEL, "dataset": dataset, "condition": c, "seed": s,
                                                    "full_ft": False}, "synthetic": True})
                sets = acc_sets(c) if dataset == "gsm8k" else {f"arithchain_d{k}": arith(c, k) for k in range(2, 7)}
                _write_eval(d / "eval", rng, c, sets, n)
                if dataset == "arithchain" and s == 0:
                    _mech(d, rng, c, {"A": .92, "B": .55, "Bp": .78}.get(c, .6))
    d = out / f"{MODEL}__base"
    _write_eval(d / "eval", rng, "base", {**acc_sets("base"), **{f"arithchain_d{k}": arith("base", k)
                                                               for k in range(2, 7)}}, n)
    _mech(d, rng, "base", .7)
    # recovery from B: n A-format examples move D2-D4 accuracy from B's toward A's
    for rn in (16, 64, 256, 1024):
        frac = np.log2(rn) / 10
        for s in range(3):
            name = f"{MODEL}__gsm8k__recovery__s{s}__rec{rn}"
            d = out / name
            write_json(d / "run.json", {"run": {"model": MODEL, "dataset": "gsm8k", "condition": "recovery", "seed": s,
                                                "full_ft": False, "recovery_n": rn}, "synthetic": True})
            acc = [b + (a - b) * frac for a, b in zip(BASE_ACC["A"], BASE_ACC["B"])]
            for ev, f in (("eval", 1.0), ("eval_step48", .5), ("eval_step96", .8)):
                _write_eval(d / ev, rng, "B", {"gsm8k": [BASE_ACC["B"][i] + (acc[i] - BASE_ACC["B"][i]) * f
                                                         for i in range(5)]}, n, deps=["D2", "D3", "D4"],
                            passk=False, tf=False)
    # patching B' -> B and A -> B, CKA
    B = out / f"{MODEL}__arithchain__B__s0"
    for donor, gain in (("Bp", .25), ("A", .15)):
        per = {L: {"accuracy": .35 + gain / (1 + np.exp(-(L - 13) / 2)) * (1 if L < 22 else .6), "transfer": .3}
               for L in LAYERS}
        cf = {L: {"accuracy": .2, "transfer": .2, "cf_transfer": .3 / (1 + np.exp(-(L - 12) / 2))} for L in LAYERS}
        write_json(B / "mech" / f"patch_from_{MODEL}__arithchain__{donor}__s0.json", {
            "same": {"summary": {"n": 400, "baseline_accuracy": .35, "donor_accuracy": .7, "per_layer": per}},
            "counterfactual": {"summary": {"n": 400, "baseline_accuracy": .3, "donor_accuracy": .6, "per_layer": cf}}})
        write_json(B / "mech" / f"cka_vs_{MODEL}__arithchain__{donor}__s0_arithchain.json",
                   {"read": [float(1 - (0.3 if donor == "A" else .15) / (1 + np.exp(-(L - 15) / 3))) for L in LAYERS]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results_fake" / "runs"))
    ap.add_argument("--n", type=int, default=200, help="problems per test set")
    args = ap.parse_args()
    print(f"[fake] SYNTHETIC results in {build(Path(args.out), args.n)} (do not report)")


if __name__ == "__main__":
    main()
