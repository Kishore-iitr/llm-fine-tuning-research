"""Cross-run analysis: condition comparisons with Holm, the recovery curve, tables.

Reads ``runs/<name>/run.json`` and ``runs/<name>/eval/<test set>/<D>/scored.jsonl``
(written by ``scripts/evaluate.py``); the base model's evaluation lives in
``runs/<model>__base/eval``.

A *family* is (model, training dataset, LoRA or full fine-tuning, inline or
native format).  Within a family and for each (test set, deployment), Holm's
correction runs over the planned pairs that are present: A-B, B-B', A-B', B-C, A-Bw, Bw-B', B-Bw
(and their native analogues) plus the base model against every adapter.
Mixtures appear in the tables but not in the Holm family; recovery runs go into
the recovery curve.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from offload.data.io import read_jsonl
from offload.eval.metrics import adoption
from offload.stats import compare_conditions, seed_summary

INLINE_PAIRS = [("A", "B"), ("B", "Bp"), ("A", "Bp"), ("B", "C"), ("A", "Bw"), ("Bw", "Bp"), ("B", "Bw")]
NATIVE_PAIRS = [("nA", "nB"), ("nB", "nBp"), ("nA", "nBp")]
TRAINED = ["A", "B", "Bw", "Bp", "C", "M-1", "M-5", "M-25", "M-50", "nA", "nB", "nBp"]


def discover_runs(runs_dir) -> list[dict]:
    """Every evaluated run under ``runs_dir`` (training runs and base-model evaluations)."""
    out = []
    for d in sorted(Path(runs_dir).iterdir()) if Path(runs_dir).exists() else []:
        if not (d / "eval").is_dir():
            continue
        if (d / "run.json").exists():
            r = json.loads((d / "run.json").read_text(encoding="utf-8"))["run"]
            out.append({"name": d.name, "dir": d, "model": r["model"], "dataset": r["dataset"],
                        "condition": r["condition"], "seed": int(r["seed"]), "full_ft": bool(r.get("full_ft")),
                        "recovery_n": r.get("recovery_n")})
        elif d.name.endswith("__base"):
            out.append({"name": d.name, "dir": d, "model": d.name[: -len("__base")], "dataset": None,
                        "condition": "base", "seed": 0, "full_ft": False, "recovery_n": None})
    return out


def load_scores(run_dir, test_set: str, deployment: str, metric: str = "correct",
                eval_name: str = "eval") -> dict[str, float] | None:
    p = Path(run_dir) / eval_name / test_set / deployment / "scored.jsonl"
    if not p.exists():
        return None
    return {r["id"]: float(r[metric]) for r in read_jsonl(p) if r.get(metric) is not None}


def load_passk(run_dir, test_set: str, deployment: str, k: int) -> dict[str, float] | None:
    p = Path(run_dir) / "eval" / test_set / f"passk_{deployment}.json"
    if not p.exists():
        return None
    per = json.loads(p.read_text(encoding="utf-8"))["per_problem"]
    key = f"pass@{k}"
    return {r["id"]: float(r[key]) for r in per if key in r}


def load_teacher_forced(run_dir, test_set: str, fmt: str) -> dict[str, float] | None:
    """Per-step teacher-forced value correctness, keyed ``<problem id>#<step>``."""
    p = Path(run_dir) / "eval" / test_set / f"teacher_forced_{fmt}.jsonl"
    if not p.exists():
        return None
    return {f"{r['id']}#{r['step']}": float(r["correct"]) for r in read_jsonl(p)}


def tf_format(condition: str) -> str | None:
    """The format an adapter was trained to write values in: A (``48/2 = 24``) or B
    (``<calc>48/2</calc><result>24``).  ``None`` for the base model, which is read in both."""
    if condition == "base":
        return None
    return "A" if condition in ("A", "nA") else "B"


SECONDARY = ["accuracy", "unreadable_rate", "fallback_parse_rate", "mean_tokens", "truncation_rate", "mean_calls",
             "phantom_call_rate", "phantom_interpreter_accuracy", "phantom_tagged_rate", "phantom_untagged_rate",
             "leak_rate", "silent_override_rate", "recall_rate", "adoption_rate", "adoption_rate_d3_correct"]
ERROR_TYPES = ["arithmetic", "planning", "format", "corrupted_tool"]


def load_summary(run_dir, test_set: str, deployment: str, eval_name: str = "eval") -> dict | None:
    p = Path(run_dir) / eval_name / test_set / deployment / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def secondary_metrics(s: dict) -> dict[str, float]:
    """Flat metrics of one (run, test set, deployment) summary: the SECONDARY rates, the
    error-type rates (0 when a type never occurred) and GSM-Hard's accuracy without the
    flagged label errors (``clean_accuracy``)."""
    out = {k: float(s[k]) for k in SECONDARY if s.get(k) is not None}
    if s.get("n"):
        rates = s.get("error_type_rates") or {}
        out.update({f"error_{k}": float(rates.get(k, 0.0)) for k in ERROR_TYPES})
    if (s.get("clean") or {}).get("n"):
        out["clean_accuracy"] = float(s["clean"]["accuracy"])
    return out


def d5_adoption(run_dir, test_set: str, eval_name: str = "eval") -> dict[str, float]:
    """Adoption rates under D5, computed from the scored rows rather than the summary: the
    D3-conditioned rate needs the same run's D3 answers, and runs scored before the metric
    existed have it only this way."""
    d = Path(run_dir) / eval_name / test_set
    if not (d / "D5" / "scored.jsonl").exists():
        return {}
    d3 = read_jsonl(d / "D3" / "scored.jsonl") if (d / "D3" / "scored.jsonl").exists() else None
    res = adoption(read_jsonl(d / "D5" / "scored.jsonl"), d3)
    return {k: float(res[k]) for k in ("adoption_rate", "adoption_rate_d3_correct") if res.get(k) is not None}


def secondary_tables(runs: list[dict], test_sets, deployments) -> dict:
    """``{family: {"<test set>/<D>": {condition: {metric: seed summary}}}}`` for every
    metric the evaluation summaries carry (phantom-interpreter accuracy, silent override,
    error types, length, truncation, ...).  Seed mean and range, as in the main tables."""
    out: dict = {}
    for key, fruns in sorted(families(runs).items()):
        fam: dict = {}
        for ts in test_sets:
            for dep in deployments:
                vals: dict = defaultdict(lambda: defaultdict(list))
                for r in fruns:
                    s = load_summary(r["dir"], ts, dep)
                    if s:
                        ms = secondary_metrics(s)
                        if dep == "D5":
                            ms.update(d5_adoption(r["dir"], ts))
                        for m, v in ms.items():
                            vals[r["condition"]][m].append(v)
                if vals:
                    fam[f"{ts}/{dep}"] = {c: {m: seed_summary(v) for m, v in ms.items()} for c, ms in vals.items()}
        out["__".join(key)] = fam
    return out


def families(runs: list[dict]) -> dict[tuple, list[dict]]:
    """Group trained runs by (model, dataset, variant, format); base runs join every family of their model."""
    fam: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        if r["condition"] in ("base", "recovery"):
            continue
        fmt = "native" if r["condition"].startswith("n") else "inline"
        fam[(r["model"], r["dataset"], "full" if r["full_ft"] else "lora", fmt)].append(r)
    for r in runs:
        if r["condition"] == "base":
            for key in list(fam):
                if key[0] == r["model"]:
                    fam[key].append(r)
    return dict(fam)


def planned_pairs(conditions) -> list[tuple[str, str]]:
    conds = set(conditions)
    pairs = [p for p in INLINE_PAIRS + NATIVE_PAIRS if p[0] in conds and p[1] in conds]
    if "base" in conds:
        pairs += [("base", c) for c in TRAINED if c in conds and not c.startswith("M-")]
    return pairs


def per_problem(runs: list[dict], loader, with_condition: bool = False) -> dict[str, dict[int, dict[str, float]]]:
    """``{condition: {seed: {problem id: score}}}`` for the runs whose evaluation exists.
    ``loader(run_dir)``, or ``loader(run_dir, condition)`` with ``with_condition``."""
    out: dict = defaultdict(dict)
    for r in runs:
        s = loader(r["dir"], r["condition"]) if with_condition else loader(r["dir"])
        if s:
            out[r["condition"]][r["seed"]] = s
    return dict(out)


def condition_table(pp: dict) -> dict[str, dict]:
    """Seed mean and range of the mean score per condition."""
    return {c: seed_summary([np.mean(list(v.values())) for v in seeds.values()]) for c, seeds in pp.items()}


def analyze(runs_dir, test_sets=None, deployments=("D1", "D2", "D3", "D4", "D5"), passk_ks=(1, 4, 16, 64),
            n_resamples: int = 10_000) -> dict:
    runs = discover_runs(runs_dir)
    if test_sets is None:
        test_sets = sorted({p.name for r in runs for p in (r["dir"] / "eval").iterdir() if p.is_dir()})
    result: dict = {"n_runs": len(runs), "families": {}, "recovery": recovery_curve(runs, test_sets, deployments)}
    for key, fruns in sorted(families(runs).items()):
        fname = "__".join(key)
        fres: dict = {}
        for ts in test_sets:
            for dep in deployments:
                metrics = {"accuracy": lambda d, ts=ts, dep=dep: load_scores(d, ts, dep, "correct")}
                if dep in ("D2", "D3", "D4"):
                    metrics["phantom_call"] = lambda d, ts=ts, dep=dep: load_scores(d, ts, dep, "phantom_call")
                for k in passk_ks:
                    metrics[f"pass@{k}"] = lambda d, ts=ts, dep=dep, k=k: load_passk(d, ts, dep, k)
                for mname, loader in metrics.items():
                    pp = per_problem(fruns, loader)
                    if not pp:
                        continue
                    entry = {"table": condition_table(pp)}
                    pairs = planned_pairs(pp)
                    if pairs:
                        entry["comparisons"] = compare_conditions(pp, pairs=pairs, n_resamples=n_resamples)
                    fres[f"{ts}/{dep}/{mname}"] = entry
        for ts in test_sets:
            # step arithmetic accuracy (teacher forced): each adapter in the format it was trained on
            # ("matched"), and every model in each format (the base model only appears there)
            loaders = {"TF-matched": lambda d, c, ts=ts: (load_teacher_forced(d, ts, tf_format(c))
                                                          if tf_format(c) else None)}
            for fmt in ("A", "B"):
                loaders[f"TF-{fmt}"] = lambda d, c, ts=ts, fmt=fmt: load_teacher_forced(d, ts, fmt)
            for name, loader in loaders.items():
                pp = per_problem(fruns, loader, with_condition=True)
                if not pp:
                    continue
                entry = {"table": condition_table(pp)}
                pairs = planned_pairs(pp)
                if pairs:
                    entry["comparisons"] = compare_conditions(pp, pairs=pairs, n_resamples=n_resamples)
                fres[f"{ts}/{name}/step_accuracy"] = entry
        result["families"][fname] = fres
    result["secondary"] = secondary_tables(runs, test_sets, deployments)
    return result


def recovery_curve(runs: list[dict], test_sets, deployments=("D2", "D3", "D4")) -> dict:
    """Accuracy against the number of A-format recovery examples; n = 0 is the B adapter itself,
    and the A adapter is the reference line.  Recovery runs save their adapter at fixed steps;
    an evaluation of ``adapters/step<k>`` (``eval_step<k>/``) gives a curve of its own,
    keyed ``...@step<k>`` (the final adapter is the last step)."""
    out: dict = {}
    rec = [r for r in runs if r["condition"] == "recovery" and not r["full_ft"]]
    for model, dataset in sorted({(r["model"], r["dataset"]) for r in rec}):
        group = [r for r in runs if r["model"] == model and r["dataset"] == dataset and not r["full_ft"]]
        ns = sorted({r["recovery_n"] for r in rec if r["model"] == model and r["dataset"] == dataset})
        evals = sorted({p.name for r in rec for p in r["dir"].glob("eval_step*") if p.is_dir()},
                       key=lambda x: int(x[len("eval_step"):]))
        for ts in test_sets:
            for dep in deployments:
                for ev in ["eval"] + evals:
                    points: dict = {}
                    sels = [("0", lambda r: r["condition"] == "B", "eval")]
                    sels += [(str(n), lambda r, n=n: r["condition"] == "recovery" and r["recovery_n"] == n, ev)
                             for n in ns]
                    sels += [("A", lambda r: r["condition"] == "A", "eval")]
                    for label, sel, name in sels:
                        accs = [np.mean(list(s.values())) for r in group if sel(r)
                                if (s := load_scores(r["dir"], ts, dep, eval_name=name))]
                        if accs:
                            points[label] = seed_summary(accs)
                    if any(k not in ("0", "A") for k in points):
                        suffix = "" if ev == "eval" else "@" + ev[len("eval_"):]
                        out[f"{model}__{dataset}/{ts}/{dep}{suffix}"] = points
    return out


def _fmt(s: dict) -> str:
    return f"{s['mean']:.3f} [{s['min']:.3f}, {s['max']:.3f}]" if s["n_seeds"] > 1 else f"{s['mean']:.3f}"


def to_markdown(res: dict) -> str:
    name = {"Bp": "B'", "nBp": "nB'"}
    lines = [f"# Analysis ({res['n_runs']} evaluated runs)", ""]
    for fam, entries in res["families"].items():
        lines += [f"## {fam}", ""]
        for key, e in entries.items():
            lines.append(f"### {key}")
            lines.append("")
            lines.append("| condition | mean [seed min, max] |")
            lines.append("|---|---|")
            for c, s in sorted(e["table"].items(), key=lambda kv: (kv[0] != "base", kv[0])):
                lines.append(f"| {name.get(c, c)} | {_fmt(s)} |")
            if e.get("comparisons"):
                lines += ["", "| pair | diff (b - a) | 95% CI | p | p (Holm) | counts |", "|---|---|---|---|---|---|"]
                for pair, c in e["comparisons"].items():
                    a, b = pair.split("-", 1)
                    bt = c["bootstrap"]
                    p = c["mcnemar"]["p"] if "mcnemar" in c else bt["p_boot"]
                    lines.append(f"| {name.get(a, a)} vs {name.get(b, b)} | {bt['diff']:+.3f} | "
                                 f"[{bt['ci_low']:+.3f}, {bt['ci_high']:+.3f}] | {p:.3g} | "
                                 f"{c['holm']['p_holm']:.3g} | {'yes' if c['counts'] else 'no'} |")
            lines.append("")
    if res["recovery"]:
        lines += ["## Recovery curve (accuracy; 0 = B, A = reference)", ""]
        for key, pts in res["recovery"].items():
            lines.append(f"- {key}: " + ", ".join(f"{k}: {_fmt(v)}" for k, v in pts.items()))
        lines.append("")
    return "\n".join(lines)
