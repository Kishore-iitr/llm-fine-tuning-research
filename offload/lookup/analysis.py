"""The lookup arm as its own analysis family: per-deployment tables (seed mean and range) and the
planned comparisons A-B, B-B', A-B' (and the same with Bw for B) with Holm, plus secondary metrics.  The base model appears in
the tables, not in the Holm family.

Reads ``runs/<run>/eval_lookup/lookup/<D>/scored.jsonl``; :func:`offload.analysis.discover_runs`
never sees these runs (it looks for ``eval/``), so the arithmetic families are unchanged."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from offload.analysis import load_scores, load_summary
from offload.lookup.evaluate import EVAL_DIR, TEST_SET
from offload.stats import compare_conditions, seed_summary

PAIRS = [("A", "B"), ("B", "Bp"), ("A", "Bp"), ("A", "Bw"), ("Bw", "Bp")]
SECONDARY = ["accuracy", "unreadable_rate", "mean_tokens", "truncation_rate", "mean_calls", "phantom_call_rate",
             "phantom_tagged_rate", "phantom_lookup_accuracy", "leak_rate", "silent_override_rate", "recall_rate"]


def discover_lookup_runs(runs_dir) -> list[dict]:
    out = []
    for d in sorted(Path(runs_dir).iterdir()) if Path(runs_dir).exists() else []:
        if not (d / EVAL_DIR).is_dir():
            continue
        if (d / "run.json").exists():
            r = json.loads((d / "run.json").read_text(encoding="utf-8"))["run"]
            out.append({"name": d.name, "dir": d, "model": r["model"], "condition": r["condition"],
                        "seed": int(r["seed"]), "full_ft": bool(r.get("full_ft"))})
        elif d.name.endswith("__base"):
            out.append({"name": d.name, "dir": d, "model": d.name[: -len("__base")], "condition": "base",
                        "seed": 0, "full_ft": False})
    return out


def analyze_lookup(runs_dir, deployments=("D1", "D2", "D3", "D4", "D5"), n_resamples: int = 10_000) -> dict:
    """``{family: {"lookup/<D>/<metric>": {"table", "comparisons"}, "secondary": ...}}``; {} without runs."""
    runs = discover_lookup_runs(runs_dir)
    fams: dict = defaultdict(list)
    for r in runs:
        if r["condition"] != "base":
            fams[(r["model"], "lookup", "full" if r["full_ft"] else "lora", "inline")].append(r)
    for r in runs:
        if r["condition"] == "base":
            for key in list(fams):
                if key[0] == r["model"]:
                    fams[key].append(r)
    out: dict = {}
    for key, fruns in sorted(fams.items()):
        fres: dict = {}
        for dep in deployments:
            metrics = ["correct"] + (["phantom_call"] if dep in ("D2", "D3", "D4") else [])
            for m in metrics:
                pp: dict = defaultdict(dict)
                for r in fruns:
                    s = load_scores(r["dir"], TEST_SET, dep, m, eval_name=EVAL_DIR)
                    if s:
                        pp[r["condition"]][r["seed"]] = s
                if not pp:
                    continue
                entry = {"table": {c: seed_summary([np.mean(list(v.values())) for v in seeds.values()])
                                   for c, seeds in pp.items()}}
                pairs = [p for p in PAIRS if p[0] in pp and p[1] in pp]
                if pairs:
                    entry["comparisons"] = compare_conditions(dict(pp), pairs=pairs, n_resamples=n_resamples)
                fres[f"{TEST_SET}/{dep}/{'accuracy' if m == 'correct' else m}"] = entry
            sec: dict = defaultdict(lambda: defaultdict(list))
            for r in fruns:
                s = load_summary(r["dir"], TEST_SET, dep, eval_name=EVAL_DIR)
                for k in SECONDARY if s else []:
                    if s.get(k) is not None:
                        sec[r["condition"]][k].append(float(s[k]))
            if sec:
                fres[f"{TEST_SET}/{dep}/secondary"] = {c: {k: seed_summary(v) for k, v in ms.items()}
                                                       for c, ms in sec.items()}
        out["__".join(key)] = fres
    return out


def lookup_markdown(res: dict) -> str:
    name = {"Bp": "B'"}
    lines = ["# Lookup arm (second skill)", ""]
    for fam, entries in res.items():
        lines += [f"## {fam}", ""]
        for key, e in entries.items():
            if key.endswith("/secondary"):
                continue
            lines += [f"### {key}", "", "| condition | mean [seed min, max] |", "|---|---|"]
            for c, s in sorted(e["table"].items(), key=lambda kv: (kv[0] != "base", kv[0])):
                v = f"{s['mean']:.3f} [{s['min']:.3f}, {s['max']:.3f}]" if s["n_seeds"] > 1 else f"{s['mean']:.3f}"
                lines.append(f"| {name.get(c, c)} | {v} |")
            if e.get("comparisons"):
                lines += ["", "| pair | diff (b - a) | 95% CI | p | p (Holm) |", "|---|---|---|---|---|"]
                for pair, c in e["comparisons"].items():
                    a, b = pair.split("-", 1)
                    bt = c["bootstrap"]
                    p = c["mcnemar"]["p"] if "mcnemar" in c else bt["p_boot"]
                    lines.append(f"| {name.get(a, a)} vs {name.get(b, b)} | {bt['diff']:+.3f} | "
                                 f"[{bt['ci_low']:+.3f}, {bt['ci_high']:+.3f}] | {p:.3g} | {c['holm']['p_holm']:.3g} |")
            lines.append("")
    return "\n".join(lines)
