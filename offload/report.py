"""Paper-facing reports built from ``analysis.json`` and the mechanistic outputs.

* :func:`mech_verdicts` - the four claims of the proposal (decodable, not a copy, owned,
  used) as separate pass/fail verdicts per run, with the controls that must pass first.
* :func:`latex_table` / :func:`headline_table` - booktabs tables, seed mean with the seed
  range, a dagger where the difference to B counts (exceeds the seed range, CI excludes 0,
  Holm-corrected planned comparison).
* :func:`macros` - every table number as a LaTeX macro (``numbers.tex``), so the text never
  carries a hand-copied number.
* :func:`secondary_markdown` - the secondary metrics (phantom-interpreter accuracy, silent
  override, error types, length) per condition.

The thresholds below are the operational definitions used in the paper; change them here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# --- verdict thresholds ----------------------------------------------------------------------
MARGIN = 0.02          # "beats the null/copy baseline" means by at least this much accuracy
USED_DELTA = 0.05      # patching B' (or A) -> B must raise B's phantom-interpreter accuracy this much
CF_TRANSFER = 0.10     # counterfactual patching must pull this share of outputs to the donor's value

ORDER = ["base", "A", "B", "Bw", "Bp", "C", "M-1", "M-5", "M-25", "M-50", "nA", "nB", "nBp", "recovery"]
LABEL = {"Bp": "B′", "nBp": "nB′"}
TEX_LABEL = {"base": "Base", "Bp": "B$'$", "nBp": "nB$'$"}
TS_LABEL = {"gsm8k": "GSM8K", "gsm_hard": "GSM-Hard", "math500": "MATH-500 (L1–3)",
            **{f"arithchain_d{d}": f"ArithChain {d}-digit" for d in range(2, 7)}}
TS_TEX = {**TS_LABEL, "math500": "MATH-500 (L1--3)"}


def order_key(c: str):
    return (ORDER.index(c) if c in ORDER else len(ORDER), c)


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --- mechanistic verdicts ----------------------------------------------------------------------

def _best(curve: list[dict]) -> tuple[int, float]:
    accs = [r["accuracy"] for r in curve]
    i = max(range(len(accs)), key=accs.__getitem__)
    return i, accs[i]


def probe_verdicts(probes: dict) -> dict:
    """Verdicts from one ``probes_<set>.json``: controls, decodable, not a copy, owned."""
    out: dict = {"controls": {}, "claims": {}}
    pr = probes.get("probes", {}).get("read/units")
    if pr is None:
        return {"error": "no read/units probe (too few valid steps)"}
    layers = probes["layers"]
    i, acc = _best(pr["circular"])
    null95 = pr["null_at_best"]["p95"]
    chance = pr["circular"][i]["chance"]
    copy = (probes.get("controls", {}).get("copy_baseline/units") or {}).get("accuracy")

    pos = probes.get("controls", {}).get("operand0_own_units")
    out["controls"]["positive"] = {"best_accuracy": max(pos) if pos else None,
                                   "pass": bool(pos) and max(pos) > null95 + MARGIN}
    out["controls"]["null"] = {"null_mean": pr["null_at_best"]["mean"], "null_p95": null95, "chance": chance,
                               # shuffled labels must not decode beyond chance (majority rate or 1/10)
                               "pass": pr["null_at_best"]["mean"] <= max(chance, 0.1) + MARGIN}

    out["claims"]["decodable"] = {"best_layer": layers[i], "accuracy": acc, "null_p95": null95, "copy_baseline": copy,
                                  "pass": acc > null95 + MARGIN and (copy is None or acc > copy + MARGIN)}

    sw = probes.get("op_swap")
    if sw:
        r = sw["results"][sw["layers"].index(layers[i])] if layers[i] in sw["layers"] else None
        if r and r.get("member_accuracy") is not None:
            out["claims"]["not_a_copy"] = {
                "layer": layers[i], "n_pairs": r["n_pairs"], "member_accuracy": r["member_accuracy"],
                "both_correct": r["both_correct"], "same_prediction": r["same_prediction"],
                "pass": r["member_accuracy"] > null95 + MARGIN and r["both_correct"] > r["same_prediction"]}

    own = probes.get("ownership")
    if own and "circular" in own:
        o = own["circular"]
        rel = {k: v["accuracy"] for k, v in o.get("related_after", {}).items()}
        out["claims"]["owned"] = {
            "layer": own["layer"], "before": o["target_before"]["accuracy"], "after": o["target_after"]["accuracy"],
            "chance": o["target_after"]["chance"], "null_p95": null95, "related_after_max": max(rel.values()) if rel else None,
            "pass": o["target_after"]["accuracy"] > null95 + MARGIN}
    return out


def patch_verdict(patch: dict) -> dict:
    """The "used" claim from one ``patch_from_<donor>.json``."""
    out: dict = {}
    same, cf = patch.get("same", {}).get("summary"), patch.get("counterfactual", {}).get("summary")
    if same and same.get("n"):
        gains = {int(L): row["accuracy"] - same["baseline_accuracy"] for L, row in same["per_layer"].items()}
        Lb = max(gains, key=gains.get)
        out["same"] = {"n": same["n"], "baseline": same["baseline_accuracy"], "donor": same["donor_accuracy"],
                       "best_layer": Lb, "best_gain": gains[Lb]}
    if cf and cf.get("n"):
        tr = {int(L): row.get("cf_transfer", 0.0) for L, row in cf["per_layer"].items()}
        Lb = max(tr, key=tr.get)
        out["counterfactual"] = {"n": cf["n"], "best_layer": Lb, "best_cf_transfer": tr[Lb]}
    out["pass"] = bool(out.get("same", {}).get("best_gain", 0) >= USED_DELTA
                       or out.get("counterfactual", {}).get("best_cf_transfer", 0) >= CF_TRANSFER)
    return out


def mech_verdicts(runs_dir) -> dict:
    """``{run name: {set: probe verdicts, "used_from_<donor>": patch verdict}}`` for every
    run (and base model) with a ``mech/`` folder."""
    res: dict = {}
    for d in sorted(Path(runs_dir).glob("*/mech")):
        name = d.parent.name
        entry: dict = {}
        for p in sorted(d.glob("probes_*.json")):
            entry[p.stem[len("probes_"):]] = probe_verdicts(_load(p))
        for p in sorted(d.glob("patch_from_*.json")):
            entry[f"used_from_{p.stem[len('patch_from_'):]}"] = patch_verdict(_load(p))
        for p in sorted(d.glob("patch_value_from_*.json")):
            entry[f"used_from_{p.stem[len('patch_value_from_'):]} (before the first digit)"] = patch_verdict(_load(p))
        for p in sorted(d.glob("cka_vs_*.json")):
            entry[p.stem] = _load(p)
        for p in sorted(d.glob("lens_*.json")):
            lens = _load(p)
            entry[p.stem] = {"top1": lens.get("top1")}
        if entry:
            res[name] = entry
    return res


def _yn(v) -> str:
    return "–" if v is None else ("pass" if v else "fail")


def _f(x, nd=3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def mech_markdown(v: dict) -> str:
    lines = ["# Mechanistic verdicts", "",
             "Read position: `=` for A, `</calc>` for B and B′. Probe: circular, result units digit.",
             f"Thresholds: beat null p95 / copy baseline by {MARGIN}; patching gain ≥ {USED_DELTA} or "
             f"counterfactual transfer ≥ {CF_TRANSFER}. Claims count only if both controls pass.", "",
             "| run | set | controls (pos / null) | decodable (acc @ layer; null p95; copy) | not a copy "
             "(member acc; both / same) | owned (before → after) |", "|---|---|---|---|---|---|"]
    for run, e in v.items():
        for s, pv in e.items():
            if s.startswith(("used_from_", "cka_vs_", "lens_")) or "error" in pv:
                continue
            c, cl = pv["controls"], pv["claims"]
            dec, nc, ow = cl.get("decodable", {}), cl.get("not_a_copy"), cl.get("owned")
            lines.append(
                f"| {run} | {s} | {_yn(c['positive']['pass'])} / {_yn(c['null']['pass'])} | "
                f"{_yn(dec.get('pass'))}: {_f(dec.get('accuracy'))} @ {dec.get('best_layer')}; "
                f"{_f(dec.get('null_p95'))}; {_f(dec.get('copy_baseline'))} | "
                + (f"{_yn(nc['pass'])}: {_f(nc['member_accuracy'])}; {_f(nc['both_correct'])} / "
                   f"{_f(nc['same_prediction'])}" if nc else "–") + " | "
                + (f"{_yn(ow['pass'])}: {_f(ow['before'])} → {_f(ow['after'])}" if ow else "–") + " |")
    lines += ["", "Patching at the read position, and just before the result's first digit where marked: there the last "
              "layers hold the next-token prediction, so read the layer at which the whole value starts to move."]
    lines += ["", "| receiver | donor | used | same: baseline → best (layer) | counterfactual transfer (layer) |",
              "|---|---|---|---|---|"]
    for run, e in v.items():
        for k, pv in e.items():
            if not k.startswith("used_from_"):
                continue
            s, cf = pv.get("same", {}), pv.get("counterfactual", {})
            lines.append(f"| {run} | {k[len('used_from_'):]} | {_yn(pv['pass'])} | "
                         f"{_f(s.get('baseline'))} → {_f((s.get('baseline') or 0) + s.get('best_gain', 0)) if s else '–'}"
                         f" ({s.get('best_layer', '–')}) | {_f(cf.get('best_cf_transfer'))} ({cf.get('best_layer', '–')}) |")
    return "\n".join(lines) + "\n"


# --- tables ----------------------------------------------------------------------------------

def _pair_counts(entry: dict, a: str, b: str) -> bool:
    comps = entry.get("comparisons") or {}
    c = comps.get(f"{a}-{b}") or comps.get(f"{b}-{a}")
    return bool(c and c.get("counts"))


def _cell(entry: dict | None, cond: str, scale: float = 100.0, ref: str = "B") -> str:
    if not entry or cond not in entry["table"]:
        return "--"
    s = entry["table"][cond]
    txt = f"{s['mean'] * scale:.1f}"
    if s["n_seeds"] > 1:
        txt += f"\\,{{\\scriptsize[{s['min'] * scale:.1f}, {s['max'] * scale:.1f}]}}"
    if cond != ref and _pair_counts(entry, ref, cond):
        txt += "$^\\dagger$"
    return txt


def ref_condition(fam: dict, keys) -> str:
    """The condition the daggers compare with: B; Bw where there is no B; nB in the native family."""
    conds = {c for k in keys if k in fam for c in fam[k]["table"]}
    return next((c for c in ("B", "Bw", "nB") if c in conds), "B")


def latex_table(fam: dict, columns: list[tuple[str, str]], caption: str, label: str,
                metric_scale: float = 100.0) -> str:
    """``columns``: (header, entry key in the family) pairs; rows: every condition present.
    The dagger marks differences to :func:`ref_condition`."""
    conds = sorted({c for _, k in columns if k in fam for c in fam[k]["table"]}, key=order_key)
    ref = ref_condition(fam, [k for _, k in columns])
    head = " & ".join(h for h, _ in columns)
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{l{'c' * len(columns)}}}", "\\toprule", f"Condition & {head} \\\\", "\\midrule"]
    for c in conds:
        cells = " & ".join(_cell(fam.get(k), c, metric_scale, ref) for _, k in columns)
        lines.append(f"{TEX_LABEL.get(c, c)} & {cells} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def deployment_table(fam_name: str, fam: dict, test_set: str, metric: str = "accuracy",
                     deployments=("D1", "D2", "D3", "D4", "D5")) -> str | None:
    cols = [(d, f"{test_set}/{d}/{metric}") for d in deployments if f"{test_set}/{d}/{metric}" in fam]
    if not cols:
        return None
    cap = (f"{TS_TEX.get(test_set, test_set)}: {metric.replace('_', ' ')} (\\%) under each deployment, "
           f"{tex_escape(fam_name)}. Seed mean [min, max]; $^\\dagger$: differs from "
           f"{ref_condition(fam, [k for _, k in cols])} (exceeds the seed range, "
           "95\\% CI excludes 0, Holm).")
    return latex_table(fam, cols, cap, f"tab:{slug(fam_name)}-{slug(test_set)}-{slug(metric)}")


HEADLINE = [("GSM8K D1", "gsm8k/D1/accuracy"), ("GSM8K D2", "gsm8k/D2/accuracy"), ("GSM8K D3", "gsm8k/D3/accuracy"),
            ("GSM8K D4", "gsm8k/D4/accuracy"), ("GSM-Hard D4", "gsm_hard/D4/accuracy"),
            ("MATH D4", "math500/D4/accuracy"), ("pass@64 D4", "gsm8k/D4/pass@64"),
            ("Step acc.", "gsm8k/TF-matched/step_accuracy")]


def headline_table(fam_name: str, fam: dict, columns=HEADLINE) -> str | None:
    cols = [(h, k) for h, k in columns if k in fam]
    if not cols:
        return None
    cap = (f"Headline results, {tex_escape(fam_name)} (\\%). D1 tool present, D2 removed silently, D3 removed and "
           "told, D4 tool format blocked. Step acc.: teacher-forced arithmetic accuracy in the trained format. "
           f"Seed mean [min, max]; $^\\dagger$: differs from {ref_condition(fam, [k for _, k in cols])}.")
    return latex_table(fam, cols, cap, f"tab:{slug(fam_name)}-headline")


def arithchain_table(fam_name: str, fam: dict, deployment: str = "D4") -> str | None:
    cols = [(f"{d}-digit", f"arithchain_d{d}/{deployment}/accuracy") for d in range(2, 7)
            if f"arithchain_d{d}/{deployment}/accuracy" in fam]
    if not cols:
        return None
    cap = (f"ArithChain accuracy (\\%) by digit band under {deployment}, {tex_escape(fam_name)}. "
           f"Seed mean [min, max]; $^\\dagger$: differs from {ref_condition(fam, [k for _, k in cols])}.")
    return latex_table(fam, cols, cap, f"tab:{slug(fam_name)}-arithchain-{deployment.lower()}")


def comparison_table(fam_name: str, fam: dict, key: str) -> str | None:
    e = fam.get(key)
    if not e or not e.get("comparisons"):
        return None
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{Planned comparisons, {tex_escape(key)}, {tex_escape(fam_name)}: difference (b $-$ a, "
             "points), paired-bootstrap 95\\% CI, McNemar $p$, Holm-adjusted $p$.}}",
             f"\\label{{tab:{slug(fam_name)}-{slug(key)}-comparisons}}",
             "\\begin{tabular}{lrrrrc}", "\\toprule", "Pair & Diff. & 95\\% CI & $p$ & $p_{\\text{Holm}}$ & Counts \\\\",
             "\\midrule"]
    for pair, c in e["comparisons"].items():
        a, b = pair.split("-", 1)
        bt = c["bootstrap"]
        p = c["mcnemar"]["p"] if "mcnemar" in c else bt["p_boot"]
        lines.append(f"{TEX_LABEL.get(a, a)} vs {TEX_LABEL.get(b, b)} & {bt['diff'] * 100:+.1f} & "
                     f"[{bt['ci_low'] * 100:+.1f}, {bt['ci_high'] * 100:+.1f}] & {p:.3g} & {c['holm']['p_holm']:.3g}"
                     f" & {'yes' if c['counts'] else 'no'} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# --- macros ----------------------------------------------------------------------------------

DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def macro_part(s: str) -> str:
    """Letters-only CamelCase for a LaTeX macro name: ``qwen2.5-1.5b`` -> ``QwenTwoFiveOneFiveB``."""
    s = s.replace("@", "At").replace("Bp", "Bprime").replace("'", "prime")
    words = re.findall(r"[A-Za-z]+|\d", s)
    return "".join(DIGITS[int(w)] if w.isdigit() else w[:1].upper() + w[1:] for w in words)


def macros(analysis: dict, scale: float = 100.0) -> tuple[str, list[tuple[str, str, str]]]:
    """``\\newcommand`` for every (family, key, condition) mean, its seed min and max, and each
    planned comparison's difference and Holm p.  Returns (tex, [(macro, value, description)])."""
    rows: list[tuple[str, str, str]] = []
    for fam, entries in analysis.get("families", {}).items():
        fp = macro_part(fam.replace("__lora", "").replace("__inline", ""))
        for key, e in entries.items():
            kp = macro_part(key)
            for c, s in e["table"].items():
                base = f"{fp}{kp}{macro_part(c)}"
                rows.append((base, f"{s['mean'] * scale:.1f}", f"{fam} {key} {c} mean"))
                if s["n_seeds"] > 1:
                    rows.append((base + "Min", f"{s['min'] * scale:.1f}", f"{fam} {key} {c} seed min"))
                    rows.append((base + "Max", f"{s['max'] * scale:.1f}", f"{fam} {key} {c} seed max"))
            for pair, c in (e.get("comparisons") or {}).items():
                a, b = pair.split("-", 1)
                base = f"{fp}{kp}{macro_part(a)}Vs{macro_part(b)}"
                bt = c["bootstrap"]
                rows.append((base + "Diff", f"{bt['diff'] * scale:+.1f}", f"{fam} {key} {pair} diff (b-a)"))
                rows.append((base + "CiLow", f"{bt['ci_low'] * scale:+.1f}", f"{fam} {key} {pair} CI low"))
                rows.append((base + "CiHigh", f"{bt['ci_high'] * scale:+.1f}", f"{fam} {key} {pair} CI high"))
                rows.append((base + "PHolm", f"{c['holm']['p_holm']:.3g}", f"{fam} {key} {pair} Holm p"))
    seen, uniq = set(), []
    for r in rows:
        if r[0] not in seen:
            seen.add(r[0])
            uniq.append(r)
    tex = "% generated by scripts/report.py - do not edit\n" + "".join(
        f"\\newcommand{{\\{m}}}{{{v}}}\n" for m, v, _ in uniq)
    return tex, uniq


# --- secondary metrics -----------------------------------------------------------------------

SECONDARY_SHOWN = {
    "D2": ["phantom_call_rate", "phantom_interpreter_accuracy", "phantom_tagged_rate", "error_arithmetic",
           "error_planning", "error_format", "mean_tokens", "truncation_rate"],
    "D3": ["phantom_call_rate", "error_arithmetic", "error_planning", "error_format", "mean_tokens"],
    "D4": ["leak_rate", "unreadable_rate", "error_arithmetic", "error_planning", "error_format", "mean_tokens",
           "truncation_rate"],
    "D5": ["adoption_rate_d3_correct", "adoption_rate", "silent_override_rate", "recall_rate",
           "error_corrupted_tool", "error_arithmetic", "error_planning"],
    "D1": ["mean_calls", "error_arithmetic", "error_planning", "error_format", "mean_tokens"],
}


def secondary_markdown(secondary: dict, test_sets=None) -> str:
    lines = ["# Secondary metrics (seed mean [min, max])", ""]
    for fam, entries in secondary.items():
        lines += [f"## {fam}", ""]
        for key, conds in entries.items():
            ts, dep = key.split("/")
            if test_sets and ts not in test_sets:
                continue
            ms = [m for m in SECONDARY_SHOWN.get(dep, []) if any(m in v for v in conds.values())]
            if "clean_accuracy" in next(iter(conds.values()), {}):
                ms = ["clean_accuracy"] + ms
            if not ms:
                continue
            lines += [f"### {key}", "", "| condition | " + " | ".join(ms) + " |", "|---" * (len(ms) + 1) + "|"]
            for c in sorted(conds, key=order_key):
                cells = []
                for m in ms:
                    s = conds[c].get(m)
                    if s is None:
                        cells.append("–")
                    elif s["n_seeds"] > 1:
                        cells.append(f"{s['mean']:.3f} [{s['min']:.3f}, {s['max']:.3f}]")
                    else:
                        cells.append(f"{s['mean']:.3f}")
                lines.append(f"| {LABEL.get(c, c)} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
