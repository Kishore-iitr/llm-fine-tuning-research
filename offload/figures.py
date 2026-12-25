"""Paper figures (matplotlib, PDF + PNG) from ``analysis.json`` and the mechanistic outputs.

Every function returns the saved paths (empty list when its inputs are missing), so a partial
set of results still gives the figures it can.  Colours: one fixed hue per condition
(validated categorical palette; checked for colour-vision deficiency) plus a distinct marker
per condition, so identity never rests on colour alone; base model in neutral grey.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from offload.report import LABEL, order_key  # noqa: E402

COLOR = {"A": "#257de0", "B": "#f47230", "Bw": "#8f3208", "Bp": "#00b894", "C": "#f2a600", "base": "#8a8a8a",
         "nA": "#257de0", "nB": "#f47230", "nBp": "#00b894",
         # mixtures: one violet ramp, light -> dark with the share of tool-free data
         "M-1": "#b9adf5", "M-5": "#9887ef", "M-25": "#6a4ce2", "M-50": "#4a2fb8"}
MARKER = {"A": "o", "B": "s", "Bw": "p", "Bp": "^", "C": "D", "base": "x", "nA": "o", "nB": "s", "nBp": "^",
          "M-1": "v", "M-5": "<", "M-25": ">", "M-50": "P"}
ERROR_COLOR = {"arithmetic": "#ee7fac", "planning": "#008a17", "format": "#6a4ce2", "corrupted_tool": "#ec4647"}
TEXT, GRID = "#333333", "#e3e3e3"
W1, W2 = 3.3, 6.8  # single- and double-column widths (inches)


def style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT, "xtick.color": TEXT,
        "ytick.color": TEXT, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42})


def lab(c: str) -> str:
    return LABEL.get(c, "Base" if c == "base" else c)


_STAMP = {"text": None}


def is_synthetic(runs_dir) -> bool:
    """True if any run under ``runs_dir`` was made by scripts/fake_results.py."""
    for p in Path(runs_dir).glob("*/run.json"):
        if '"synthetic": true' in p.read_text(encoding="utf-8"):
            return True
    return False


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    if _STAMP["text"]:
        fig.text(0.5, 0.5, _STAMP["text"], ha="center", va="center", fontsize=22, color="#d0021b", alpha=0.25,
                 rotation=20, transform=fig.transFigure, zorder=10)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def _legend_below(ax, n: int, y: float = -0.22) -> None:
    ax.legend(ncol=min(n, 6), loc="upper center", bbox_to_anchor=(0.5, y), handlelength=1.2, columnspacing=1.0)


def _yerr(stats: list[dict], scale: float = 100.0) -> np.ndarray:
    return np.array([[(s["mean"] - s["min"]) * scale for s in stats], [(s["max"] - s["mean"]) * scale for s in stats]])


# --- behaviour --------------------------------------------------------------------------------

def fig_deployments(fam: str, entries: dict, test_set: str, out: Path, metric: str = "accuracy",
                    deployments=("D1", "D2", "D3", "D4", "D5")) -> list[Path]:
    """Grouped bars: one group per deployment, one bar per condition; whiskers = seed range."""
    deps = [d for d in deployments if f"{test_set}/{d}/{metric}" in entries]
    if not deps:
        return []
    conds = sorted({c for d in deps for c in entries[f"{test_set}/{d}/{metric}"]["table"]
                    if not c.startswith("M-")}, key=order_key)
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 2.1))
    w = 0.8 / len(conds)
    for j, c in enumerate(conds):
        xs, st = [], []
        for i, d in enumerate(deps):
            s = entries[f"{test_set}/{d}/{metric}"]["table"].get(c)
            if s:
                xs.append(i - 0.4 + w * (j + 0.5))
                st.append(s)
        if not st:
            continue
        ax.bar(xs, [s["mean"] * 100 for s in st], width=w, color=COLOR.get(c, "#999"), edgecolor="white",
               linewidth=0.8, label=lab(c), zorder=2)
        ax.errorbar(xs, [s["mean"] * 100 for s in st], yerr=_yerr(st), fmt="none", ecolor=TEXT, elinewidth=0.7,
                    capsize=1.5, zorder=3)
    ax.set_xticks(range(len(deps)), deps)
    ax.set_ylabel(f"{metric.replace('_', ' ')} (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{test_set}: {metric.replace('_', ' ')} by deployment ({fam})", loc="left")
    _legend_below(ax, len(conds), -0.14)
    return _save(fig, out, f"deployments_{fam}_{test_set}_{metric.replace('@', 'at')}")


def fig_arithchain(fam: str, entries: dict, out: Path, deployments=("D2", "D4")) -> list[Path]:
    """Accuracy against operand digits (2-6), one panel per deployment; band = seed range."""
    deps = [d for d in deployments if any(f"arithchain_d{k}/{d}/accuracy" in entries for k in range(2, 7))]
    if not deps:
        return []
    fig, axes = plt.subplots(1, len(deps), figsize=(W2 * 0.75, 2.0), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], deps):
        conds = sorted({c for k in range(2, 7) for c in entries.get(f"arithchain_d{k}/{d}/accuracy", {"table": {}})["table"]
                        if not c.startswith("M-")}, key=order_key)
        for c in conds:
            pts = [(k, entries[f"arithchain_d{k}/{d}/accuracy"]["table"][c]) for k in range(2, 7)
                   if c in entries.get(f"arithchain_d{k}/{d}/accuracy", {"table": {}})["table"]]
            if not pts:
                continue
            x = [k for k, _ in pts]
            ax.plot(x, [s["mean"] * 100 for _, s in pts], color=COLOR.get(c, "#999"), marker=MARKER.get(c, "o"),
                    label=lab(c), zorder=3)
            ax.fill_between(x, [s["min"] * 100 for _, s in pts], [s["max"] * 100 for _, s in pts],
                            color=COLOR.get(c, "#999"), alpha=0.15, linewidth=0, zorder=2)
        ax.set_xticks(range(2, 7))
        ax.set_xlabel("digits per operand")
        ax.set_title(f"ArithChain, {d}", loc="left")
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel("accuracy (%)")
    h, lb = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lb, ncol=len(lb), loc="upper center", bbox_to_anchor=(0.5, -0.06), handlelength=1.5)
    return _save(fig, out, f"arithchain_{fam}")


def fig_passk(fam: str, entries: dict, out: Path, test_set: str = "gsm8k", deployment: str = "D4",
              ks=(1, 4, 16, 64)) -> list[Path]:
    keys = {k: f"{test_set}/{deployment}/pass@{k}" for k in ks}
    if not any(v in entries for v in keys.values()):
        return []
    conds = sorted({c for v in keys.values() if v in entries for c in entries[v]["table"]
                    if not c.startswith("M-")}, key=order_key)
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    for c in conds:
        pts = [(k, entries[v]["table"][c]) for k, v in keys.items() if v in entries and c in entries[v]["table"]]
        if not pts:
            continue
        x = [k for k, _ in pts]
        ax.plot(x, [s["mean"] * 100 for _, s in pts], color=COLOR.get(c, "#999"), marker=MARKER.get(c, "o"),
                label=lab(c), zorder=3)
        ax.fill_between(x, [s["min"] * 100 for _, s in pts], [s["max"] * 100 for _, s in pts],
                        color=COLOR.get(c, "#999"), alpha=0.15, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ks), [str(k) for k in ks])
    ax.set_xlabel("k (samples)")
    ax.set_ylabel("pass@k (%)")
    ax.set_title(f"{test_set}, {deployment}: pass@k", loc="left")
    ax.legend(loc="lower right", handlelength=1.5)
    return _save(fig, out, f"passk_{fam}_{test_set}_{deployment}")


def fig_recovery(recovery: dict, out: Path) -> list[Path]:
    """Accuracy against the number of A-format recovery examples; n = 0 is B; dashed grey = A.
    Intermediate adapters (@step48, @step96) are thinner lines.  One panel per deployment."""
    groups: dict = {}
    for key, pts in recovery.items():
        head, ts, rest = key.split("/")
        dep, _, step = rest.partition("@")
        groups.setdefault((head, ts), {}).setdefault(dep, {})[step or "final"] = pts
    paths = []
    for (head, ts), deps in groups.items():
        dl = sorted(deps)
        fig, axes = plt.subplots(1, len(dl), figsize=(W2 * 0.85, 2.0), sharey=True, squeeze=False)
        for ax, d in zip(axes[0], dl):
            steps = sorted(deps[d], key=lambda s: (s == "final", s))
            for st in steps:
                pts = deps[d][st]
                ns = sorted(int(k) for k in pts if k not in ("A",))
                x = [max(n, 4) for n in ns]  # n = 0 (B) drawn at 4 on the log axis, labelled "B"
                y = [pts[str(n)]["mean"] * 100 for n in ns]
                final = st == "final"
                ax.plot(x, y, color=COLOR["B"] if final else "#c98a62", marker="o" if final else ".",
                        linewidth=1.5 if final else 0.9, linestyle="-" if final else ":",
                        label="final (192 steps)" if final else st, zorder=3)
                if final:
                    ax.fill_between(x, [pts[str(n)]["min"] * 100 for n in ns], [pts[str(n)]["max"] * 100 for n in ns],
                                    color=COLOR["B"], alpha=0.15, linewidth=0)
                if "A" in pts and final:
                    ax.axhline(pts["A"]["mean"] * 100, color="#8a8a8a", linestyle="--", linewidth=1)
                    ax.annotate("A", (x[-1], pts["A"]["mean"] * 100), textcoords="offset points", xytext=(3, 2),
                                fontsize=7, color=TEXT)
            ax.set_xscale("log", base=2)
            ticks = [4, 16, 64, 256, 1024]
            ax.set_xticks(ticks, ["B"] + [str(t) for t in ticks[1:]])
            ax.set_xlabel("recovery examples")
            ax.set_title(f"{ts}, {d}", loc="left")
        axes[0][0].set_ylabel("accuracy (%)")
        axes[0][-1].legend(loc="lower right", handlelength=1.5)
        paths += _save(fig, out, f"recovery_{head}_{ts}")
    return paths


def fig_errors(fam: str, secondary: dict, out: Path, test_set: str = "gsm8k", deployment: str = "D4") -> list[Path]:
    """Stacked bars: share of answers wrong by error type, per condition."""
    tab = secondary.get(fam, {}).get(f"{test_set}/{deployment}")
    if not tab:
        return []
    conds = sorted([c for c in tab if not c.startswith("M-")], key=order_key)
    types = [t for t in ERROR_COLOR if any(tab[c].get(f"error_{t}", {"mean": 0})["mean"] > 0 for c in conds)]
    if not types:
        return []
    fig, ax = plt.subplots(figsize=(W1, 0.35 * len(conds) + 0.8))
    left = np.zeros(len(conds))
    for t in types:
        v = np.array([tab[c].get(f"error_{t}", {"mean": 0})["mean"] * 100 for c in conds])
        ax.barh(range(len(conds)), v, left=left, color=ERROR_COLOR[t], edgecolor="white", linewidth=0.8,
                label=t.replace("_", " "), height=0.65)
        left += v
    ax.set_yticks(range(len(conds)), [lab(c) for c in conds])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of answers (%)")
    ax.set_title(f"{test_set}, {deployment}: wrong answers by error type", loc="left")
    ax.legend(ncol=len(types), loc="upper left", bbox_to_anchor=(0, -0.35 if len(conds) < 4 else -0.22),
              handlelength=1)
    return _save(fig, out, f"errors_{fam}_{test_set}_{deployment}")


def fig_phantom(fam: str, secondary: dict, out: Path, test_set: str = "gsm8k") -> list[Path]:
    """D2 (tool removed silently): phantom-call rate and phantom-interpreter accuracy (two panels,
    one measure each)."""
    tab = secondary.get(fam, {}).get(f"{test_set}/D2")
    if not tab:
        return []
    conds = sorted([c for c in tab if not c.startswith("M-") and "phantom_call_rate" in tab[c]], key=order_key)
    if not conds:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.7, 1.9))
    for ax, m, title in zip(axes, ["phantom_call_rate", "phantom_interpreter_accuracy"],
                            [f"{test_set}, D2: phantom calls (%)", "invented results right (%)"]):
        st = [tab[c].get(m) for c in conds]
        xs = [i for i, s in enumerate(st) if s]
        st = [s for s in st if s]
        ax.bar(xs, [s["mean"] * 100 for s in st], color=[COLOR.get(conds[i], "#999") for i in xs], edgecolor="white",
               linewidth=0.8, width=0.7)
        ax.errorbar(xs, [s["mean"] * 100 for s in st], yerr=_yerr(st), fmt="none", ecolor=TEXT, elinewidth=0.7,
                    capsize=1.5)
        ax.set_xticks(range(len(conds)), [lab(c) for c in conds])
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left")
    return _save(fig, out, f"phantom_{fam}_{test_set}")


def fig_step_accuracy(fam: str, entries: dict, out: Path) -> list[Path]:
    """Teacher-forced step arithmetic accuracy (matched format) per test set and condition."""
    keys = sorted(k for k in entries if k.endswith("/TF-matched/step_accuracy"))
    if not keys:
        return []
    sets = [k.split("/")[0] for k in keys]
    conds = sorted({c for k in keys for c in entries[k]["table"] if not c.startswith("M-")}, key=order_key)
    fig, ax = plt.subplots(figsize=(max(W1, 0.55 * len(sets) * len(conds) / 2), 2.0))
    w = 0.8 / max(len(conds), 1)
    for j, c in enumerate(conds):
        xs, st = [], []
        for i, k in enumerate(keys):
            s = entries[k]["table"].get(c)
            if s:
                xs.append(i - 0.4 + w * (j + 0.5))
                st.append(s)
        if st:
            ax.bar(xs, [s["mean"] * 100 for s in st], width=w, color=COLOR.get(c, "#999"), edgecolor="white",
                   linewidth=0.8, label=lab(c))
            ax.errorbar(xs, [s["mean"] * 100 for s in st], yerr=_yerr(st), fmt="none", ecolor=TEXT, elinewidth=0.7,
                        capsize=1.5)
    ax.set_xticks(range(len(sets)), sets, rotation=20)
    ax.set_ylim(0, 100)
    ax.set_ylabel("step accuracy (%)")
    ax.set_title("Teacher-forced arithmetic, trained format", loc="left")
    _legend_below(ax, len(conds), -0.25)
    return _save(fig, out, f"step_accuracy_{fam}")


# --- mechanistic -------------------------------------------------------------------------------

def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig_probes(runs: dict[str, Path], out: Path, set_name: str = "arithchain", tag: str = "") -> list[Path]:
    """Result-digit decodability at the read position by layer (circular probe, units digit) for each
    run; dotted = operand control at the same position; grey band = shuffled-label null (p95)."""
    data = {c: _load(d / "mech" / f"probes_{set_name}.json") for c, d in runs.items()}
    data = {c: v for c, v in data.items() if v and "read/units" in v.get("probes", {})}
    if not data:
        return []
    fig, ax = plt.subplots(figsize=(W1 * 1.15, 2.2))
    for c, v in sorted(data.items(), key=lambda kv: order_key(kv[0])):
        pr = v["probes"]["read/units"]
        L = v["layers"]
        ax.plot(L, [r["accuracy"] * 100 for r in pr["circular"]], color=COLOR.get(c, "#999"), label=lab(c),
                marker=MARKER.get(c, "o"), markevery=max(1, len(L) // 7), zorder=3)
        op = v["probes"].get("operand1/units")
        if op:
            ax.plot(L, [r["accuracy"] * 100 for r in op["circular"]], color=COLOR.get(c, "#999"), linestyle=":",
                    linewidth=1)
    null = max(v["probes"]["read/units"]["null_at_best"]["p95"] for v in data.values()) * 100
    ax.axhspan(0, null, color="#e9e9e9", zorder=1)
    ax.annotate("null p95", (0, null), textcoords="offset points", xytext=(2, 2), fontsize=6.5, color="#6b6b6b")
    ax.set_xlabel("layer")
    ax.set_ylabel("result units digit decoded (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Read position ({set_name}); dotted: second operand's digit", loc="left")
    ax.legend(loc="upper left", handlelength=1.5)
    return _save(fig, out, f"probes_{set_name}{tag}")


def fig_patching(receiver: Path, donors: list[str], out: Path, tag: str = "", prefix: str = "patch_from_") -> list[Path]:
    """B's phantom-interpreter accuracy after patching each layer's read-position state from
    a donor (same problem), and counterfactual transfer (donor = op-swapped partner)."""
    res = {d: _load(receiver / "mech" / f"{prefix}{d}.json") for d in donors}
    res = {d: v for d, v in res.items() if v}
    if not res:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.75, 2.0))
    for d, v in res.items():
        cond = d.split("__")[-2] if "__" in d else d
        col, mk = COLOR.get(cond, "#999"), MARKER.get(cond, "o")
        s = v.get("same", {}).get("summary", {})
        if s.get("n"):
            L = sorted(int(x) for x in s["per_layer"])
            axes[0].plot(L, [s["per_layer"][str(x) if str(x) in s["per_layer"] else x]["accuracy"] * 100 for x in L],
                         color=col, marker=mk, markevery=max(1, len(L) // 7), label=f"from {lab(cond)}")
            axes[0].axhline(s["baseline_accuracy"] * 100, color=COLOR["B"], linestyle="--", linewidth=1)
            axes[0].annotate("B unpatched", (L[-1], s["baseline_accuracy"] * 100), textcoords="offset points",
                             xytext=(0, -9), ha="right", fontsize=6.5)
        cf = v.get("counterfactual", {}).get("summary", {})
        if cf.get("n"):
            L = sorted(int(x) for x in cf["per_layer"])
            axes[1].plot(L, [cf["per_layer"][str(x) if str(x) in cf["per_layer"] else x].get("cf_transfer", 0) * 100
                             for x in L], color=col, marker=mk, markevery=max(1, len(L) // 7), label=f"from {lab(cond)}")
    axes[0].set_title("B under D2, same problem: right (%)", loc="left")
    axes[1].set_title("counterfactual: donor's value (%)", loc="left")
    for ax in axes:
        ax.set_xlabel("patched layer")
        ax.set_ylim(0, 100)
    axes[0].legend(loc="upper left", handlelength=1.5)
    return _save(fig, out, f"patching{tag}")


def fig_cka_lens(runs: dict[str, Path], out: Path, set_name: str = "arithchain", tag: str = "") -> list[Path]:
    """Left: linear CKA by layer between B and the other adapters (read position).  Right: logit
    lens, share of steps whose top-1 token at that layer is the result's first token."""
    B = runs.get("B")
    cka = {}
    if B is not None:
        for c, d in runs.items():
            v = _load(B / "mech" / f"cka_vs_{d.name}_{set_name}.json")
            if v and "read" in v:
                cka[c] = v["read"]
    lens = {c: _load(d / "mech" / f"lens_{set_name}.json") for c, d in runs.items()}
    lens = {c: v for c, v in lens.items() if v and v.get("top1")}
    if not cka and not lens:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.75, 2.0))
    for c, v in sorted(cka.items(), key=lambda kv: order_key(kv[0])):
        axes[0].plot(range(len(v)), v, color=COLOR.get(c, "#999"), marker=MARKER.get(c, "o"),
                     markevery=max(1, len(v) // 7), label=f"B vs {lab(c)}")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("linear CKA at the read position", loc="left")
    for c, v in sorted(lens.items(), key=lambda kv: order_key(kv[0])):
        t = v["top1"]
        axes[1].plot(range(len(t)), [x * 100 for x in t], color=COLOR.get(c, "#999"), marker=MARKER.get(c, "o"),
                     markevery=max(1, len(t) // 7), label=lab(c))
    axes[1].set_ylim(0, 100)
    axes[1].set_title("logit lens: result token top-1 (%)", loc="left")
    for ax in axes:
        ax.set_xlabel("layer")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", handlelength=1.5)
    return _save(fig, out, f"cka_lens_{set_name}{tag}")


# --- everything --------------------------------------------------------------------------------

def all_figures(analysis: dict, runs_dir: Path, out: Path, mech_model: str = "qwen2.5-1.5b",
                mech_dataset: str = "arithchain", mech_seed: int = 0) -> list[Path]:
    style()
    _STAMP["text"] = "SYNTHETIC DATA" if is_synthetic(runs_dir) else None
    paths: list[Path] = []
    for fam, entries in analysis.get("families", {}).items():
        entries = {k: e for k, e in entries.items() if set(e["table"]) - {"base"}}
        sets = sorted({k.split("/")[0] for k in entries})
        for ts in sets:
            if not ts.startswith("arithchain_d"):
                paths += fig_deployments(fam, entries, ts, out)
        paths += fig_arithchain(fam, entries, out)
        paths += fig_passk(fam, entries, out)
        paths += fig_step_accuracy(fam, entries, out)
        sec = analysis.get("secondary", {})
        for ts in [s for s in ("gsm8k", "gsm_hard", "arithchain_d5") if s in sets]:
            paths += fig_errors(fam, sec, out, ts, "D4")
            paths += fig_phantom(fam, sec, out, ts)
    if analysis.get("recovery"):
        paths += fig_recovery(analysis["recovery"], out)

    runs_dir = Path(runs_dir)
    mech = {c: runs_dir / f"{mech_model}__{mech_dataset}__{c}__s{mech_seed}" for c in ("A", "B", "Bp")}
    mech["base"] = runs_dir / f"{mech_model}__base"
    mech = {c: d for c, d in mech.items() if (d / "mech").is_dir()}
    if mech:
        for s in ("arithchain", "gsm8k"):
            paths += fig_probes(mech, out, s)
            paths += fig_cka_lens(mech, out, s)
        if "B" in mech:
            donors = [mech[c].name for c in ("Bp", "A") if c in mech]
            paths += fig_patching(mech["B"], donors, out)
            paths += fig_patching(mech["B"], donors, out, tag="_value", prefix="patch_value_from_")
    return paths
