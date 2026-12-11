"""The pilot gate (proposal, "Timeline"): decide what the paper leads with from the pilot's
A, B and B' runs (seed 0) under D2 and D4.

    python3 -X utf8 scripts/analyze.py --out results/pilot --deployments D2 D4
    python3 -X utf8 scripts/pilot_gate.py --analysis results/pilot/analysis.json

Rule, as written in the proposal (threshold 2 points):
  * B' beats B by more than 2 points on GSM8K or on 4-5 digit ArithChain (D2 or D4)
      -> MASKING: masking leads the paper; run the full grid, aim for the main track.
  * otherwise, B trails A by more than 2 points while matching B'
      -> DEPENDENCE: lead with dependence (H1); shift weight to 5-6 digits and SmolLM2;
         aim for a workshop.
  * all three within 2 points everywhere
      -> NULL: write the negative result for a workshop.
  * anything else -> MIXED: read the tables before deciding.
The pilot has one seed, so the seed-range criterion cannot apply; the paired-bootstrap 95% CI
of each gap is printed next to it.  Writes gate.json next to the analysis.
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
import json  # noqa: E402

from offload.data.io import write_json  # noqa: E402

THRESHOLD = 0.02
MEASURES = [("gsm8k", "gsm8k"), ("arithchain", "arithchain_d4"), ("arithchain", "arithchain_d5")]


def gaps(analysis: dict, model: str, deployments=("D2", "D4")) -> list[dict]:
    out = []
    for dataset, ts in MEASURES:
        fam = analysis.get("families", {}).get(f"{model}__{dataset}__lora__inline", {})
        for dep in deployments:
            e = fam.get(f"{ts}/{dep}/accuracy")
            if not e:
                continue
            t = e["table"]
            if not all(c in t for c in ("A", "B", "Bp")):
                continue
            comps = e.get("comparisons") or {}
            row = {"train": dataset, "test": ts, "deployment": dep,
                   **{c: t[c]["mean"] for c in ("A", "B", "Bp")},
                   "Bp_minus_B": t["Bp"]["mean"] - t["B"]["mean"], "A_minus_B": t["A"]["mean"] - t["B"]["mean"]}
            for key, name in (("B-Bp", "Bp_minus_B_ci"), ("A-B", "B_minus_A_ci")):
                if key in comps:
                    bt = comps[key]["bootstrap"]
                    row[name] = [bt["ci_low"], bt["ci_high"]]
            out.append(row)
    return out


def decide(rows: list[dict], thr: float = THRESHOLD) -> tuple[str, str]:
    if not rows:
        return "NO DATA", "no family has A, B and B' evaluated under D2/D4"
    masking = [r for r in rows if r["Bp_minus_B"] > thr]
    if masking:
        where = ", ".join(f"{r['test']} {r['deployment']} (+{r['Bp_minus_B'] * 100:.1f})" for r in masking)
        return "MASKING", f"B' beats B by more than {thr * 100:.0f} points: {where}. Run the full grid; main track."
    if any(r["A_minus_B"] > thr for r in rows) and all(abs(r["Bp_minus_B"]) <= thr for r in rows):
        return "DEPENDENCE", ("B trails A but matches B'. Lead with dependence (H1); shift weight to 5-6 digits "
                              "and SmolLM2; aim for a workshop.")
    if all(abs(r["Bp_minus_B"]) <= thr and abs(r["A_minus_B"]) <= thr for r in rows):
        return "NULL", "A, B and B' match within the threshold everywhere: negative result, workshop."
    return "MIXED", "No branch of the rule applies cleanly (e.g. B' below B); read the full tables."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(ROOT / "results" / "pilot" / "analysis.json"))
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()
    a = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    rows = gaps(a, args.model)
    verdict, why = decide(rows, args.threshold)
    print(f"{'test set':16s} {'D':3s} {'A':>6s} {'B':>6s} {'Bp':>6s}  {'Bp-B':>6s} [95% CI]        {'A-B':>6s}")
    for r in rows:
        ci = r.get("Bp_minus_B_ci")
        cis = f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]" if ci else ""
        print(f"{r['test']:16s} {r['deployment']:3s} {r['A'] * 100:6.1f} {r['B'] * 100:6.1f} {r['Bp'] * 100:6.1f}  "
              f"{r['Bp_minus_B'] * 100:+6.1f} {cis:15s} {r['A_minus_B'] * 100:+6.1f}")
    print(f"\nGATE: {verdict} - {why}")
    write_json(Path(args.analysis).with_name("gate.json"), {"verdict": verdict, "reason": why, "rows": rows,
                                                            "threshold": args.threshold})


if __name__ == "__main__":
    main()
