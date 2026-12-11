"""Paper tables, number macros, secondary metrics and mechanistic verdicts (CPU, seconds).

    python3 -X utf8 scripts/analyze.py --out results/analysis          # first
    python3 -X utf8 scripts/report.py                                  # -> results/report/

Writes
  results/report/tables/*.tex      booktabs tables (headline, per test set x D1-D5, ArithChain bands,
                                   planned comparisons), seed mean [min, max], dagger = differs from B
  results/report/numbers.tex       \\newcommand for every number in those tables (+ numbers.csv index)
  results/report/secondary.md      phantom-interpreter accuracy, silent override, error types, length
  results/report/mech.md|json      the four mechanistic claims as separate verdicts, with controls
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
import csv  # noqa: E402
import json  # noqa: E402

from offload.data.io import write_json  # noqa: E402
from offload.report import (arithchain_table, comparison_table, deployment_table, headline_table, macros,  # noqa: E402
                            mech_markdown, mech_verdicts, secondary_markdown, slug)

MAIN_KEYS = ["gsm8k/D2/accuracy", "gsm8k/D4/accuracy", "gsm8k/D4/pass@64", "gsm8k/TF-matched/step_accuracy",
             "arithchain_d5/D4/accuracy", "gsm_hard/D4/accuracy"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(ROOT / "results" / "analysis" / "analysis.json"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"), help="for the mechanistic outputs (<run>/mech/)")
    ap.add_argument("--out", default=str(ROOT / "results" / "report"))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    a = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    written = []
    for fam, entries in a.get("families", {}).items():
        test_sets = sorted({k.split("/")[0] for k in entries})
        parts = [headline_table(fam, entries)]
        parts += [deployment_table(fam, entries, ts) for ts in test_sets]
        parts += [arithchain_table(fam, entries, d) for d in ("D2", "D4")]
        parts += [comparison_table(fam, entries, k) for k in MAIN_KEYS]
        tex = "\n".join(p for p in parts if p)
        if tex:
            f = out / "tables" / f"{slug(fam)}.tex"
            f.write_text(tex, encoding="utf-8")
            written.append(f)

    tex, rows = macros(a)
    (out / "numbers.tex").write_text(tex, encoding="utf-8")
    with open(out / "numbers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["macro", "value", "description"])
        w.writerows(rows)

    if a.get("secondary"):
        (out / "secondary.md").write_text(secondary_markdown(a["secondary"]), encoding="utf-8")

    mv = mech_verdicts(args.runs_dir)
    if mv:
        write_json(out / "mech.json", mv)
        (out / "mech.md").write_text(mech_markdown(mv), encoding="utf-8")

    for f in written:
        print(f"[report] {f}")
    print(f"[report] {out / 'numbers.tex'} ({len(rows)} macros), secondary.md"
          + (f", mech.md ({len(mv)} runs)" if mv else ", no mech outputs found"))


if __name__ == "__main__":
    main()
