"""Aggregate evaluated runs: condition tables, planned comparisons with Holm, recovery curve.

    python3 -X utf8 scripts/analyze.py                      # every run under runs/
    python3 -X utf8 scripts/analyze.py --test-sets gsm8k --deployments D2 D4 --out results/pilot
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

from offload.analysis import analyze, to_markdown  # noqa: E402
from offload.data.io import write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--test-sets", nargs="+")
    ap.add_argument("--deployments", nargs="+", default=["D1", "D2", "D3", "D4", "D5"])
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis"))
    args = ap.parse_args()
    res = analyze(args.runs_dir, [t for t in args.test_sets if t != "lookup"] if args.test_sets else None,
                  args.deployments, n_resamples=args.resamples)
    md = to_markdown(res)
    if not args.test_sets or "lookup" in args.test_sets:  # the lookup arm: its own family
        from offload.lookup.analysis import analyze_lookup, lookup_markdown

        lk = analyze_lookup(args.runs_dir, args.deployments, n_resamples=args.resamples)
        if lk:
            res["lookup"] = lk
            md += "\n" + lookup_markdown(lk)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "analysis.json", res)
    (out / "analysis.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"[analyze] wrote {out / 'analysis.json'} and analysis.md")


if __name__ == "__main__":
    main()
