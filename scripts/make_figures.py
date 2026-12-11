"""Paper figures (PDF + PNG) from analysis.json and the mechanistic outputs (CPU, seconds).

    python3 -X utf8 scripts/analyze.py --out results/analysis      # first
    python3 -X utf8 scripts/make_figures.py                        # -> results/figures/

Figures: accuracy by deployment per test set, ArithChain accuracy by digit band (D2, D4), pass@k,
teacher-forced step accuracy, error types (D4), phantom calls and phantom-interpreter accuracy (D2),
the recovery curve, and from <run>/mech/: probe decodability by layer, activation patching, CKA and
the logit lens.  Figures whose inputs are missing are skipped.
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

from offload.figures import all_figures  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(ROOT / "results" / "analysis" / "analysis.json"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--mech-model", default="qwen2.5-1.5b")
    ap.add_argument("--mech-dataset", default="arithchain")
    ap.add_argument("--mech-seed", type=int, default=0)
    args = ap.parse_args()
    a = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    paths = all_figures(a, Path(args.runs_dir), Path(args.out), args.mech_model, args.mech_dataset, args.mech_seed)
    pdfs = [p for p in paths if p.suffix == ".pdf"]
    for p in pdfs:
        print(f"[figures] {p}")
    print(f"[figures] {len(pdfs)} figures (PDF + PNG) in {args.out}")


if __name__ == "__main__":
    main()
