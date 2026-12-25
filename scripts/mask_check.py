"""Single-step arithmetic by condition: how often is the written number right, and how often is it too short?

    python3 -I -X utf8 scripts/mask_check.py --runs-dir runs [--model qwen2.5-1.5b] [--dataset arithchain] [--hub]

Reads the teacher-forced steps (``eval/arithchain_d*/teacher_forced_{A,B}.jsonl``: the model gets the
correct working up to a step and writes that step's value) and the D2 / D4 summaries of the runs trained
on ``--dataset``.  B trains the closing ``</result>`` but not the digits, which can teach it to close
numbers early; Bw masks both (offload/formats.py).  ``--hub`` first pulls the files needed.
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

from offload.data.io import read_jsonl  # noqa: E402

CONDS = ["A", "B", "Bw", "Bp"]
BANDS = [f"arithchain_d{d}" for d in range(2, 7)]
FILES = ["teacher_forced_A.jsonl", "teacher_forced_B.jsonl", "D2/summary.json", "D4/summary.json"]


def n_digits(x) -> int:
    """Digits before the decimal point (0 if nothing readable was written)."""
    return sum(c.isdigit() for c in str(x or "").split(".")[0])


def step_stats(rows: list[dict]) -> dict:
    """Shares (%) of steps right / too short, and right among the steps with as many digits as the true value."""
    n = len(rows)
    same = [r for r in rows if n_digits(r["pred"]) == n_digits(r["gold"])]
    return {"n": n, "right": 100 * sum(bool(r["correct"]) for r in rows) / n,
            "too_short": 100 * sum(n_digits(r["pred"]) < n_digits(r["gold"]) for r in rows) / n,
            "right_given_length": 100 * sum(bool(r["correct"]) for r in same) / len(same) if same else None}


def run_stats(run_dir: Path) -> dict | None:
    """One run over the ArithChain bands it was scored on; None without teacher-forced steps."""
    out: dict = {}
    for fmt in ("A", "B"):
        rows = [r for ts in BANDS if (p := run_dir / "eval" / ts / f"teacher_forced_{fmt}.jsonl").exists()
                for r in read_jsonl(p)]
        if rows:
            out[fmt] = step_stats(rows)
    if not out:
        return None
    for dep in ("D2", "D4"):
        accs = [json.loads(p.read_text(encoding="utf-8"))["accuracy"] for ts in BANDS
                if (p := run_dir / "eval" / ts / dep / "summary.json").exists()]
        out[dep] = 100 * sum(accs) / len(accs) if accs else None
    return out


def collect(runs_dir, model: str, dataset: str) -> dict[str, list[dict]]:
    runs_dir = Path(runs_dir)
    dirs = {"base": [runs_dir / f"{model}__base"]}
    dirs.update({c: sorted(runs_dir.glob(f"{model}__{dataset}__{c}__s[0-9]")) for c in CONDS})
    return {c: st for c, ds in dirs.items() if (st := [s for d in ds if (s := run_stats(d))])}


def table(stats: dict[str, list[dict]]) -> str:
    """Seed means; the seed range in brackets where there is more than one seed."""
    def cell(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        m = f"{sum(vals) / len(vals):.1f}"
        return m if len(vals) == 1 else f"{m} [{min(vals):.1f}, {max(vals):.1f}]"

    cols = [("<result> step right", lambda s: s.get("B", {}).get("right")),
            ("too short", lambda s: s.get("B", {}).get("too_short")),
            ("right if length right", lambda s: s.get("B", {}).get("right_given_length")),
            ("'= ' step right", lambda s: s.get("A", {}).get("right")),
            ("too short ", lambda s: s.get("A", {}).get("too_short")),
            ("D2 accuracy", lambda s: s["D2"]), ("D4 accuracy", lambda s: s["D4"])]
    rows = [["%", "seeds"] + [h for h, _ in cols]]
    for c, st in stats.items():
        rows.append([{"Bp": "B'"}.get(c, c), str(len(st))] + [cell([f(s) for s in st]) for _, f in cols])
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(x.ljust(k) for x, k in zip(r, w)).rstrip() for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--dataset", default="arithchain")
    ap.add_argument("--hub", action="store_true", help="pull the evaluation files needed from the Hub repo first")
    ap.add_argument("--hub-repo")
    args = ap.parse_args()
    if args.hub:
        from offload import hub

        names = [f"{args.model}__base"] + [f"{args.model}__{args.dataset}__{c}__s?" for c in CONDS]
        hub.pull(hub.resolve_repo(args.hub_repo), Path(args.runs_dir).parent,
                 [f"runs/{n}/eval/arithchain_d*/{f}" for n in names for f in FILES])
    stats = collect(args.runs_dir, args.model, args.dataset)
    if not stats:
        sys.exit(f"no teacher-forced ArithChain steps for {args.model} trained on {args.dataset} in {args.runs_dir}")
    print(f"{args.model} trained on {args.dataset}, tested on ArithChain (all bands), seed mean [min, max]\n")
    print(table(stats))
    if "Bw" in stats and "Bp" in stats:
        print("\nBw near B' (and few short numbers): the B - B' gap came from training </result> alone."
              "\nBw still well below B': masking the results costs arithmetic skill.")
    elif "Bw" not in stats:
        print("\nNo Bw run has been scored yet.")


if __name__ == "__main__":
    main()
