"""Train one run, or every run in a run list.

    # one run: (model, condition, dataset, seed)
    python3 -X utf8 scripts/train.py --model qwen2.5-1.5b --condition B --dataset gsm8k --seed 0
    # a run list
    python3 -X utf8 scripts/train.py --runs configs/runs/pilot.yaml
    # recovery: continue a trained B adapter on n A-format held-out problems
    python3 -X utf8 scripts/train.py --model qwen2.5-1.5b --condition recovery --recovery-n 64 \
        --dataset gsm8k --seed 0 --init-adapter runs/qwen2.5-1.5b__gsm8k__B__s0/model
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

import time  # noqa: E402

from offload.config import RunConfig, deep_update, load_base, load_runs, load_yaml, part, shard  # noqa: E402
from offload.train import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="run-list YAML")
    ap.add_argument("--only", nargs="*", help="train only runs whose name contains one of these strings")
    ap.add_argument("--model")
    ap.add_argument("--condition")
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-ft", action="store_true")
    ap.add_argument("--recovery-n", type=int)
    ap.add_argument("--init-adapter")
    ap.add_argument("--require-programs", action="store_true")
    ap.add_argument("--base", default=None, help="base config YAML (default configs/base.yaml)")
    ap.add_argument("--override", nargs="*", default=[], help="YAML files merged into the base config, in order")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--limit", type=int, help="use only the first N training problems (debugging)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--part", help="k/n: only part k of the run list split n ways (one part per session/account)")
    ap.add_argument("--shard", help="i/n: train every n-th run starting at i (one worker per GPU)")
    ap.add_argument("--stop-after-hours", type=float,
                    help="stop cleanly (checkpoint saved) once this much wall time has passed")
    args = ap.parse_args()
    deadline = time.time() + 3600 * args.stop_after_hours if args.stop_after_hours else None

    base = load_base(args.base)
    for o in args.override:
        base = deep_update(base, load_yaml(o))
    if args.runs:
        runs = load_runs(args.runs)
    else:
        runs = [RunConfig(model=args.model, condition=args.condition, dataset=args.dataset, seed=args.seed,
                          full_ft=args.full_ft, recovery_n=args.recovery_n, init_adapter=args.init_adapter,
                          require_programs=args.require_programs)]
    if args.only:
        runs = [r for r in runs if any(s in r.name for s in args.only)]
    runs = shard(part(runs, args.part), args.shard)
    out_root = Path(args.out) if args.out else ROOT / base.get("output_root", "runs")
    deferred = []
    for r in runs:
        if args.skip_existing and (out_root / r.name / "run.json").exists():
            print(f"[skip] {r.name}")
            continue
        if r.init_adapter:
            init = Path(r.init_adapter)
            cands = [init, ROOT / init]
            if init.parts[:1] == ("runs",):
                cands.append(out_root / init.relative_to("runs"))
            found = next((c for c in cands if (c / "adapter_config.json").exists()), None)
            if found is None:
                print(f"[defer] {r.name}: its B adapter {r.init_adapter} is not trained yet")
                deferred.append(r.name)
                continue
            r.init_adapter = str(found)
        if deadline is not None and time.time() > deadline:
            print("[stop] time budget used up; rerun the same command to continue")
            break
        print(f"[train] {r.name}")
        path = train(r, base, out_root, max_steps=args.max_steps, limit=args.limit, deadline=deadline)
        if path is None:
            print("[stop] time budget used up mid-run (checkpoint saved); rerun the same command to resume")
            break
        print(f"[done] {path}")
    if deferred:
        print(f"[deferred] {len(deferred)} recovery runs wait for their B adapters: rerun after those finish")


if __name__ == "__main__":
    main()
