"""Run the whole mechanistic analysis (scripts/mech.py) of three runs and the base model, within the
disk space of a Kaggle or Colab session.

    python3 -X utf8 scripts/mech_job.py --b runs/...__B__s0 --bp runs/...__Bp__s0 --a runs/...__A__s0 \
        --base-model qwen2.5-1.5b --hours 11 --log logs/mech/mech.log

All residual caches together take about 25 GB, more than Kaggle's 20 GB output folder.  So caches live
outside the synced runs/ folder (``mech.cache_path``), each is built just before the first analysis that
reads it, and it is deleted once no remaining analysis needs it (peak about 10 GB).  Only the small JSON
results are kept.  An analysis whose result exists is skipped, and so are the caches only it needs, so a
rerun continues where the last session stopped.  Exit code 1 if anything failed or is left to do.
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
if sys.flags.no_user_site:
    site.addsitedir(site.getusersitepackages())

import argparse  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import mech  # noqa: E402

LIMITS = {"arithchain": 1000, "pairs": 2000, "gsm8k": 1000}


@dataclass
class Step:
    argv: list[str]
    output: Path
    needs: list[tuple[str, str]] = field(default_factory=list)  # (target, set) caches it reads

    def done(self) -> bool:
        return mech.is_done(_parse(self.argv))


def target_args(target: str, base: str) -> list[str]:
    return ["--model", base, "--fmt", "B"] if target == base else ["--run", target]  # base read in B's format


def _parse(argv):
    return mech.parser().parse_args(argv)


def cache_dir(target: str, base: str, s: str) -> Path:
    return mech.cache_path(mech.run_info(_parse(["cache", *target_args(target, base), "--set", s]))[3], s)


def plan(b: str, bp: str, a: str, base: str, patch_limit: int = 200) -> list[Step]:
    """Every analysis in an order that keeps few caches alive: patching (needs none), then model by
    model; B comes first because CKA compares the others with it."""
    def step(argv, needs=()):
        return Step(argv, mech.expected_output(_parse(argv)), list(needs))

    steps = [step(["patch", "--receiver", b, "--donor", d, "--limit", str(patch_limit), "--position", pos])
             for pos in ("value", "read") for d in (bp, a)]
    for t in (b, bp, a, base):
        for s in ("arithchain", "gsm8k"):
            steps.append(step(["lens", *target_args(t, base), "--set", s], [(t, s)]))
            if t in (bp, a):
                steps.append(step(["cka", "--a", b, "--b", t, "--set", s], [(b, s), (t, s)]))
        for s in ("arithchain", "gsm8k"):
            steps.append(step(["probe", *target_args(t, base), "--set", s], [(t, s), (t, "pairs")]))
    return steps


def run_mech(argv: list[str], log=None) -> bool:
    print(">>> mech.py", *argv, flush=True)
    r = subprocess.run([sys.executable, *(["-I"] if sys.flags.isolated else []), "-X", "utf8",
                        str(ROOT / "scripts" / "mech.py"), *argv],
                       cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    print(r.stdout[-2000:], r.stderr[-2000:] if r.returncode else "", flush=True)
    if log:
        log.write(f">>> mech.py {' '.join(argv)}\n{r.stdout}{r.stderr if r.returncode else ''}\n")
        log.flush()
    return r.returncode == 0


def execute(steps: list[Step], base: str, hours: float = 1e9, limits=None, run=run_mech) -> dict:
    """Run the unfinished steps, building and deleting caches on the way."""
    limits, t0 = limits or LIMITS, time.time()
    todo = [s for s in steps if not s.done()]
    failed: list[str] = []
    bad: set = set()  # caches that could not be built: not retried
    print(f"[mech_job] {len(steps) - len(todo)}/{len(steps)} analyses already done", flush=True)
    left = 0
    for i, st in enumerate(todo):
        if time.time() - t0 > hours * 3600:
            left = len(todo) - i
            print(f"[mech_job] {hours} h budget used: {left} analyses left, run again to continue")
            break
        for t, s in st.needs:
            if (t, s) not in bad and not (cache_dir(t, base, s) / "info.json").exists():
                if not run(["cache", *target_args(t, base), "--set", s, "--limit", str(limits[s])]):
                    bad.add((t, s))
                    shutil.rmtree(cache_dir(t, base, s), ignore_errors=True)  # a partial file only wastes disk
        if bad & set(st.needs):  # never probe without the pairs: the operation-swap test would silently vanish
            print(f"[mech_job] cache missing, skipped: {' '.join(st.argv)}", flush=True)
            failed.append(" ".join(st.argv))
        elif not run(st.argv):
            failed.append(" ".join(st.argv))
        later = {c for x in todo[i + 1:] for c in x.needs}
        for t, s in set(st.needs) - later:
            shutil.rmtree(cache_dir(t, base, s), ignore_errors=True)
    for f in failed:
        print("[mech_job] FAILED:", f)
    print(f"[mech_job] {sum(s.done() for s in steps)}/{len(steps)} analyses done", flush=True)
    return {"failed": failed, "left": left}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", required=True)
    ap.add_argument("--bp", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--base-model", default="qwen2.5-1.5b")
    ap.add_argument("--hours", type=float, default=1e9, help="start no new analysis after this many hours")
    ap.add_argument("--log", help="append the full output here")
    args = ap.parse_args()
    root = mech.cache_root()
    root.mkdir(parents=True, exist_ok=True)
    print(f"[mech_job] caches in {root}: {shutil.disk_usage(root).free / 1e9:.0f} GB free (needs about 10)")
    log = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log = open(args.log, "a", encoding="utf-8")
    res = execute(plan(args.b, args.bp, args.a, args.base_model), args.base_model, args.hours,
                  run=lambda argv: run_mech(argv, log))
    if log:
        log.close()
    sys.exit(1 if res["failed"] or res["left"] else 0)


if __name__ == "__main__":
    main()
