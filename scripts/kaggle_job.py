"""One GPU session (Kaggle T4 x2, Colab, any machine): train and evaluate a run list, one worker per GPU.

    python3 -I -X utf8 scripts/kaggle_job.py --runs configs/runs/pilot.yaml --hours 11

Worker i (CUDA_VISIBLE_DEVICES=i) trains runs i, i+n, ... of the list (fp16 recipe on every GPU,
resumable checkpoints), then evaluates them under D1-D5 with vLLM (adapter merged
into the base).  Everything stops cleanly before ``--hours`` so the session ends on
its own and Kaggle saves /kaggle/working.  Start the same command in the next
session (with the previous output copied back) and it continues where it stopped.
Logs: <out>/../logs/<job>/worker<i>.log; analysis: <out>/../results/<job>/.

With --hub (needs HF_TOKEN, a write token) everything lives in a private Hugging Face dataset
repo (offload/hub.py): the job first pulls what earlier sessions of it left there (finished runs,
half-trained checkpoints, finished evaluations, the condition-C programs), pushes its outputs
every --hub-every minutes while it runs, and pushes once more at the end.  A session that
crashes loses at most those minutes; starting the same command again continues.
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
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

ALL_SETS = ["gsm8k", "gsm_hard", "math500", "arithchain_d2", "arithchain_d3", "arithchain_d4", "arithchain_d5",
            "arithchain_d6"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="/kaggle/working/runs")
    ap.add_argument("--hours", type=float, default=11.0, help="wall-time budget for this session")
    ap.add_argument("--gpus", type=int, help="workers, one per GPU (default: every visible GPU)")
    ap.add_argument("--recipe", nargs="*", help="training override yamls (default: configs/kaggle_t4.yaml, "
                                                "fp16 on every GPU, + gpu_24gb/gpu_40gb.yaml by GPU memory)")
    ap.add_argument("--test-sets", nargs="+", default=ALL_SETS)
    ap.add_argument("--deployments", nargs="+", default=["D1", "D2", "D3", "D4", "D5"])
    ap.add_argument("--passk", action="store_true", help="pass@k (n=64, D4) on the GSM8K subset")
    ap.add_argument("--teacher-forced", action="store_true")
    ap.add_argument("--base-model", nargs="*", default=[],
                    help="also evaluate these base models (spread over the workers, after their runs)")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--hub", action="store_true", help="pull from / push to the Hugging Face Hub (resume store)")
    ap.add_argument("--hub-repo", help="dataset repo (default $HF_REPO or <HF user>/offload-study)")
    ap.add_argument("--hub-every", type=float, default=10.0, help="minutes between pushes")
    ap.add_argument("--job", help="name for logs/ and results/ (default: the run list's file name [+ _part k of n])")
    ap.add_argument("--part", help="k/n: run only part k of the list split n ways, so n sessions (e.g. two Kaggle "
                                   "accounts) share a job without overlap; the base models go with part 1")
    args = ap.parse_args()
    end = time.time() + 3600 * args.hours
    out = Path(args.out)
    if args.part and args.part.split("/")[1] == "1":
        args.part = None
    if args.part:
        from offload.config import load_runs, part

        k, n = args.part.split("/")
        if k != "1":
            args.base_model = []  # the base models are evaluated by part 1 only
        print(f"[job] part {k} of {n}: {', '.join(r.name for r in part(load_runs(args.runs), args.part))}")
    job = args.job or Path(args.runs).stem + (f"_part{args.part.replace('/', 'of')}" if args.part else "")
    logs = out.parent / "logs" / job
    logs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    sync = hub_start(args, out, job) if args.hub else None
    try:
        run_job(args, out, logs, job, end)
    finally:
        if sync is not None:
            sync.stop()
            print(f"[hub] final push done ({sync.commits} commits this session) -> {sync.repo}")


def hub_start(args, out: Path, job: str):
    """Pull this job's state from the Hub, put the programs in place, start the background sync."""
    import shutil

    from offload import hub
    from offload.config import load_runs, part

    repo = hub.ensure_repo(hub.resolve_repo(args.hub_repo))
    root = out.parent
    pats = hub.run_patterns(part(load_runs(args.runs), args.part), args.base_model,
                            extra=[f"logs/{job}/*", "programs/programs.jsonl", "programs/programs_report.json"])
    if out.name != "runs":
        raise SystemExit("--hub needs --out <dir>/runs (the repo mirrors <dir>)")
    n = hub.pull(repo, root, pats)
    print(f"[hub] {repo}: pulled {n} files for {job}")
    prog = root / "programs" / "programs.jsonl"
    target = ROOT / "data" / "processed" / "gsm8k" / "programs.jsonl"
    if prog.exists() and not target.exists():
        shutil.copy2(prog, target)
        print(f"[hub] condition-C programs -> {target}")
    return hub.HubSync(repo, root, include=("runs", "logs", "results"), every=args.hub_every).start()


def run_job(args, out: Path, logs: Path, job: str, end: float) -> None:
    from offload.hardware import gpu_recipe, nvidia_gpus

    gpus = nvidia_gpus()
    args.gpus = args.gpus or max(1, len(gpus))
    recipe = [str(Path(r)) for r in args.recipe] if args.recipe else [str(r) for r in gpu_recipe(gpus)]
    print(f"[job] {args.gpus} worker(s) on {', '.join(g['name'] for g in gpus) or 'no GPU found'}; "
          f"training recipe {' + '.join(Path(r).name for r in recipe)}", flush=True)
    py = [sys.executable, "-I", "-X", "utf8"]
    procs = []
    for i in range(args.gpus):
        steps = []
        shard = ["--shard", f"{i}/{args.gpus}"] + (["--part", args.part] if args.part else [])
        if not args.eval_only:
            steps.append(py + [str(ROOT / "scripts" / "train.py"), "--runs", args.runs, *shard,
                               "--override", *recipe, "--out", str(out),
                               "--skip-existing", "--stop-after-hours", "{H}"])
        if not args.train_only:
            # fp16 on every GPU (a T4 has no bf16), so evaluations from different GPUs are comparable
            ev = ["--backend", "vllm", "--merge-lora", "--dtype", "float16", "--test-sets", *args.test_sets,
                  "--deployments",
                  *args.deployments, "--skip-existing", "--stop-after-hours", "{H}"]
            if args.passk:
                ev.append("--passk")
            if args.teacher_forced:
                ev.append("--teacher-forced")
            steps.append(py + [str(ROOT / "scripts" / "evaluate.py"), "--runs", args.runs, *shard,
                               "--runs-dir", str(out)] + ev)
            for bm in args.base_model[i::args.gpus]:
                steps.append(py + [str(ROOT / "scripts" / "evaluate.py"), "--model", bm,
                                   "--out", str(out / f"{bm}__base" / "eval")] + ev)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1")
        log = open(logs / f"worker{i}.log", "a", encoding="utf-8")
        procs.append((i, steps, env, log))

    # each worker runs its steps in order; the workers run in parallel
    def chain(i, steps, env, log):
        for cmd in steps:
            left = (end - time.time()) / 3600
            if left < 0.05:
                log.write("[job] no time left\n")
                return None
            cmd = [c.replace("{H}", f"{left:.3f}") for c in cmd]
            log.write(f"[job] {' '.join(cmd)}\n")
            log.flush()
            r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                log.write(f"[job] step failed with code {r.returncode}\n")
                return r.returncode
        return 0

    import threading

    def run_round() -> dict:
        results: dict = {}
        threads = [threading.Thread(target=lambda a=a: results.__setitem__(a[0], chain(*a))) for a in procs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results

    sizes = [os.path.getsize(log.name) for _, _, _, log in procs]
    results = run_round()
    # a recovery run waits ([defer]) while another worker still trains its B run; one more round,
    # if time is left, trains and evaluates those now instead of in the next session
    for _, _, _, log in procs:
        log.flush()
    new = b"".join(Path(log.name).read_bytes()[n:] for (_, _, _, log), n in zip(procs, sizes)).decode(errors="replace")
    if "[deferred]" in new and (end - time.time()) / 3600 > 0.25:
        print("[job] second round for runs that waited for their B adapters", flush=True)
        results = run_round()
    print(f"[job] worker exit codes: {results}; logs in {logs}")
    subprocess.run(py + [str(ROOT / "scripts" / "analyze.py"), "--runs-dir", str(out), "--out",
                         str(out.parent / "results" / job)], check=False)


if __name__ == "__main__":
    main()
