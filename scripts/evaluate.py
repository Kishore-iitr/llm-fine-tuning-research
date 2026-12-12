"""Evaluate trained runs (or the base model) under D1-D5.

    # one LoRA run with vLLM on the GPU box
    python3 -X utf8 scripts/evaluate.py --run runs/qwen2.5-1.5b__gsm8k__B__s0 --backend vllm \
        --test-sets gsm8k gsm_hard arithchain_d2 arithchain_d3 arithchain_d4 arithchain_d5 arithchain_d6 math500 \
        --passk --teacher-forced
    # the base model (condition "base", calculator prompt)
    python3 -X utf8 scripts/evaluate.py --model qwen2.5-1.5b --backend vllm --test-sets gsm8k
    # every run of a run list, one worker per GPU (Kaggle T4 x2), merging LoRA into the base for vLLM
    CUDA_VISIBLE_DEVICES=0 python3 -X utf8 scripts/evaluate.py --runs configs/runs/pilot.yaml --shard 0/2 \
        --runs-dir /kaggle/working/runs --backend vllm --merge-lora --stop-after-hours 11
    # a recovery run's intermediate adapter (runs/<name>/adapters/step48 -> runs/<name>/eval_step48)
    python3 -X utf8 scripts/evaluate.py --run runs/...__rec16 --checkpoint step48 --deployments D2 D3 D4

Interrupted evaluations resume: finished (test set, deployment) results on disk are kept.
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
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

from offload.config import load_base, load_model, load_runs, part, shard  # noqa: E402
from offload.eval.backends import load_backend, merge_adapter  # noqa: E402
from offload.eval.run import TEST_SETS, eval_is_complete, evaluate, passk_applies, print_summary  # noqa: E402
from offload.runtime.engine import Limits  # noqa: E402
from offload.train import resolve_path  # noqa: E402


def target_for_run(run_dir: Path, checkpoint: str | None):
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    condition = meta["run"]["condition"]
    model_path, adapter = meta["model_path"], None
    if meta["run"]["full_ft"]:
        model_path = str(run_dir / "model")
    else:
        adapter = str(run_dir / ("adapters/" + checkpoint if checkpoint else "model"))
    out = run_dir / (f"eval_{checkpoint}" if checkpoint else "eval")
    return condition, model_path, adapter, out, meta["run"].get("seed", 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="a training run directory (has run.json and model/)")
    ap.add_argument("--runs", help="a run-list YAML: evaluate every finished run in it")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"), help="where --runs looks for run directories")
    ap.add_argument("--part", help="k/n: only part k of --runs split n ways (one part per session/account)")
    ap.add_argument("--shard", help="i/n: every n-th run of --runs starting at i (one worker per GPU)")
    ap.add_argument("--model", help="model config name, for the base model")
    ap.add_argument("--checkpoint", help="evaluate adapters/<checkpoint> (e.g. step48) instead of model/")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--test-sets", nargs="+", default=["gsm8k"], choices=list(TEST_SETS) + ["lookup"],
                    help="lookup: the lookup arm's test set, on its own (results in eval_lookup/)")
    ap.add_argument("--deployments", nargs="+", default=["D1", "D2", "D3", "D4", "D5"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--passk", action="store_true")
    ap.add_argument("--passk-deployments", nargs="+", default=["D4"])
    ap.add_argument("--passk-test-sets", nargs="+", default=["gsm8k"])
    ap.add_argument("--passk-n", type=int)
    ap.add_argument("--passk-all-seeds", action="store_true", help="pass@k for every seed, not only eval.passk_seeds")
    ap.add_argument("--full-test-sets", action="store_true", help="score every problem, ignoring eval.test_size")
    ap.add_argument("--teacher-forced", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    ap.add_argument("--dtype", default="auto", help="auto: bf16 where supported, else fp16 (T4)")
    ap.add_argument("--merge-lora", action="store_true", help="vLLM: merge the adapter into the base first")
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip runs whose finished evaluation already covers this request (test sets, deployments, "
                         "pass@k, teacher forcing); otherwise only the missing parts are computed")
    ap.add_argument("--stop-after-hours", type=float,
                    help="start no new run, test set or deployment after this much time (rerun to continue)")
    ap.add_argument("--no-resume", action="store_true", help="recompute results already on disk")
    args = ap.parse_args()
    t_start = time.time()
    deadline = t_start + 3600 * args.stop_after_hours if args.stop_after_hours else None

    base = load_base()
    ev = base["eval"]
    lookup = "lookup" in args.test_sets
    if lookup and args.test_sets != ["lookup"]:
        raise SystemExit("--test-sets lookup cannot be combined with the arithmetic test sets")
    targets = []
    if args.runs:
        for r in shard(part(load_runs(args.runs), args.part), args.shard):
            d = Path(args.runs_dir) / r.name
            if not (d / "run.json").exists():
                print(f"[missing] {r.name}: not trained (yet)")
                continue
            targets.append(target_for_run(d, args.checkpoint))
    elif args.run:
        c, m, a, o, sd = target_for_run(Path(args.run), args.checkpoint)
        targets.append((c, m, a, Path(args.out) if args.out else o, sd))
    else:
        out = Path(args.out) if args.out else ROOT / "runs" / f"{args.model}__base" / "eval"
        targets.append(("base", resolve_path(load_model(args.model)["path"]), None, out, None))

    passk = None
    if args.passk:
        passk = {"n": args.passk_n or ev["passk_n"], "ks": ev["passk_ks"], "temperature": ev["passk_temperature"],
                 "top_p": ev["passk_top_p"], "subset": ev["passk_subset"], "deployments": args.passk_deployments,
                 "test_sets": args.passk_test_sets}
    passk_seeds = None if args.passk_all_seeds else ev.get("passk_seeds")
    test_size = None if args.full_test_sets else ev.get("test_size")
    tf = ("A", "B") if args.teacher_forced else ()
    if lookup:  # the lookup arm: its own results folder, no pass@k, no teacher forcing
        from offload.lookup.evaluate import lookup_out

        targets = [(c, m, a, lookup_out(o), sd) for c, m, a, o, sd in targets]
        passk, tf = None, ()
    for condition, model_path, adapter, out, seed in targets:
        run_passk = passk if passk and passk_applies(seed, passk_seeds) else None
        if args.skip_existing and eval_is_complete(out / "summary.json", args.test_sets, args.deployments,
                                                   run_passk, tf):
            print(f"[skip] {out}")
            continue
        if deadline is not None and time.time() > deadline:
            print("[stop] time budget used up; rerun the same command to continue")
            break
        kw: dict = {}
        tmp = None
        if args.backend == "hf":
            kw["dtype"] = args.dtype
            if args.device:
                kw["device"] = args.device
        else:
            kw.update(seed=args.seed, dtype=args.dtype, tensor_parallel_size=args.tp,
                      gpu_memory_utilization=args.gpu_mem, enforce_eager=args.enforce_eager)
            if adapter and args.merge_lora:
                tmp = tempfile.mkdtemp(prefix="merged_")
                print(f"[merge] {adapter} -> {tmp}")
                model_path, adapter = merge_adapter(model_path, adapter, tmp, args.dtype), None
        backend = load_backend(args.backend, model_path, adapter, **kw)
        if passk and not run_passk:
            print(f"[passk] skipped for seed {seed} (eval.passk_seeds = {passk_seeds}; --passk-all-seeds to run it)")
        program = condition == "C"
        limits = Limits(max_calls=ev["max_calls"],
                        max_new_tokens=ev["max_new_tokens_program"] if program else ev["max_new_tokens"])
        if lookup:
            from offload.lookup.evaluate import evaluate_lookup

            summary = evaluate_lookup(backend, out, ROOT / base.get("data_dir", "data"), condition=condition,
                                      deployments=args.deployments, limit=args.limit, max_calls=ev["max_calls"],
                                      corrupt_prob=ev["corrupt_prob"], seed=args.seed, resume=not args.no_resume,
                                      deadline=deadline)
        else:
            summary = evaluate(backend, out, ROOT / base.get("data_dir", "data"), condition=condition,
                               test_sets=args.test_sets, deployments=args.deployments, limit=args.limit,
                               passk=run_passk, teacher_forced=tf, limits=limits,
                               corrupt_prob=ev["corrupt_prob"], seed=args.seed, resume=not args.no_resume,
                               deadline=deadline, test_size=test_size)
        print(f"[eval] {out}" + ("  (incomplete: time budget; rerun to continue)" if summary.get("incomplete") else ""))
        print_summary(summary)
        del backend
        _free_gpu()
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


if __name__ == "__main__":
    main()
