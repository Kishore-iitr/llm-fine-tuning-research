"""End-to-end smoke test on CPU with the tiny random-init model.

1. Oracle check: a scripted model that writes the gold traces is scored under
   D1-D5 on the same problems; it must be perfect everywhere, and under D5 every
   used corrupted result must register as a silent override.
2. Train A, B and B' on the tiny model for a few steps (``configs/smoke.yaml``
   shrinks the batch), checking the masks on every example.
3. Evaluate the base model and the three adapters under D1-D5 on 20 GSM8K test
   problems with the HF backend, plus a small pass@k and teacher-forced pass.
4. Run the cross-run analysis on the results.

    python3 -X utf8 scripts/make_tiny_model.py      # once
    python3 -X utf8 scripts/smoke.py                 # ~20 minutes on a laptop CPU (HF generation dominates)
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
import time  # noqa: E402

DEPLOYMENTS = ["D1", "D2", "D3", "D4", "D5"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs_smoke"))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--train-limit", type=int, default=32, help="training problems per run")
    ap.add_argument("--problems", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--conditions", nargs="+", default=["A", "B", "Bw", "Bp"])
    ap.add_argument("--keep", action="store_true", help="keep an existing output directory")
    args = ap.parse_args()

    from offload.analysis import analyze, to_markdown
    from offload.config import CONFIG_DIR, RunConfig, deep_update, load_base, load_model, load_yaml
    from offload.data.io import read_jsonl
    from offload.eval.run import evaluate, load_test_set, print_summary
    from offload.runtime.engine import Limits
    from offload.runtime.scripted import ScriptedBackend, gold_policy
    from offload.train import resolve_path, train

    model_path = resolve_path(load_model("tiny")["path"])
    data_dir = ROOT / "data"
    if not Path(model_path, "config.json").exists():
        sys.exit(f"no tiny model at {model_path}: run scripts/make_tiny_model.py first")
    if not (data_dir / "processed" / "gsm8k" / "pool.jsonl").exists():
        sys.exit("no processed data: run scripts/download_data.py and scripts/build_data.py first")
    out_root = Path(args.out)
    if out_root.exists() and not args.keep:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, bool, str]] = []
    t_start = time.time()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)

    # 1. oracle ------------------------------------------------------------------
    print("[smoke] 1/4 oracle check")
    problems = load_test_set("gsm8k", data_dir, args.problems)
    oracle = ScriptedBackend(tok, gold_policy(tok, problems))
    s = evaluate(oracle, out_root / "oracle" / "eval", data_dir, condition="B", test_sets=["gsm8k"],
                 deployments=DEPLOYMENTS, limit=args.problems, teacher_forced=())
    g = s["test_sets"]["gsm8k"]
    for d in DEPLOYMENTS:
        checks.append((f"oracle accuracy {d} = 1", g[d]["accuracy"] == 1.0, f"{g[d]['accuracy']:.3f}"))
    checks.append(("oracle makes no D4 calls", g["D4"]["mean_calls"] == 0, str(g["D4"]["mean_calls"])))
    checks.append(("oracle D2 phantom calls > 0", g["D2"]["phantom_call_rate"] > 0, str(g["D2"]["phantom_call_rate"])))
    checks.append(("oracle D2 phantom-interpreter accuracy = 1", g["D2"]["phantom_interpreter_accuracy"] == 1.0,
                   str(g["D2"]["phantom_interpreter_accuracy"])))
    sor = g["D5"]["silent_override_rate"]
    checks.append(("oracle D5 silent overrides detected", sor is not None and sor > 0.9,
                   f"{sor} over {g['D5']['n_corrupted_used']} used corrupted results"))

    # 2. train -------------------------------------------------------------------
    print("[smoke] 2/4 training", args.conditions)
    base = deep_update(load_base(), load_yaml(CONFIG_DIR / "smoke.yaml"))
    run_dirs, stats = {}, {}
    for c in args.conditions:
        run = RunConfig(model="tiny", condition=c, dataset="gsm8k", seed=0)
        t0 = time.time()
        run_dirs[c] = train(run, base, out_root, max_steps=args.steps, limit=args.train_limit, device="cpu")
        meta = json.loads((run_dirs[c] / "run.json").read_text(encoding="utf-8"))
        st = meta["data"]
        losses = [h["loss"] for h in meta["log_history"] if "loss" in h]
        print(f"  {c}: {time.time() - t0:.0f}s, data {st}, losses {losses}")
        checks.append((f"{c} trained {args.steps} steps", meta["train_metrics"].get("train_runtime") is not None
                       and len(losses) == args.steps, str(losses)))
        stats[c] = st
        if c == "A":
            checks.append(("A has no runtime tokens", st["runtime_tokens"] == 0, json.dumps(st)))
    if "B" in stats and "Bp" in stats:
        b, bp = stats["B"], stats["Bp"]
        checks.append(("B and B' have the same runtime tokens (> 0)",
                       b["runtime_tokens"] == bp["runtime_tokens"] > 0, f"{b['runtime_tokens']}"))
        checks.append(("B's loss tokens = B''s minus exactly the value tokens (tags trained)",
                       b["loss_tokens"] == bp["loss_tokens"] - bp["value_tokens"]
                       and 0 < bp["value_tokens"] < bp["runtime_tokens"],
                       f"B {b['loss_tokens']}, B' {bp['loss_tokens']}, value {bp['value_tokens']}, "
                       f"runtime {bp['runtime_tokens']}"))
    if "Bw" in stats and "Bp" in stats:
        w, bp = stats["Bw"], stats["Bp"]
        checks.append(("Bw's loss tokens = B''s minus exactly the runtime tokens (tags masked)",
                       w["loss_tokens"] == bp["loss_tokens"] - bp["runtime_tokens"],
                       f"Bw {w['loss_tokens']}, B' {bp['loss_tokens']}, runtime {bp['runtime_tokens']}"))

    # 3. evaluate ----------------------------------------------------------------
    print("[smoke] 3/4 evaluation under", DEPLOYMENTS)
    from offload.eval.backends import HFBackend

    passk = {"n": 4, "ks": [1, 4], "temperature": 0.7, "top_p": 0.95, "subset": 5, "deployments": ["D4"]}
    limits = Limits(max_calls=16, max_new_tokens=args.max_new_tokens)
    targets = {"base": (None, out_root / "tiny__base" / "eval", "base")}
    targets.update({c: (str(d / "model"), d / "eval", c) for c, d in run_dirs.items()})
    for name, (adapter, eval_dir, cond) in targets.items():
        t0 = time.time()
        be = HFBackend.from_pretrained(model_path, adapter_path=adapter, device="cpu")
        s = evaluate(be, eval_dir, data_dir, condition=cond, test_sets=["gsm8k"], deployments=DEPLOYMENTS,
                     limit=args.problems, passk=passk, teacher_forced=("A", "B"), limits=limits, corrupt_prob=0.2)
        print(f"  {name}: {time.time() - t0:.0f}s")
        print_summary(s)
        g = s["test_sets"]["gsm8k"]
        ok = all(len(read_jsonl(eval_dir / "gsm8k" / d / "scored.jsonl")) == args.problems for d in DEPLOYMENTS)
        checks.append((f"{name}: {args.problems} scored episodes under each of D1-D5", ok, ""))
        checks.append((f"{name}: pass@k and teacher-forced outputs", "passk_D4" in g and "teacher_forced_B" in g,
                       json.dumps(g.get("passk_D4"))))
        leak = g["D4"].get("leak_rate")
        checks.append((f"{name}: no <calc under D4 (HF ban is exact)", leak == 0, str(leak)))

    # 4. analysis ----------------------------------------------------------------
    print("[smoke] 4/4 analysis")
    res = analyze(out_root, ["gsm8k"], DEPLOYMENTS, passk_ks=(1, 4), n_resamples=1000)
    md = to_markdown(res)
    (out_root / "analysis.md").write_text(md, encoding="utf-8")
    fam = res["families"].get("tiny__gsm8k__lora__inline", {})
    checks.append(("analysis has the planned comparisons",
                   {"A-B", "B-Bp", "A-Bp"} <= set(fam.get("gsm8k/D4/accuracy", {}).get("comparisons", {})),
                   str(list(fam.get("gsm8k/D4/accuracy", {}).get("comparisons", {})))))

    print("\n[smoke] checks")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"[smoke] {len(checks) - n_fail}/{len(checks)} checks passed in {time.time() - t_start:.0f}s; "
          f"outputs in {out_root}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
