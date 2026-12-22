"""Mechanistic analysis (spec section 7).  Run on the GPU box after training.

    # 1. cache residuals at the read / operand / lens / after positions of gold traces
    python3 -X utf8 scripts/mech.py cache --run runs/qwen2.5-1.5b__arithchain__B__s0 --set arithchain --limit 1000
    python3 -X utf8 scripts/mech.py cache --run runs/qwen2.5-1.5b__arithchain__B__s0 --set pairs --limit 2000
    # 2. probes, controls, operation-swap test, covariance-projection test
    python3 -X utf8 scripts/mech.py probe --run runs/qwen2.5-1.5b__arithchain__B__s0
    # 3. activation patching B' -> B and A -> B under D2 (same problem and counterfactual pairs)
    python3 -X utf8 scripts/mech.py patch --receiver runs/...__B__s0 --donor runs/...__Bp__s0 --limit 200
    python3 -X utf8 scripts/mech.py patch --receiver runs/...__B__s0 --donor runs/...__A__s0 --limit 200
    # 4. CKA per layer between two runs' caches, and the logit lens
    python3 -X utf8 scripts/mech.py cka --a runs/...__B__s0 --b runs/...__Bp__s0
    python3 -X utf8 scripts/mech.py lens --run runs/...__B__s0

``--model <name>`` in place of ``--run`` analyses the base model (pass ``--fmt``).
Outputs go to ``<run>/mech/``.  The residual caches (1-3 GB each) go to ``$OFFLOAD_CACHE_DIR`` (default:
``mech_cache/`` in the code folder), outside runs/, so they are neither uploaded nor counted against Kaggle's
20 GB output folder.  scripts/mech_job.py runs everything and deletes each cache after its last use.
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
import os  # noqa: E402

from offload.config import load_model  # noqa: E402
from offload.data.io import read_jsonl, write_json  # noqa: E402
from offload.train import resolve_path  # noqa: E402

DATA = ROOT / "data" / "processed"
SETS = {
    "arithchain": [f"arithchain/test_d{d}.jsonl" for d in (2, 3, 4, 5, 6)],
    "gsm8k": ["gsm8k/test.jsonl"],
    "pairs": ["arithchain/pairs.jsonl"],
}


def run_info(args, which: str = "run"):
    """(model_path, adapter_path, fmt, out_dir) for --run/--model (or --receiver/--donor/--a/--b)."""
    target = getattr(args, which, None)
    if target and Path(target, "run.json").exists():
        meta = json.loads(Path(target, "run.json").read_text(encoding="utf-8"))
        cond = meta["run"]["condition"]
        fmt = "A" if cond in ("A", "nA") else "B"
        full = meta["run"]["full_ft"]
        model_path = str(Path(target) / "model") if full else meta["model_path"]
        return model_path, None if full else str(Path(target) / "model"), fmt, Path(target) / "mech"
    name = target or args.model
    return resolve_path(load_model(name)["path"]), None, args.fmt, ROOT / "runs" / f"{name}__base" / "mech"


def cache_root() -> Path:
    return Path(os.environ.get("OFFLOAD_CACHE_DIR") or ROOT / "mech_cache")


def cache_path(mech_dir: Path, set_name: str) -> Path:
    """The residual cache of the run whose outputs are in ``mech_dir`` (``<run>/mech``)."""
    return cache_root() / mech_dir.parent.name / f"cache_{set_name}"


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def load_model_for(model_path, adapter, device):
    from offload.eval.backends import HFBackend

    # fp16 on every GPU (a T4 has no bf16), so caches made on different GPUs are comparable
    dtype = "float16" if (device or ("cuda" if _cuda() else "cpu")) != "cpu" else "auto"  # auto: fp32 on CPU
    be = HFBackend.from_pretrained(model_path, adapter_path=adapter, device=device, dtype=dtype)
    return be.model, be.tokenizer


def load_set(name: str, limit: int | None, seed: int = 0):
    from offload.mech.cache import flatten_pairs

    if name == "pairs":
        pairs = read_jsonl(DATA / SETS["pairs"][0])[: limit or None]
        return flatten_pairs(pairs)
    rows = [r for f in SETS[name] for r in read_jsonl(DATA / f) if r.get("segments")]
    if limit and limit < len(rows):  # an even spread over files and problems
        from offload.data.splits import fixed_subset

        keep = set(fixed_subset([r["id"] for r in rows], limit, seed=seed, tag=f"mech-{name}"))
        rows = [r for r in rows if r["id"] in keep]
    return rows, None, None


def cmd_cache(args):
    from offload.mech.cache import build_cache, save_cache

    model_path, adapter, fmt, out = run_info(args)
    model, tok = load_model_for(model_path, adapter, args.device)
    problems, groups, extras = load_set(args.set, args.limit)
    layers = None if args.layers is None else [int(x) for x in args.layers]
    c = build_cache(model, tok, problems, args.fmt or fmt, layers=layers, groups=groups, extras=extras)
    p = save_cache(c, cache_path(out, args.set), {"model_path": model_path, "adapter": adapter, "set": args.set})
    print(f"[mech] cached {len(c['meta'])} steps x {len(c['layers'])} layers -> {p}")


def cmd_probe(args):
    from offload.mech.cache import load_cache
    from offload.mech.suite import probe_suite

    _, _, _, out = run_info(args)
    c = load_cache(cache_path(out, args.set))
    pp = cache_path(out, "pairs")
    pairs = load_cache(pp) if (pp / "info.json").exists() and args.set != "pairs" else None
    L = len(c["layers"])
    layers = list(range(0, L, args.stride)) + ([L - 1] if (L - 1) % args.stride else [])
    res = probe_suite(c, layers=layers, pairs_cache=pairs, null_perms=args.null_perms)
    write_json(out / f"probes_{args.set}.json", res)
    for k, v in res["probes"].items():
        accs = [round(r["accuracy"], 3) for r in v["circular"]]
        print(f"  {k:22s} best layer {v['best_layer']:3d}  circular {max(accs):.3f}  null p95 {v['null_at_best']['p95']:.3f}")
    own = res.get("ownership", {}).get("circular")
    if own:
        print(f"  ownership (layer {res['ownership']['layer']}): result units digit {own['target_before']['accuracy']:.3f}"
              f" -> {own['target_after']['accuracy']:.3f} after removing {len(res['ownership']['related'])} related values")
    print(f"[mech] {out / f'probes_{args.set}.json'}")


PATCH_DECODING = "greedy, no repetition penalty"  # results without it used Qwen's default penalty of 1.1


def patch_output(out: Path, args) -> Path:
    name = Path(args.donor).name if args.donor else "self"
    return out / f"patch_{'value_' if args.position == 'value' else ''}from_{name}.json"


def is_done(args) -> bool:
    """The step's result exists; a patching result must also come from the current decoding settings."""
    p = expected_output(args)
    if not p.exists():
        return False
    return args.cmd != "patch" or json.loads(p.read_text(encoding="utf-8")).get("decoding") == PATCH_DECODING


def cmd_patch(args):
    from offload.mech.patching import patch_experiment

    r_path, r_adapter, r_fmt, out = run_info(args, "receiver")
    d_path, d_adapter, d_fmt, _ = run_info(args, "donor")
    receiver, tok = load_model_for(r_path, r_adapter, args.device)
    donor = receiver if (d_path, d_adapter) == (r_path, r_adapter) else load_model_for(d_path, d_adapter, args.device)[0]
    layers = None if args.layers is None else [int(x) for x in args.layers]
    results = {}
    if args.mode in ("same", "both"):
        probs, _, _ = load_set(args.set if args.set != "pairs" else "arithchain", args.limit)
        items = [{"receiver": p, "donor": p, "step": k} for p in probs for k in range(min(len(
            [s for s in p["segments"] if s["type"] == "calc"]), args.steps_per_problem))]
        results["same"] = patch_experiment(receiver, donor, tok, items, r_fmt, d_fmt, layers,
                                           position=args.position)
    if args.mode in ("counterfactual", "both"):
        probs, groups, extras = load_set("pairs", args.limit)
        by_pair: dict = {}
        for p in probs:
            by_pair.setdefault(groups[p["id"]], []).append(p)
        items = []
        for pid, (a, b) in ((k, v) for k, v in by_pair.items() if len(v) == 2):
            step = extras[a["id"]]["target_step"]
            items += [{"receiver": a, "donor": b, "step": step}, {"receiver": b, "donor": a, "step": step}]
        results["counterfactual"] = patch_experiment(receiver, donor, tok, items, r_fmt, d_fmt, layers,
                                                     position=args.position)
    dest = patch_output(out, args)
    write_json(dest, {"decoding": PATCH_DECODING, "position": args.position, **results})
    for mode, r in results.items():
        s = r["summary"]
        print(f"  {mode}: n={s['n']} baseline {s['baseline_accuracy']:.3f} donor {s['donor_accuracy']:.3f}")
        for L, row in s["per_layer"].items():
            print(f"    layer {L:3d} " + " ".join(f"{k} {v:.3f}" for k, v in row.items()))
    print(f"[mech] {dest}")


def cmd_cka(args):
    from offload.mech.cache import load_cache
    from offload.mech.cka import cka_by_layer

    _, _, _, out_a = run_info(args, "a")
    _, _, _, out_b = run_info(args, "b")
    ca, cb = load_cache(cache_path(out_a, args.set)), load_cache(cache_path(out_b, args.set))
    res = {k: cka_by_layer(ca, cb, k) for k in ("read", "operand1", "after") if k in ca["H"] and k in cb["H"]}
    write_json(out_a / f"cka_vs_{Path(args.b).name}_{args.set}.json", res)
    for k, v in res.items():
        print(f"  {k:10s} " + " ".join(f"{x:.2f}" for x in v))


def cmd_lens(args):
    import numpy as np

    from offload.mech.cache import load_cache
    from offload.mech.model_io import logit_lens

    model_path, adapter, _, out = run_info(args)
    c = load_cache(cache_path(out, args.set))
    model, _ = load_model_for(model_path, adapter, args.device)
    ok = c["valid"]["lens"]
    targets = np.array([m["lens_target"] for m in c["meta"]])[ok]
    res = logit_lens(model, c["H"]["lens"][ok].astype(np.float32), targets)
    write_json(out / f"lens_{args.set}.json", res)
    print("  top1 per layer: " + " ".join(f"{x:.2f}" for x in res["top1"]))


def expected_output(args) -> Path:
    """The file whose existence means this step is done (for --skip-existing)."""
    if args.cmd == "cache":
        return cache_path(run_info(args)[3], args.set) / "info.json"
    if args.cmd == "probe":
        return run_info(args)[3] / f"probes_{args.set}.json"
    if args.cmd == "lens":
        return run_info(args)[3] / f"lens_{args.set}.json"
    if args.cmd == "patch":
        return patch_output(run_info(args, "receiver")[3], args)
    return run_info(args, "a")[3] / f"cka_vs_{Path(args.b).name}_{args.set}.json"


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cache", "probe", "patch", "cka", "lens"):
        p = sub.add_parser(name)
        p.add_argument("--set", default="arithchain", choices=list(SETS))
        p.add_argument("--device", default=None)
        p.add_argument("--fmt", choices=["A", "B"], default=None)
        p.add_argument("--model", help="base model config name (instead of --run)")
        p.add_argument("--skip-existing", action="store_true", help="skip if this step's output exists (resume)")
        if name in ("cache", "probe", "lens"):
            p.add_argument("--run")
        if name in ("cache", "patch"):
            p.add_argument("--limit", type=int)
            p.add_argument("--layers", nargs="*")
        if name == "probe":
            p.add_argument("--stride", type=int, default=1)
            p.add_argument("--null-perms", type=int, default=10)
        if name == "patch":
            p.add_argument("--receiver", required=True)
            p.add_argument("--donor")
            p.add_argument("--mode", choices=["same", "counterfactual", "both"], default="both")
            p.add_argument("--steps-per-problem", type=int, default=2)
            p.add_argument("--position", choices=["read", "value"], default="read",
                           help="read: the end of </calc> (A: '='); value: just before the result's first digit")
        if name == "cka":
            p.add_argument("--a", required=True)
            p.add_argument("--b", required=True)
    return ap


def main() -> None:
    args = parser().parse_args()
    if args.cmd == "patch" and not args.donor:
        args.donor = args.receiver
    if args.skip_existing and is_done(args):
        print(f"[skip] {args.cmd}: {expected_output(args)} exists")
        return
    {"cache": cmd_cache, "probe": cmd_probe, "patch": cmd_patch, "cka": cmd_cka, "lens": cmd_lens}[args.cmd](args)


if __name__ == "__main__":
    main()
