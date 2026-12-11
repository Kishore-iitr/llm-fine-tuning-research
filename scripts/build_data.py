"""Build every processed dataset.

    python3 -I -X utf8 scripts/build_data.py            # GSM8K + ArithChain + test sets

Reads ``data/raw`` (from scripts/download_data.py) and writes ``data/processed``.
Prints and saves the GSM8K filter report.
"""
from __future__ import annotations

import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.flags.no_user_site:  # python -I: re-add the user's installed packages, never the cwd
    site.addsitedir(site.getusersitepackages())

import argparse  # noqa: E402
import json  # noqa: E402

from offload.data import arithchain, gsm8k, testsets  # noqa: E402
from offload.data.io import write_json, write_jsonl  # noqa: E402
from offload.data.splits import split_holdout  # noqa: E402


def build_gsm8k(raw: Path, out: Path, n_recovery: int, n_val: int, seed: int, strict: bool) -> dict:
    rows = gsm8k.load_gsm8k(raw, "train")
    kept, report = gsm8k.rewrite_all(rows, strict=strict)
    write_jsonl(out / "pool.jsonl", kept)
    splits = split_holdout([p["id"] for p in kept], n_recovery, n_val, seed)
    write_json(out / "splits.json", splits)
    report["splits"] = {k: len(v) for k, v in splits.items()}
    test, trep = testsets.gsm8k_test(raw)
    write_jsonl(out / "test.jsonl", test)
    report["test"] = trep
    write_json(out / "filter_report.json", report)
    return report


def build_arithchain(out: Path, n_train: int, n_val: int, n_test: int, n_pairs: int, train_digits, seed: int) -> dict:
    train = arithchain.generate_set(n_train + n_val, train_digits, seed=seed, prefix="arith-train")
    for i, p in enumerate(train):
        p["split"] = "train" if i < n_train else "val"
    write_jsonl(out / "train.jsonl", [p for p in train if p["split"] == "train"])
    write_jsonl(out / "val.jsonl", [p for p in train if p["split"] == "val"])
    seen = {p["question"] for p in train}
    rep = {"train": n_train, "val": n_val, "train_digits": list(train_digits), "test": {}}
    for d in (2, 3, 4, 5, 6):
        test = [p for p in arithchain.generate_set(n_test + 50, [d], seed=seed + 1000 + d, prefix=f"arith-test-d{d}")
                if p["question"] not in seen][:n_test]
        for p in test:
            p["dataset"] = f"arithchain_d{d}"
        write_jsonl(out / f"test_d{d}.jsonl", test)
        rep["test"][d] = len(test)
    pairs = arithchain.generate_minimal_pairs(n_pairs, seed=seed + 7)
    write_jsonl(out / "pairs.jsonl", pairs)
    rep["pairs"] = len(pairs)
    write_json(out / "report.json", rep)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-recovery", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--no-strict", action="store_true", help="keep problems with stray numbers (proposal's stricter rule off)")
    ap.add_argument("--arith-train", type=int, default=10_000)
    ap.add_argument("--arith-val", type=int, default=500)
    ap.add_argument("--arith-test", type=int, default=1_000)
    ap.add_argument("--arith-pairs", type=int, default=2_000)
    ap.add_argument("--arith-train-digits", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--only", nargs="*", default=["gsm8k", "arithchain", "tests"])
    args = ap.parse_args()
    data = Path(args.data)
    raw, proc = data / "raw", data / "processed"
    if "gsm8k" in args.only:
        rep = build_gsm8k(raw / "gsm8k", proc / "gsm8k", args.n_recovery, args.n_val, args.seed, not args.no_strict)
        print("[gsm8k]", json.dumps(rep, indent=1))
    if "arithchain" in args.only:
        rep = build_arithchain(proc / "arithchain", args.arith_train, args.arith_val, args.arith_test,
                               args.arith_pairs, args.arith_train_digits, args.seed)
        print("[arithchain]", json.dumps(rep))
    if "tests" in args.only:
        gh, ghrep = testsets.gsm_hard(raw / "gsm_hard", data / "gsm_hard_label_errors.txt")
        write_jsonl(proc / "gsm_hard" / "test.jsonl", gh)
        write_json(proc / "gsm_hard" / "report.json", ghrep)
        print("[gsm_hard]", ghrep)
        m, mrep = testsets.math500(raw / "math500")
        write_jsonl(proc / "math500" / "test.jsonl", m)
        print("[math500]", mrep)


if __name__ == "__main__":
    main()
