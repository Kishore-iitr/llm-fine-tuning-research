"""Build the lookup arm's data (second skill: a fact-lookup tool, mirroring A/B/B').

    python3 -X utf8 scripts/build_lookup.py download     # Wikidata -> data/raw/wikidata_lookup/ (~15 min, resumable)
    python3 -I -X utf8 scripts/build_lookup.py candidates   # -> data/processed/lookup/candidates.jsonl, facts.jsonl
    python3 -I -X utf8 scripts/build_lookup.py filter --backend vllm   # GPU: known-facts filter + entity-disjoint splits
    python3 -I -X utf8 scripts/build_lookup.py filter --backend stub   # CPU smoke: every fact counts as known

``filter`` asks the base model each hop closed-book (greedy, a short neutral prompt) and keeps the
two-hop questions whose two hops it answers correctly (alias-aware), then splits them so that no
test country or person appears in training.  It writes train/val/test.jsonl, filter_report.json and
filter_answers.jsonl next to the candidates.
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

RAW = ROOT / "data" / "raw" / "wikidata_lookup"
OUT = ROOT / "data" / "processed" / "lookup"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download")
    p.add_argument("--raw", default=str(RAW))
    p.add_argument("--per-country", type=int, default=40)
    p.add_argument("--min-sitelinks", type=int, default=25)
    p = sub.add_parser("candidates")
    p.add_argument("--raw", default=str(RAW))
    p.add_argument("--out", default=str(OUT))
    p = sub.add_parser("filter")
    p.add_argument("--dir", default=str(OUT), help="has candidates.jsonl and facts.jsonl; outputs go here")
    p.add_argument("--backend", default="vllm", choices=["vllm", "hf", "stub"])
    p.add_argument("--model", default="qwen2.5-1.5b", help="the base model whose knowledge defines 'known'")
    p.add_argument("--model-path", help="override the model config's path")
    p.add_argument("--device")
    p.add_argument("--dtype", default="float16", help="float16 on every GPU, as in the study")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--limit", type=int, help="only the first N candidates (smoke)")
    args = ap.parse_args()
    if args.cmd == "filter":
        filter_cmd(args)
    if args.cmd == "candidates":
        from offload.data.io import write_json, write_jsonl
        from offload.lookup.data import build_candidates
        from offload.lookup.wikidata import load_raw

        qs, facts, rep = build_candidates(load_raw(args.raw))
        out = Path(args.out)
        write_jsonl(out / "candidates.jsonl", qs)
        write_jsonl(out / "facts.jsonl", facts)
        write_json(out / "candidates_report.json", rep)
        meta = json.loads((Path(args.raw) / "meta.json").read_text(encoding="utf-8"))
        write_json(out / "source.json", meta)  # provenance: endpoint, licence (CC0), queries, date
        print(json.dumps(rep, indent=1))
    if args.cmd == "download":
        from offload.lookup.wikidata import download

        meta = download(args.raw, per_country=args.per_country, min_sitelinks=args.min_sitelinks)
        print(f"[download] {meta['n_countries']} countries -> {args.raw}")


def filter_cmd(args) -> None:
    import time

    from offload.data.io import read_json, read_jsonl, write_json, write_jsonl
    from offload.lookup.data import FILTER_PROMPT
    from offload.lookup.filter import MAX_NEW_TOKENS, ask_hops, hop_queries, run_filter, stub_answers

    d = Path(args.dir)
    questions = read_jsonl(d / "candidates.jsonl")
    if args.limit:
        questions = questions[: args.limit]
    facts = read_jsonl(d / "facts.jsonl")
    hops = hop_queries(questions)
    t0 = time.time()
    if args.backend == "stub":
        answers = stub_answers(hops)
        model = "stub (every fact known)"
    else:
        from offload.config import load_model
        from offload.eval.backends import load_backend
        from offload.train import resolve_path

        path = args.model_path or resolve_path(load_model(args.model)["path"])
        kw = {"dtype": args.dtype}
        if args.backend == "hf" and args.device:
            kw["device"] = args.device
        backend = load_backend(args.backend, path, None, **kw)
        answers = ask_hops(backend, hops)
        model = args.model_path or args.model
    splits, scored, rep = run_filter(answers, questions, facts, args.n_test, args.n_val, args.n_train)
    for k, rows in splits.items():
        write_jsonl(d / f"{k}.jsonl", rows)
    write_jsonl(d / "filter_answers.jsonl", scored)
    cand = read_json(d / "candidates_report.json") if (d / "candidates_report.json").exists() else {}
    report = {"model": model, "backend": args.backend, "dtype": args.dtype, "prompt": FILTER_PROMPT,
              "decoding": f"greedy, at most {MAX_NEW_TOKENS} new tokens, first line", "seconds": time.time() - t0,
              "candidates": cand, **rep}
    write_json(d / "filter_report.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
