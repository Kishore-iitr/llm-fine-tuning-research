"""Generate condition-C programs for the GSM8K pool with Qwen2.5-Coder-7B-Instruct (GPU job).

    python3 -X utf8 scripts/generate_programs.py --backend vllm          # all pool problems
    python3 -X utf8 scripts/generate_programs.py --backend hf --limit 20 # a quick check
    # Kaggle T4 x2: fp16 weights (15.2 GB) split over both GPUs with tensor parallelism
    python3 -X utf8 scripts/generate_programs.py --backend vllm --tp 2 --limit 20   # smoke first
    python3 -X utf8 scripts/generate_programs.py --backend vllm --tp 2
    # if fp16 does not fit or misbehaves: Qwen's official 4-bit AWQ checkpoint (one T4 is enough)
    python3 -X utf8 scripts/generate_programs.py --backend vllm --awq

Greedy first; problems whose program fails validation are retried with sampling
(``--attempts`` samples at T=0.7).  Writes ``data/processed/gsm8k/programs.jsonl``
(one record per problem, ``valid`` true/false with a reason), a filter report,
and ``programs_review.md`` with 100 random valid programs for the manual check.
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
import random  # noqa: E402
from collections import Counter  # noqa: E402

from offload.data.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from offload.data.programs import CODER_MODEL, build_messages, extract_code, gold_steps_text, validate_program  # noqa: E402


AWQ_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
VLLM_OPTS: dict = {}


def generate_vllm(model: str, messages: list[list[dict]], temperature: float, n: int, seed: int) -> list[list[str]]:
    from vllm import LLM, SamplingParams

    from offload.hardware import auto_dtype_name

    if getattr(generate_vllm, "llm", None) is None:
        o = dict(VLLM_OPTS)
        quant = o.pop("quantization", None)
        generate_vllm.llm = LLM(model=model, dtype="float16" if quant else auto_dtype_name("cuda"), seed=seed,
                                max_model_len=o.pop("max_model_len", 4096), quantization=quant, **o)
    llm = generate_vllm.llm
    sp = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0, max_tokens=768, seed=seed)
    outs = llm.chat(messages, sp, use_tqdm=True)
    return [[c.text for c in o.outputs] for o in outs]


def generate_hf(model: str, messages: list[list[dict]], temperature: float, n: int, seed: int) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not hasattr(generate_hf, "m"):
        generate_hf.tok = AutoTokenizer.from_pretrained(model)
        from offload.hardware import auto_dtype_name

        generate_hf.m = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, auto_dtype_name("cuda")),
                                                             device_map="auto")
    tok, m = generate_hf.tok, generate_hf.m
    res = []
    torch.manual_seed(seed)
    for msgs in messages:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(m.device)
        kw = dict(max_new_tokens=768, do_sample=temperature > 0, num_return_sequences=n)
        if temperature > 0:
            kw.update(temperature=temperature, top_p=0.95)
        out = m.generate(ids, **kw)
        res.append([tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--model", default=CODER_MODEL)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--attempts", type=int, default=4, help="sampled retries for problems that fail greedily")
    ap.add_argument("--op-tolerance", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size (2 on Kaggle T4 x2)")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--enforce-eager", action="store_true", help="skip CUDA graphs (saves memory)")
    ap.add_argument("--awq", action="store_true", help=f"use {AWQ_MODEL} (4-bit) instead of the fp16 model")
    ap.add_argument("--out", help="output directory (default: data/processed/gsm8k)")
    ap.add_argument("--chunk", type=int, default=500, help="problems per generation call; progress is saved after each")
    args = ap.parse_args()
    if args.awq:
        args.model = AWQ_MODEL
    VLLM_OPTS.update(tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_mem,
                     max_model_len=args.max_model_len, enforce_eager=args.enforce_eager,
                     quantization="awq" if args.awq else None)
    d = Path(args.data) / "processed" / "gsm8k"
    pool = read_jsonl(d / "pool.jsonl")
    if args.out:
        d = Path(args.out)
        d.mkdir(parents=True, exist_ok=True)
    if args.limit:
        pool = pool[: args.limit]
    gen = generate_vllm if args.backend == "vllm" else generate_hf
    # resumable: finished problems are kept in programs_partial.jsonl after every chunk, so a
    # restarted session (e.g. after pulling it back from the Hugging Face Hub) skips them
    partial = d / "programs_partial.jsonl"
    records: dict[str, dict] = {r["id"]: r for r in read_jsonl(partial)} if partial.exists() else {}
    if records:
        print(f"[programs] resuming: {len(records)} problems already done")
    for attempt, (temp, n) in enumerate([(0.0, 1), (0.7, args.attempts)]):
        # attempt 0: problems never tried; attempt 1: problems still invalid after attempt 0 only
        todo = [p for p in pool if (p["id"] not in records if attempt == 0 else
                                    not records[p["id"]]["valid"] and records[p["id"]]["attempt"] < attempt)]
        for i in range(0, len(todo), args.chunk):
            chunk = todo[i: i + args.chunk]
            replies = gen(args.model, [build_messages(p) for p in chunk], temp, n, args.seed + attempt)
            for p, outs in zip(chunk, replies):
                best = None
                for r in outs:
                    rec = validate_program(extract_code(r), p, args.op_tolerance)
                    rec["attempt"] = attempt
                    if rec["valid"]:
                        best = rec
                        break
                    best = best or rec
                records[p["id"]] = best
            write_jsonl(partial, list(records.values()))
            print(f"[programs] attempt {attempt}: {min(i + args.chunk, len(todo))}/{len(todo)}", flush=True)
    rows = [records[p["id"]] for p in pool]
    write_jsonl(d / "programs.jsonl", rows)
    reasons = Counter(r["reason"] for r in rows if not r["valid"])
    rep = {"n": len(rows), "valid": sum(r["valid"] for r in rows), "valid_rate": sum(r["valid"] for r in rows) / len(rows),
           "invalid_reasons": dict(reasons), "model": args.model, "op_tolerance": args.op_tolerance}
    write_json(d / "programs_report.json", rep)
    print(rep)
    valid = [r for r in rows if r["valid"]]
    by_id = {p["id"]: p for p in pool}
    sample = random.Random(0).sample(valid, min(100, len(valid)))
    lines = ["# Manual check: 100 random valid programs\n",
             "Mark each one OK, or note where it drifts from the gold steps.\n"]
    for r in sample:
        lines += [f"## {r['id']}  (ops {r['n_ops']} vs gold {r['gold_n_ops']})\n",
                  "Gold steps:\n```\n" + gold_steps_text(by_id[r["id"]]) + "\n```\n",
                  "Program:\n```python\n" + r["code"] + "\n```\n", "- [ ] OK\n"]
    (d / "programs_review.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
