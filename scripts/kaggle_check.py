"""First cell of every Kaggle GPU job: environment and fp16-stability checks.

    python3 -X utf8 scripts/kaggle_check.py env                 # GPUs, bf16, versions, disk
    python3 -X utf8 scripts/kaggle_check.py fp16 --model qwen2.5-1.5b
    python3 -X utf8 scripts/kaggle_check.py train --model qwen2.5-1.5b --steps 30
    python3 -X utf8 scripts/kaggle_check.py gen --model qwen2.5-1.5b      # vLLM generation speed

``fp16``: runs 32 B-format training examples through the model in fp16 and in
fp32 and reports, per layer, the largest residual-stream magnitude (fp16
overflows at 65,504), any inf/NaN, and how far the fp16 per-token loss is from
fp32.  ``train``: a short fp16 LoRA run with the Kaggle recipe; reports the
loss curve and how many steps the loss scaler skipped (non-finite gradient
norm).  A few skips at the start are normal while the scale calibrates.  It then
trains one step on the largest micro-batch that runs without gradient
checkpointing (``checkpointing_above_tokens``) and reports peak memory.
``gen``: GSM8K episodes through the real engine and vLLM (D1, greedy), and the
generated tokens per second, for ``scripts/estimate_gpu_hours.py --gen-tps``.

Verdict lines start with PASS / WARN / FAIL.  If fp16 fails, fall back to fp32
(``training.fp16: false``; ~3-4x slower on a T4) and report it.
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
import math  # noqa: E402
import shutil  # noqa: E402


def cmd_env(args) -> None:
    import importlib.metadata as md

    import torch

    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda {torch.version.cuda}")
    for p in ("transformers", "trl", "peft", "accelerate", "datasets", "vllm", "liger-kernel", "triton"):
        try:
            print(f"  {p} {md.version(p)}")
        except md.PackageNotFoundError:
            print(f"  {p} not installed")
    n = torch.cuda.device_count()
    print(f"GPUs: {n}")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        cc = torch.cuda.get_device_capability(i)
        print(f"  {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, compute capability {cc[0]}.{cc[1]}, "
              f"native bf16 {'yes' if cc[0] >= 8 else 'no'}")
    for d in ("/kaggle/working", "/tmp", str(ROOT)):
        if Path(d).exists():
            u = shutil.disk_usage(d)
            print(f"disk {d}: {u.free / 2**30:.1f} GiB free")
    print("PASS env" if n else "FAIL env: no GPU")


def _examples(tok, n: int):
    from offload.data.build import tokenize_example, training_examples

    exs = training_examples("gsm8k", "B", ROOT / "data", limit=n)
    return [tokenize_example(tok, e) for e in exs]


def cmd_fp16(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from offload.config import load_model
    from offload.mech.model_io import capture, n_layers
    from offload.train import resolve_path

    path = args.model_path or resolve_path(load_model(args.model)["path"])
    tok = AutoTokenizer.from_pretrained(path)
    exs = _examples(tok, args.n)
    res = {}
    for dtype in (torch.float16, torch.float32):
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to("cuda").eval()
        L = n_layers(model)
        maxabs = [0.0] * (L + 1)
        nonfinite, nll = 0, []
        for ex in exs:
            ids = torch.tensor([ex.input_ids], device="cuda")
            with torch.no_grad(), capture(model, range(L + 1)) as st:
                logits = model(input_ids=ids).logits.float()
            for i in range(L + 1):
                h = st[i].float()
                nonfinite += int((~torch.isfinite(h)).sum())
                maxabs[i] = max(maxabs[i], float(h[torch.isfinite(h)].abs().max()))
            lab = torch.tensor(ex.labels[1:], device="cuda")
            lp = torch.log_softmax(logits[0, :-1], -1)
            keep = lab != -100
            nll.append(-lp[keep].gather(1, lab[keep][:, None])[:, 0])
            nonfinite += int((~torch.isfinite(logits)).sum())
        res[str(dtype)] = {"maxabs": maxabs, "nonfinite": nonfinite, "nll": torch.cat(nll).cpu()}
        del model
        torch.cuda.empty_cache()
    h, f = res["torch.float16"], res["torch.float32"]
    peak = max(h["maxabs"])
    diff = (h["nll"] - f["nll"]).abs()
    print("layer max |residual| (fp16): " + " ".join(f"{x:.0f}" for x in h["maxabs"]))
    print(f"mean loss fp16 {h['nll'].mean():.4f} vs fp32 {f['nll'].mean():.4f}; per-token |diff| "
          f"mean {diff.mean():.4f}, max {diff.max():.4f}")
    if h["nonfinite"]:
        print(f"FAIL fp16: {h['nonfinite']} non-finite values")
    elif peak > 0.25 * 65504:
        print(f"WARN fp16: residual peak {peak:.0f} is within 4x of the fp16 limit")
    elif abs(float(h["nll"].mean() - f["nll"].mean())) > 0.05:
        print("WARN fp16: mean loss differs from fp32 by more than 0.05")
    else:
        print(f"PASS fp16 forward (peak {peak:.0f}, limit 65504)")


def cmd_train(args) -> None:
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one run per GPU, as in kaggle_job.py
    from offload.config import CONFIG_DIR, RunConfig, deep_update, load_base, load_yaml
    from offload.train import train

    from offload.hardware import gpu_recipe

    files = [Path(r) for r in args.recipe] if args.recipe else gpu_recipe()
    args.recipe = files[-1]  # the file that sets checkpointing_above_tokens
    print(f"training recipe: {' + '.join(f.name for f in files)}")
    base = load_base()
    for f in files:
        base = deep_update(base, load_yaml(f))
    base = deep_update(base, {"training": {"logging_steps": 1, "eval_each_epoch": False, "checkpoint_every": 0,
                                           "warmup_ratio": 0.1}})
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    run = RunConfig(model=args.model, condition="B", dataset="gsm8k", seed=0)
    d = train(run, base, out, max_steps=args.steps, limit=args.steps * 64)
    meta = json.loads((d / "run.json").read_text())
    logs = [h for h in meta["log_history"] if "loss" in h]
    losses = [h["loss"] for h in logs]
    bad = sum(1 for h in logs if not math.isfinite(h.get("grad_norm", 0.0)))
    print("loss: " + " ".join(f"{x:.3f}" for x in losses))
    print(f"steps with a non-finite gradient norm (skipped by the scaler): {bad}/{len(logs)}; "
          f"{meta['seconds'] / max(1, len(logs)):.1f} s/step; precision {meta['precision']}")
    st = meta["data"]
    tok_per_s = st["total_tokens"] / st["kept"] * len(logs) * meta["effective_batch"] / meta["seconds"]
    print(f"training throughput: {tok_per_s:.0f} tokens/s on one GPU "
          f"(use it in scripts/estimate_gpu_hours.py --train-tps {tok_per_s:.0f})")
    print(f"gradient checkpointing {'on' if meta['gradient_checkpointing'] else 'off'}, Liger kernels "
          f"{'on' if meta['liger_kernel'] else 'off'}, micro-batch {meta['per_device_batch']}, "
          f"longest example {meta['longest_example']} tokens")
    if any(not math.isfinite(x) for x in losses) or bad > max(3, len(logs) // 5):
        print(f"FAIL {meta['precision']} training: non-finite losses or too many skipped steps")
    elif losses[-1] >= losses[0]:
        print(f"WARN {meta['precision']} training: loss did not go down")
    else:
        print(f"PASS {meta['precision']} training ({losses[0]:.3f} -> {losses[-1]:.3f})")
    _memory_probe(args, base)


def _memory_probe(args, base: dict) -> None:
    """One optimiser step on the worst micro-batch that skips gradient checkpointing:
    per-device batch x (checkpointing_above_tokens / per-device batch) tokens, every token
    trained, through the same SFTTrainer path as offload.train (TRL's chunked loss, Liger)."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from offload.config import load_model
    from offload.train import resolve_path

    import gc

    gc.collect()
    torch.cuda.empty_cache()  # free the 30-step run's model before measuring
    r = base["training"]
    if r.get("gradient_checkpointing") != "auto":
        print("SKIP memory probe: gradient_checkpointing is not 'auto'")
        return
    per_dev, budget = int(r["per_device_batch"]), int(r["checkpointing_above_tokens"])
    length = budget // per_dev
    path = resolve_path(load_model(args.model)["path"])
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(100, tok.vocab_size - 100, (per_dev, length), generator=g).tolist()
    ds = Dataset.from_dict({"input_ids": ids, "labels": ids})
    bf16 = bool(r.get("bf16"))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if bf16 else torch.float16)
    lc = base["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=list(lc["target_modules"]), bias="none",
                                             task_type="CAUSAL_LM"))
    cfg = SFTConfig(output_dir=str(Path(args.out) / "probe"), max_steps=1, per_device_train_batch_size=per_dev,
                    gradient_accumulation_steps=1, fp16=not bf16, bf16=bf16, gradient_checkpointing=False,
                    use_liger_kernel=bool(r.get("liger_kernel")), max_length=length, packing=False,
                    padding_free=False, dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False,
                    report_to="none", save_strategy="no", logging_steps=1)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError:
        print(f"FAIL memory: out of memory at {per_dev} x {length} tokens without checkpointing; lower "
              f"checkpointing_above_tokens in configs/{args.recipe.name} to {budget // 2}")
        return
    total = torch.cuda.get_device_properties(0).total_memory
    peak = torch.cuda.max_memory_reserved()
    msg = f"{per_dev} x {length} tokens without checkpointing: peak {peak / 2**30:.1f} of {total / 2**30:.1f} GiB"
    if peak > 0.92 * total:
        print(f"WARN memory: {msg}; lower checkpointing_above_tokens in configs/{args.recipe.name} to {budget // 2}")
    else:
        print(f"PASS memory: {msg}")


def cmd_gen(args) -> None:
    import os
    import time

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from offload.config import load_model
    from offload.eval.backends import load_backend
    from offload.eval.run import load_test_set
    from offload.runtime.engine import Limits, Sampling, run_episodes
    from offload.runtime.protocols import get_protocol
    from offload.train import resolve_path

    path = args.model_path or resolve_path(load_model(args.model)["path"])
    be = load_backend("vllm", path, None, dtype="auto", seed=0, gpu_memory_utilization=0.85)
    probs = load_test_set("gsm8k", ROOT / "data", args.n)
    t0 = time.time()
    eps = run_episodes(be, probs, "D1", get_protocol("calc", be.tokenizer), sampling=Sampling(0.0, 1.0, 0),
                       limits=Limits(max_new_tokens=1024))
    dt = time.time() - t0
    n_tok = sum(e["n_model_tokens"] for e in eps)
    print(f"{len(eps)} GSM8K episodes (D1, greedy): {n_tok} generated tokens in {dt:.0f} s = {n_tok / dt:.0f} "
          f"tokens/s on one GPU, {n_tok / len(eps):.0f} tokens per episode "
          f"(use it in scripts/estimate_gpu_hours.py --gen-tps {n_tok / dt:.0f})")
    print("PASS gen" if n_tok else "FAIL gen: nothing generated")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    p = sub.add_parser("fp16")
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--model-path")
    p.add_argument("--n", type=int, default=32)
    p = sub.add_parser("train")
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--out", default="/tmp/fp16_check" if Path("/tmp").is_dir() else "runs_fp16_check")
    p.add_argument("--recipe", nargs="*", help="training override yamls (default: picked from the GPU memory)")
    p = sub.add_parser("gen")
    p.add_argument("--model", default="qwen2.5-1.5b")
    p.add_argument("--model-path")
    p.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    {"env": cmd_env, "fp16": cmd_fp16, "train": cmd_train, "gen": cmd_gen}[args.cmd](args)


if __name__ == "__main__":
    main()
