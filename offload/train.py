"""Supervised fine-tuning with TRL SFTTrainer + PEFT (spec section 4).

The dataset is tokenised here (with :mod:`offload.masking`, every example
checked) and handed to SFTTrainer pre-tokenised with a ``labels`` column and
``skip_prepare_dataset=True``, so TRL's collator pads our labels unchanged:
the loss mask the trainer uses is exactly the one the tests verify.  No packing.

Interruptions (Kaggle's 12-hour sessions): with ``checkpoint_every`` > 0 a
resumable checkpoint (adapter + optimiser + scheduler + RNG) is kept in
``<run>/trainer/checkpoint-*`` and a restarted run resumes from it.  A
``deadline`` (Unix time) stops training cleanly at the next step after it,
saving a checkpoint; :func:`train` then returns ``None`` and writes no
``run.json``, so the run counts as unfinished.  A finished run deletes its
checkpoints to keep the output small.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from offload.config import ROOT, RunConfig, load_base, load_model, recipe, train_size
from offload.data.build import tokenize_example, training_examples
from offload.data.io import atomic_write_text
from offload.masking import IGNORE


def resolve_path(p: str) -> str:
    q = ROOT / p
    return str(q) if q.exists() else p


def build_dataset(tokenizer, examples: list[dict], max_length: int, check: bool = True):
    """Tokenise; drop (never truncate) examples longer than ``max_length`` so masks stay exact."""
    from datasets import Dataset

    ids, labels, kept = [], [], []
    stats = {"n": len(examples), "dropped_too_long": 0, "assistant_tokens": 0, "runtime_tokens": 0,
             "value_tokens": 0, "loss_tokens": 0,
             "total_tokens": 0}
    for e in examples:
        ex = tokenize_example(tokenizer, e, check=check)
        if len(ex) > max_length:
            stats["dropped_too_long"] += 1
            continue
        ids.append(ex.input_ids)
        labels.append(ex.labels)
        kept.append(e["id"])
        stats["assistant_tokens"] += sum(ex.assistant_mask)
        stats["runtime_tokens"] += sum(ex.runtime_mask)
        stats["value_tokens"] += sum(ex.value_mask)
        stats["total_tokens"] += len(ex)
        stats["loss_tokens"] += sum(lab != IGNORE for lab in ex.labels)
    stats["kept"] = len(kept)
    return Dataset.from_dict({"input_ids": ids, "labels": labels}), kept, stats


def _callbacks(save_at, adapters_dir: Path, deadline: float | None, state: dict):
    from transformers import TrainerCallback

    class SaveAdapters(TrainerCallback):
        """Save the adapter at fixed optimiser steps (recovery runs)."""

        def on_step_end(self, args, st, control, model=None, **kw):
            if st.global_step in save_at and st.is_world_process_zero:
                model.save_pretrained(str(adapters_dir / f"step{st.global_step}"))

    class Deadline(TrainerCallback):
        def on_step_end(self, args, st, control, **kw):
            if deadline is not None and time.time() > deadline:
                state["stopped"] = st.global_step
                control.should_save = True
                control.should_training_stop = True

    return [SaveAdapters(), Deadline()]


def use_checkpointing(r: dict, per_dev: int, longest: int, cuda: bool) -> bool:
    """``training.gradient_checkpointing``: true, false or "auto".  "auto" turns it on only when
    the largest micro-batch (per-device batch x the longest example: a batch is padded to its
    longest example) exceeds ``checkpointing_above_tokens``, so short-sequence runs skip the
    recomputation (about a quarter of the training time) and long ones still fit.  Off on CPU."""
    gc = r.get("gradient_checkpointing")
    if not cuda or not gc:
        return False
    if gc == "auto":
        return per_dev * longest > int(r.get("checkpointing_above_tokens") or 0)
    return True


def last_checkpoint(trainer_dir: Path) -> str | None:
    """The newest complete checkpoint (weights, optimiser, scheduler, trainer state); a partial
    one left by a crash or an interrupted Hub upload is skipped."""
    from offload.hub import latest_complete_checkpoint

    return latest_complete_checkpoint(trainer_dir)


def train(
    run: RunConfig,
    base: dict | None = None,
    out_root: str | Path | None = None,
    max_steps: int | None = None,
    limit: int | None = None,
    device: str | None = None,
    deadline: float | None = None,
) -> Path | None:
    import shutil

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    base = base or load_base()
    r = recipe(base, run)
    model_cfg = load_model(run.model)
    model_path = resolve_path(model_cfg["path"])
    data_dir = ROOT / base.get("data_dir", "data")
    out = Path(out_root or ROOT / base.get("output_root", "runs")) / run.name
    out.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available() and device != "cpu"
    bf16 = bool(r.get("bf16")) and cuda
    fp16 = bool(r.get("fp16")) and cuda and not bf16
    if bf16:
        from offload.hardware import bf16_native

        if not bf16_native():
            raise RuntimeError("this GPU has no native bf16 (e.g. a T4): add --override configs/kaggle_t4.yaml "
                               "(fp16 with loss scaling)")

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = training_examples(
        run.dataset, run.condition, data_dir, require_programs=run.require_programs,
        mix_seed=0, recovery_n=run.recovery_n, limit=train_size(base, run.dataset, limit),
    )
    train_ds, kept_ids, stats = build_dataset(tok, examples, r["max_length"], check=r.get("check_masks", True))
    longest = max((len(x) for x in train_ds["input_ids"]), default=0)
    eval_ds = None
    if r.get("eval_each_epoch") and run.condition != "recovery":
        val_cond = "B" if run.condition.startswith("M-") else run.condition
        val = training_examples(run.dataset, val_cond, data_dir, split="val", require_programs=run.require_programs,
                                limit=limit)
        eval_ds, _, _ = build_dataset(tok, val, r["max_length"], check=False)

    import os

    n_gpus = int(os.environ.get("WORLD_SIZE", "1")) if cuda else 1  # DDP processes (torchrun); 1 otherwise
    if cuda and n_gpus == 1 and torch.cuda.device_count() > 1:
        raise RuntimeError("several GPUs visible in one process: set CUDA_VISIBLE_DEVICES (one run per GPU) "
                           "or launch with torchrun")
    per_dev = min(r["per_device_batch"], r["effective_batch"], max(1, len(train_ds)))
    accum = max(1, math.ceil(r["effective_batch"] / (per_dev * n_gpus)))
    gc = use_checkpointing(r, per_dev, longest, cuda)
    liger = bool(r.get("liger_kernel")) and cuda  # Liger's Triton layer kernels (RMSNorm, RoPE, SwiGLU); GPU only
    print(f"[train] {run.name}: {len(train_ds)} examples, longest {longest} tokens, micro-batch {per_dev} x "
          f"{accum} accumulation x {n_gpus} GPU(s); gradient checkpointing {'on' if gc else 'off'}; "
          f"Liger kernels {'on' if liger else 'off'}")

    transformers.set_seed(run.seed)
    # fp16 (T4): LoRA keeps the frozen base in fp16 and the adapters in fp32 (PEFT's default),
    # and the trainer's GradScaler scales the loss.  Full fine-tuning keeps fp32 master weights.
    dtype = torch.bfloat16 if bf16 else torch.float16 if (fp16 and not run.full_ft) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    if not run.full_ft:
        from peft import LoraConfig, PeftModel, get_peft_model

        if run.init_adapter:
            model = PeftModel.from_pretrained(model, resolve_path(run.init_adapter), is_trainable=True)
        else:
            lc = base["lora"]
            model = get_peft_model(
                model,
                LoraConfig(
                    r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                    target_modules=list(lc["target_modules"]), bias="none", task_type="CAUSAL_LM",
                ),
            )
        if gc:
            model.enable_input_require_grads()
    steps = max_steps or r.get("max_steps") or -1
    save_at = set(r.get("save_adapters_at") or [])
    ckpt_every = int(r.get("checkpoint_every") or 0)
    stop_state: dict = {}
    args = SFTConfig(
        output_dir=str(out / "trainer"),
        num_train_epochs=r["epochs"],
        max_steps=steps,
        learning_rate=r["learning_rate"],
        lr_scheduler_type=r["scheduler"],
        warmup_ratio=r["warmup_ratio"],
        per_device_train_batch_size=per_dev,
        per_device_eval_batch_size=per_dev,
        gradient_accumulation_steps=accum,
        adam_beta1=r["adam_beta1"],
        adam_beta2=r["adam_beta2"],
        weight_decay=r["weight_decay"],
        optim="adamw_torch",
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=gc,
        use_liger_kernel=liger,
        logging_steps=r["logging_steps"],
        save_strategy="steps" if ckpt_every else "no",
        save_steps=ckpt_every or 500,
        save_total_limit=1,
        eval_strategy="epoch" if eval_ds is not None else "no",
        report_to="none",
        seed=run.seed,
        data_seed=run.seed,
        max_length=r["max_length"],
        packing=False,
        padding_free=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        use_cpu=not cuda,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tok,
                         callbacks=_callbacks(save_at, out / "adapters", deadline, stop_state))
    t0 = time.time()
    resume = last_checkpoint(out / "trainer") if ckpt_every else None
    if resume:
        print(f"[train] resuming {run.name} from {resume}")
    result = trainer.train(resume_from_checkpoint=resume)
    if stop_state.get("stopped") is not None and trainer.state.global_step < trainer.state.max_steps:
        print(f"[train] {run.name}: deadline reached at step {trainer.state.global_step}; checkpoint kept")
        return None
    final_eval = trainer.evaluate() if eval_ds is not None else {}
    trainer.save_model(str(out / "model"))
    if not trainer.is_world_process_zero():
        return out
    tok.save_pretrained(str(out / "model"))
    meta = {
        "run": run.to_dict(),
        "name": run.name,
        "model_path": model_path,
        "recipe": r,
        "lora": None if run.full_ft else base["lora"],
        "per_device_batch": per_dev,
        "grad_accum": accum,
        "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
        "gradient_checkpointing": gc,
        "liger_kernel": liger,
        "longest_example": longest,
        "optimizer_steps": trainer.state.global_step,
        "resumed_from": resume,
        "saved_adapters": sorted(int(p.name[4:]) for p in (out / "adapters").glob("step*")),
        "n_gpus": n_gpus,
        "effective_batch": per_dev * accum * n_gpus,
        "data": stats,
        "train_ids_sha": _sha(kept_ids),
        "train_metrics": result.metrics,
        "final_eval": final_eval,
        "log_history": trainer.state.log_history,
        "seconds": time.time() - t0,
    }
    atomic_write_text(out / "run.json", json.dumps(meta, indent=2, default=str))  # run.json = "finished"
    shutil.rmtree(out / "trainer", ignore_errors=True)  # checkpoints are only for resuming
    return out


def _sha(ids: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]
