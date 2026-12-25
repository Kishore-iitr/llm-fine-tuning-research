"""The trainer sees exactly our labels (masks survive TRL's collator)."""
from __future__ import annotations

import pytest

from offload.masking import IGNORE


@pytest.mark.parametrize("cond", ["B", "Bp"])
def test_trainer_batches_carry_our_labels(qwen_tok, data_dir, tiny_backend, cond, tmp_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer

    from offload.data.build import training_examples
    from offload.train import build_dataset

    ex = training_examples("gsm8k", cond, data_dir, limit=6)
    ds, ids, stats = build_dataset(qwen_tok, ex, 1024)
    assert stats["runtime_tokens"] > stats["value_tokens"] > 0
    if cond == "B":  # only the values are masked; the <result> tags are trained
        assert stats["loss_tokens"] == stats["assistant_tokens"] - stats["value_tokens"]
    else:
        assert stats["loss_tokens"] == stats["assistant_tokens"]
    model = get_peft_model(
        tiny_backend.model.__class__.from_pretrained(str(tiny_backend.model.name_or_path)),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    args = SFTConfig(output_dir=str(tmp_path), per_device_train_batch_size=3, max_steps=1, report_to="none",
                     dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False, packing=False,
                     max_length=1024, use_cpu=True, save_strategy="no", seed=0, data_seed=0)
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=qwen_tok)
    want = {tuple(r["input_ids"]): r["labels"] for r in ds}
    seen = 0
    for batch in trainer.get_train_dataloader():
        for inp, lab, att in zip(batch["input_ids"], batch["labels"], batch["attention_mask"]):
            n = int(att.sum())
            key = tuple(inp[:n].tolist())
            assert key in want
            assert lab[:n].tolist() == want[key]
            assert all(x == IGNORE for x in lab[n:].tolist())
            seen += 1
    assert seen == len(ds)
    # one optimisation step runs and gives a finite loss
    out = trainer.train()
    assert torch.isfinite(torch.tensor(out.training_loss))


def test_recovery_recipe_is_fixed_steps():
    from offload.config import RunConfig, load_base, recipe

    base = load_base()
    rec = recipe(base, RunConfig(model="qwen2.5-1.5b", condition="recovery", dataset="gsm8k", recovery_n=16))
    assert rec["effective_batch"] == 16 and rec["max_steps"] == 192 and rec["save_adapters_at"] == [48, 96, 192]
    b = recipe(base, RunConfig(model="qwen2.5-1.5b", condition="B", dataset="gsm8k"))
    assert b["effective_batch"] == 64 and b["max_steps"] is None and not b.get("save_adapters_at")
    # 192 x 16 = 3 epochs at n = 1024
    assert rec["max_steps"] * rec["effective_batch"] == 3 * 1024


def test_recovery_saves_adapters_and_resumes_after_deadline(data_dir, tiny_backend, tmp_path):
    import json
    import time

    from offload.config import RunConfig, deep_update, load_base
    from offload.train import last_checkpoint, train

    base = deep_update(load_base(), {
        "training": {"per_device_batch": 2, "eval_each_epoch": False, "logging_steps": 1, "checkpoint_every": 2,
                     "gradient_checkpointing": False},
        "recovery": {"effective_batch": 4, "max_steps": 4, "save_adapters_at": [2, 4]},
    })
    run = RunConfig(model="tiny", condition="recovery", dataset="gsm8k", seed=0, recovery_n=16)
    out = tmp_path / run.name
    # a deadline already in the past: stop after the first step, checkpoint kept, no run.json
    assert train(run, base, tmp_path, device="cpu", deadline=time.time() - 1) is None
    assert not (out / "run.json").exists()
    assert last_checkpoint(out / "trainer").endswith("checkpoint-1")
    # rerun: resumes and finishes the fixed 4 steps, saving the adapter at steps 2 and 4
    assert train(run, base, tmp_path, device="cpu") == out
    meta = json.loads((out / "run.json").read_text())
    assert meta["optimizer_steps"] == 4 and meta["resumed_from"].endswith("checkpoint-1")
    assert meta["effective_batch"] == 4 and meta["saved_adapters"] == [2, 4]
    assert (out / "adapters" / "step2" / "adapter_config.json").exists()
    assert not (out / "trainer").exists()  # checkpoints removed once the run is done


def test_t4_checkpointing_is_auto_and_off_for_calculator_runs():
    from offload.config import CONFIG_DIR, RunConfig, deep_update, load_base, load_yaml, recipe
    from offload.train import use_checkpointing

    base = deep_update(load_base(), load_yaml(CONFIG_DIR / "kaggle_t4.yaml"))
    t4 = recipe(base, RunConfig(model="qwen2.5-1.5b", condition="B", dataset="gsm8k"))
    assert t4["gradient_checkpointing"] == "auto" and t4["liger_kernel"] is True and t4["fp16"] is True
    # examples longer than max_length are dropped, so a calculator-format micro-batch never exceeds the budget
    assert t4["per_device_batch"] * t4["max_length"] <= t4["checkpointing_above_tokens"]
    assert not use_checkpointing(t4, t4["per_device_batch"], t4["max_length"], cuda=True)
    # a condition-C run with a long program turns it on
    c = recipe(base, RunConfig(model="qwen2.5-1.5b", condition="C", dataset="gsm8k"))
    assert use_checkpointing(c, c["per_device_batch"], c["max_length"], cuda=True)
    assert not use_checkpointing(c, c["per_device_batch"], 900, cuda=True)
    assert not use_checkpointing(t4, 2, 4096, cuda=False)  # never on CPU
    plain = load_base()["training"]  # other GPUs: unchanged (always on, no Liger)
    assert use_checkpointing(plain, 8, 10, cuda=True) and not plain.get("liger_kernel")


def test_arithchain_train_size_is_the_same_fair_half_for_every_condition(data_dir):
    from collections import Counter

    from offload.config import capped, load_base, train_size
    from offload.data.build import load_pool, training_examples

    base = load_base()
    assert train_size(base, "arithchain") == 5000 and train_size(base, "gsm8k") is None
    assert train_size(base, "arithchain", 64) == 64 and train_size(base, "gsm8k", 64) == 64
    assert capped(None, None) is None and capped(7, None) == 7
    n = train_size(base, "arithchain")
    ids = {c: [e["id"] for e in training_examples("arithchain", c, data_dir, limit=n)] for c in ("A", "B", "Bp", "C")}
    assert all(len(v) == n for v in ids.values())
    assert ids["A"] == ids["B"] == ids["Bp"] == ids["C"]
    everything = [e["id"] for e in training_examples("arithchain", "A", data_dir)]
    assert len(everything) == 10_000 and ids["A"] == everything[:n]
    # generation is independent in id order, so the first half spreads like the whole set
    pool = load_pool("arithchain", data_dir)
    for key in ("digits", "n_steps"):
        half = Counter(pool[i][key] for i in ids["A"])
        full = Counter(pool[i][key] for i in everything)
        for v in full:
            assert abs(half[v] / n - full[v] / len(everything)) < 0.02, (key, v)


def test_gpu_recipe_is_fp16_everywhere_with_the_same_effective_batch():
    """Kaggle T4s, a Colab T4 and Colab L4/A100s must train the same recipe (only the micro-batch differs)."""
    from offload.config import deep_update, load_base, load_yaml
    from offload.hardware import gpu_recipe

    seen = set()
    for mib in (15360, 23034, 40960, 81920):
        cfg = load_base()
        for f in gpu_recipe([{"memory_mib": mib, "compute_cap": 8.0}]):
            cfg = deep_update(cfg, load_yaml(f))
        t = cfg["training"]
        assert (t["fp16"], t["bf16"], t["effective_batch"]) == (True, False, 64)
        assert 64 % t["per_device_batch"] == 0
        seen.add(t["per_device_batch"])
    assert seen == {2, 4, 8}


def test_parts_split_a_job_across_sessions_without_overlap():
    from offload.config import load_runs, part, run_cost, split_parts

    for name in ("pilot", "core", "extras", "family2", "scale", "lookup", "mask_check"):
        runs = load_runs(f"configs/runs/{name}.yaml")
        for n in (1, 2, 3):
            ps = split_parts(runs, n)
            got = [r.name for p in ps for r in p]
            assert sorted(got) == sorted(r.name for r in runs) and len(set(got)) == len(runs)
            costs = [sum(map(run_cost, p)) for p in ps]
            assert max(costs) - min(costs) <= 2.0
            for p in ps:  # a recovery run sits with the B run it starts from, after it
                names = [r.name for r in p]
                for r in p:
                    if r.init_adapter:
                        parent = r.init_adapter.split("/")[1]
                        assert parent in names and names.index(parent) < names.index(r.name)
        assert [r.name for r in part(runs, "2/2")] == [r.name for r in split_parts(runs, 2)[1]]
        assert part(runs, None) == runs


def test_run_lists_use_the_corrected_mask_where_nothing_was_trained_yet():
    from offload.config import load_model, load_runs

    conds = {n: sorted({r.condition for r in load_runs(f"configs/runs/{n}.yaml")})
             for n in ("core", "family2", "scale", "lookup", "mask_check")}
    assert conds["core"] == ["A", "B", "Bp", "C", "recovery"]  # finished runs keep their name and mask
    assert conds["family2"] == conds["scale"] == conds["lookup"] == ["A", "Bp", "Bw"]
    assert conds["mask_check"] == ["Bw"] and len(load_runs("configs/runs/mask_check.yaml")) == 3
    main = {r.name for r in load_runs("configs/runs/main.yaml")}
    for n in ("pilot", "core", "extras", "family2", "mask_check"):
        assert {r.name for r in load_runs(f"configs/runs/{n}.yaml")} <= main, n
    assert load_model("llama3.2-1b")["path"] == "unsloth/Llama-3.2-1B-Instruct"  # not gated


def test_job_runner_passes_the_part_and_reruns_deferred_recovery(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    sys.modules.pop("kaggle_job", None)
    import kaggle_job

    import offload.hardware

    calls = []

    def fake_run(cmd, env=None, stdout=None, stderr=None, check=False):
        calls.append(cmd)
        if stdout is not None and "train.py" in cmd[4] and sum("train.py" in c[4] for c in calls) <= 2:
            stdout.write("[deferred] 1 recovery runs wait for their B adapters\n")
            stdout.flush()
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(kaggle_job.subprocess, "run", fake_run)
    monkeypatch.setattr(offload.hardware, "nvidia_gpus",
                        lambda: [{"index": str(i), "name": "Tesla T4", "memory_mib": 15360, "compute_cap": 7.5}
                                 for i in range(2)])
    monkeypatch.setattr("sys.argv", ["kaggle_job.py", "--runs", "configs/runs/core.yaml", "--out",
                                     str(tmp_path / "runs"), "--part", "2/2", "--base-model", "qwen2.5-1.5b"])
    kaggle_job.main()
    work = [c for c in calls if "train.py" in c[4] or "evaluate.py" in c[4]]
    assert work and all(c[c.index("--part") + 1] == "2/2" for c in work)
    assert not any("--model" in c for c in work)                       # base models: part 1 only
    assert sum("train.py" in c[4] for c in work) == 4                   # 2 workers x 2 rounds
    assert all(c[c.index("--dtype") + 1] == "float16" for c in work if "evaluate.py" in c[4])
    assert (tmp_path / "logs" / "core_part2of2" / "worker1.log").exists()
