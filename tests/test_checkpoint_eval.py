"""Evaluating an adapter saved mid-training (recovery runs' adapters/stepN: no tokenizer files)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_a_step_adapter_is_trained_merged_and_evaluated(tmp_path, data_dir):
    if not (ROOT / "data" / "models" / "tiny-qwen2.5").exists():
        pytest.skip("tiny model missing")
    from evaluate import target_for_run

    from offload.config import CONFIG_DIR, RunConfig, deep_update, load_base, load_yaml
    from offload.eval.backends import HFBackend, merge_adapter, tokenizer_source
    from offload.eval.run import evaluate
    from offload.runtime.engine import Limits
    from offload.train import train

    base = deep_update(load_base(), load_yaml(CONFIG_DIR / "smoke.yaml"))
    base = deep_update(base, {"training": {"save_adapters_at": [1]}})
    d = train(RunConfig(model="tiny", condition="A", dataset="gsm8k"), base, tmp_path, max_steps=1, limit=4, device="cpu")
    cond, model_path, adapter, out, _ = target_for_run(d, "step1")
    assert not (Path(adapter) / "tokenizer_config.json").exists()  # this broke all 24 evaluations
    assert tokenizer_source(model_path, adapter) == str(d / "model")
    merged = merge_adapter(model_path, adapter, str(tmp_path / "merged"), "float32")
    be = HFBackend.from_pretrained(merged, device="cpu")
    s = evaluate(be, out, data_dir, condition=cond, test_sets=["gsm8k"], deployments=["D2", "D3", "D4"], limit=1,
                 teacher_forced=(), limits=Limits(16, 6))
    assert out.name == "eval_step1" and json.loads((out / "summary.json").read_text())["test_sets"] == s["test_sets"]
    shutil.rmtree(d / "model")  # without the finished run's folder: the base model's tokenizer
    assert tokenizer_source(model_path, adapter) == model_path
