from __future__ import annotations

import site
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.flags.no_user_site:
    site.addsitedir(site.getusersitepackages())

DATA = ROOT / "data"
TOKENIZERS = {
    "qwen2.5": DATA / "tokenizers" / "qwen2.5",
    "llama3.2": DATA / "tokenizers" / "llama3.2",
    "smollm2": DATA / "tokenizers" / "smollm2",
}
TINY = DATA / "models" / "tiny-qwen2.5"


def _need(path: Path, what: str):
    if not path.exists():
        pytest.skip(f"{what} missing: run scripts/download_data.py / build_data.py / make_tiny_model.py")


@pytest.fixture(scope="session")
def tokenizers():
    from transformers import AutoTokenizer

    out = {}
    for name, p in TOKENIZERS.items():
        _need(p, f"tokenizer {name}")
        out[name] = AutoTokenizer.from_pretrained(str(p))
    return out


@pytest.fixture(scope="session")
def qwen_tok(tokenizers):
    return tokenizers["qwen2.5"]


@pytest.fixture(scope="session")
def tiny_backend():
    _need(TINY, "tiny model")
    from offload.eval.backends import HFBackend

    return HFBackend.from_pretrained(str(TINY), device="cpu", dtype="float32")


@pytest.fixture(scope="session")
def data_dir():
    _need(DATA / "processed" / "gsm8k" / "pool.jsonl", "processed data")
    return DATA


@pytest.fixture(scope="session")
def gsm8k_raw():
    p = DATA / "raw" / "gsm8k"
    _need(p / "main", "raw GSM8K")
    from offload.data.gsm8k import load_gsm8k

    return load_gsm8k(p, "train")
