"""Create a tiny random-init Qwen2 model with the real Qwen2.5 tokenizer, for CPU tests
and the smoke script.  ``python3 -I -X utf8 scripts/make_tiny_model.py``"""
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


def make_tiny(tokenizer_dir: str, out_dir: str, seed: int = 0, hidden: int = 64, layers: int = 2) -> str:
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = Qwen2ForCausalLM(cfg)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizers" / "qwen2.5"))
    ap.add_argument("--out", default=str(ROOT / "data" / "models" / "tiny-qwen2.5"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print(make_tiny(args.tokenizer, args.out, args.seed))


if __name__ == "__main__":
    main()
