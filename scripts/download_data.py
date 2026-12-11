"""Download the raw datasets and the (small) tokenizer files.

Each download goes into its own directory under ``data/raw`` or
``data/tokenizers``.  Run with ``python3 -I -X utf8 scripts/download_data.py``.

Nothing here downloads model weights; models are fetched by the training and
evaluation scripts on the GPU machine.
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

from huggingface_hub import snapshot_download  # noqa: E402

DATASETS = {
    # name: (repo_id, allow_patterns)
    "gsm8k": ("openai/gsm8k", ["main/*", "README.md"]),
    "gsm_hard": ("reasoning-machines/gsm-hard", None),
    "math500": ("HuggingFaceH4/MATH-500", None),
}

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
]

TOKENIZERS = {
    "qwen2.5": "Qwen/Qwen2.5-1.5B-Instruct",
    # meta-llama/Llama-3.2-1B-Instruct is gated; this mirror has identical tokenizer files.
    "llama3.2": "unsloth/Llama-3.2-1B-Instruct",
    "smollm2": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="*", default=["datasets", "tokenizers"])
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()
    out = Path(args.out)
    if "datasets" in args.what:
        for name, (repo, patterns) in DATASETS.items():
            dest = out / "raw" / name
            print(f"[download] {repo} -> {dest}")
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest), allow_patterns=patterns)
    if "tokenizers" in args.what:
        for name, repo in TOKENIZERS.items():
            dest = out / "tokenizers" / name
            print(f"[download] {repo} (tokenizer files only) -> {dest}")
            snapshot_download(repo_id=repo, local_dir=str(dest), allow_patterns=TOKENIZER_FILES)


if __name__ == "__main__":
    main()
