"""D4 (format blocked): ban the strings that open a tool call while decoding.

:class:`BannedStrings` is exact at the text level: a token is banned when
appending it would make the generated text contain a banned string (for
example ``<calc``), whether the string lies inside the token or starts in the
text already generated and is completed by the token.  It is used by the
HF-transformers backend.

For vLLM, :func:`vllm_bad_words` returns the token-sequence form vLLM's
``SamplingParams.bad_words`` understands, and :func:`tokens_containing`
the single tokens that contain a banned string (banned with ``logit_bias``).
The evaluation counts any output that still contains a banned string as a
*leak* and reports the leak rate, so an imperfect ban cannot pass silently.
"""
from __future__ import annotations

import torch


class BannedStrings:
    def __init__(self, tokenizer, banned: list[str]):
        self.tokenizer = tokenizer
        self.banned = [b for b in banned if b]
        vocab_size = len(tokenizer)
        texts = [tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False) for i in range(vocab_size)]
        self.texts = texts
        self.always: set[int] = set()
        # starts[b][j] = ids whose text starts with b[j:]  (completes a ban begun in the tail)
        self.starts: dict[str, dict[int, list[int]]] = {}
        for b in self.banned:
            self.always |= {i for i, t in enumerate(texts) if b in t}
            self.starts[b] = {}
            for j in range(1, len(b)):
                suf = b[j:]
                self.starts[b][j] = [i for i, t in enumerate(texts) if t.startswith(suf)]
        self.vocab_size = vocab_size

    def banned_ids(self, generated_text: str) -> set[int]:
        ids = set(self.always)
        for b in self.banned:
            for j in range(1, len(b)):
                if generated_text.endswith(b[:j]):
                    ids.update(self.starts[b][j])
        return ids

    def contains_banned(self, text: str) -> bool:
        return any(b in text for b in self.banned)


class BannedStringsProcessor:
    """``transformers`` LogitsProcessor for a single sequence (batch size 1)."""

    def __init__(self, banned: BannedStrings, prompt_len: int, prefix_text: str = ""):
        self.banned = banned
        self.prompt_len = prompt_len
        self.prefix_text = prefix_text  # assistant text generated in earlier rounds

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen = input_ids[0, self.prompt_len :].tolist()
        tail = self.prefix_text + self.banned.tokenizer.decode(gen, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        ids = [i for i in self.banned.banned_ids(tail[-64:]) if i < scores.shape[-1]]
        if ids:
            scores[:, ids] = float("-inf")
        return scores


def tokens_containing(tokenizer, banned: list[str]) -> list[int]:
    out = []
    for i in range(len(tokenizer)):
        t = tokenizer.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if any(b in t for b in banned):
            out.append(i)
    return out


def vllm_bad_words(banned: list[str]) -> list[str]:
    """vLLM bans the last token of each word's tokenisation (with and without a
    leading space) when the preceding tokens match; e.g. ``<calc`` bans ``calc``
    after ``<`` or `` <``."""
    return list(banned)
