"""Generation backends.

* :class:`HFBackend` — plain ``transformers`` generation, one sequence at a
  time.  Runs on CPU (tests, smoke runs) or GPU.  Implements stop strings and
  the exact D4 ban.
* :class:`VLLMBackend` — vLLM for the real GPU runs (Linux only).  LoRA
  adapters are served with ``enable_lora``; prompts are passed as token ids
  built by :func:`offload.masking.encode_segments`.

Both return :class:`offload.runtime.engine.GenOutput` with the EOS token
removed from ``text`` and ``finish`` in {"stop", "eos", "length"}.
"""
from __future__ import annotations

from functools import lru_cache

from offload.runtime.engine import GenOutput, GenRequest

EOT_TOKENS = ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "</s>", "<end_of_turn>"]


def eos_token_ids(tokenizer) -> list[int]:
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    vocab = tokenizer.get_vocab()
    for t in EOT_TOKENS:
        if t in vocab:
            ids.add(vocab[t])
    return sorted(ids)


def _truncate_at_stop(text: str, stops: list[str]) -> tuple[str, str | None]:
    best = None
    for s in stops:
        i = text.find(s)
        if i >= 0 and (best is None or i + len(s) < best[0]):
            best = (i + len(s), s)
    if best is None:
        return text, None
    return text[: best[0]], best[1]


def tokenizer_source(model_path: str, adapter_path: str | None) -> str:
    """Where to load an adapter's tokenizer from.  Adapters saved during training
    (``<run>/adapters/stepN``) have no tokenizer files: use the finished run's (``<run>/model``),
    else the base model's (training never changes the tokenizer)."""
    from pathlib import Path

    if adapter_path:
        a = Path(adapter_path)
        for d in (a, a.parent.parent / "model"):
            if (d / "tokenizer_config.json").exists():
                return str(d)
    return model_path


class HFBackend:
    def __init__(self, model, tokenizer, device=None):
        import torch

        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.eos_ids = eos_token_ids(tokenizer)
        self.torch = torch
        self.model.eval()

    @classmethod
    def from_pretrained(cls, model_path: str, adapter_path: str | None = None, tokenizer_path: str | None = None,
                        device: str | None = None, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(tokenizer_path or tokenizer_source(model_path, adapter_path))
        from offload.hardware import auto_dtype_name

        torch_dtype = getattr(torch, auto_dtype_name(device) if dtype == "auto" else dtype)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch_dtype)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
        model.to(device)
        return cls(model, tok, device)

    @lru_cache(maxsize=8)
    def _banned(self, banned: tuple[str, ...]):
        from offload.runtime.logits import BannedStrings

        return BannedStrings(self.tokenizer, list(banned))

    def generate(self, reqs: list[GenRequest]) -> list[GenOutput]:
        return [self._one(r) for r in reqs]

    def _one(self, req: GenRequest) -> GenOutput:
        torch = self.torch
        from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

        from offload.runtime.logits import BannedStringsProcessor

        tok = self.tokenizer
        plen = len(req.prompt_ids)
        ids = torch.tensor([req.prompt_ids], device=self.device)
        stops = list(req.stop)

        class StopOnStrings(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                if not stops:
                    return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
                gen = input_ids[0, plen:].tolist()
                text = tok.decode(gen[-24:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                hit = any(s in text for s in stops)
                return torch.full((input_ids.shape[0],), hit, dtype=torch.bool, device=input_ids.device)

        procs = LogitsProcessorList()
        if req.banned_strings:
            procs.append(BannedStringsProcessor(self._banned(tuple(req.banned_strings)), plen))
        kw = dict(
            max_new_tokens=req.max_new_tokens,
            eos_token_id=self.eos_ids,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else self.eos_ids[0],
            logits_processor=procs,
            stopping_criteria=StoppingCriteriaList([StopOnStrings()]),
            repetition_penalty=1.0,  # Qwen's generation_config sets 1.1; vLLM runs do not apply it
        )
        if req.temperature and req.temperature > 0:
            kw.update(do_sample=True, temperature=req.temperature, top_p=req.top_p, top_k=0)
            if req.seed is not None:
                torch.manual_seed(req.seed)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
        new = out[0, plen:].tolist()
        finish = "length"
        if new and new[-1] in self.eos_ids:
            new = new[:-1]
            finish = "eos"
        text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        text2, stop = _truncate_at_stop(text, stops)
        if stop is not None:
            return GenOutput(text2, new, "stop", stop)
        if finish == "length" and len(new) < req.max_new_tokens:
            finish = "eos"  # stopped for another reason (should not happen)
        return GenOutput(text, new, finish, None)


class VLLMBackend:
    """vLLM backend (GPU, Linux).  Not importable on Windows; tested on the GPU box."""

    def __init__(self, model_path: str, adapter_path: str | None = None, tokenizer_path: str | None = None,
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.85, seed: int = 0,
                 dtype: str = "auto", max_lora_rank: int = 16, enable_prefix_caching: bool = True,
                 tensor_parallel_size: int = 1, enforce_eager: bool = False):
        """``dtype="auto"``: bfloat16 where the GPU supports it, float16 otherwise (T4).  On a T4,
        vLLM's V1 engine has no FlashAttention and falls back to its Triton attention backend."""
        from transformers import AutoTokenizer
        from vllm import LLM

        from offload.hardware import auto_dtype_name

        if dtype == "auto":
            dtype = auto_dtype_name("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or tokenizer_source(model_path, adapter_path))
        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path or model_path,
            enable_lora=adapter_path is not None,
            max_lora_rank=max_lora_rank,
            dtype=dtype,
            seed=seed,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            tensor_parallel_size=tensor_parallel_size,
            enforce_eager=enforce_eager,
        )
        self.lora = None
        if adapter_path:
            from vllm.lora.request import LoRARequest

            self.lora = LoRARequest("adapter", 1, adapter_path)
        self.eos_ids = eos_token_ids(self.tokenizer)
        self._bias_cache: dict[tuple, dict[int, float]] = {}

    def _logit_bias(self, banned: tuple[str, ...]) -> dict[int, float]:
        if banned not in self._bias_cache:
            from offload.runtime.logits import tokens_containing

            self._bias_cache[banned] = {i: -100.0 for i in tokens_containing(self.tokenizer, list(banned))}
        return self._bias_cache[banned]

    def generate(self, reqs: list[GenRequest]) -> list[GenOutput]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        params = []
        for r in reqs:
            kw = dict(
                n=1,
                temperature=r.temperature,
                top_p=r.top_p if r.temperature > 0 else 1.0,
                max_tokens=r.max_new_tokens,
                stop=r.stop or None,
                include_stop_str_in_output=True,
                stop_token_ids=self.eos_ids,
                seed=r.seed,
                skip_special_tokens=True,
            )
            if r.banned_strings:
                kw["bad_words"] = list(r.banned_strings)
                bias = self._logit_bias(tuple(r.banned_strings))
                if bias:
                    kw["logit_bias"] = bias
            params.append(SamplingParams(**kw))
        prompts = [TokensPrompt(prompt_token_ids=r.prompt_ids) for r in reqs]
        outs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            if c.finish_reason == "length":
                fin, stop = "length", None
            elif isinstance(c.stop_reason, str):
                fin, stop = "stop", c.stop_reason
            else:
                fin, stop = "eos", None
            text = c.text
            if stop is not None:
                text, _ = _truncate_at_stop(text, [stop])
            ids = [t for t in c.token_ids if t not in self.eos_ids]
            res.append(GenOutput(text, ids, fin, stop))
        return res


def load_backend(kind: str, model_path: str, adapter_path: str | None = None, **kw):
    if kind == "hf":
        return HFBackend.from_pretrained(model_path, adapter_path, **kw)
    if kind == "vllm":
        return VLLMBackend(model_path, adapter_path, **kw)
    raise ValueError(kind)


def merge_adapter(model_path: str, adapter_path: str, out_dir: str, dtype: str = "auto") -> str:
    """Merge a LoRA adapter into its base and save the result (with the tokenizer), e.g. for vLLM
    on GPUs where its LoRA kernels are unavailable.  The HF backend merges the same way."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from offload.hardware import auto_dtype_name

    if dtype == "auto":
        dtype = auto_dtype_name("cuda")
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype))
    model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(tokenizer_source(model_path, adapter_path)).save_pretrained(out_dir)
    return out_dir
