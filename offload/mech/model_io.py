"""Residual-stream access for HF decoder models (Qwen2, Llama, SmolLM2).

Layer ``L`` means the residual stream after ``L`` decoder blocks: ``L = 0`` is the
embedding output, ``L = n_layers`` the last block's output *before* the final
norm.  Capture and patching use the same forward hooks, so a captured vector
can be written back at the same layer exactly.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np


def _inner(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(m, "model", m)


def n_layers(model) -> int:
    return len(_inner(model).layers)


def layer_module(model, layer: int):
    inner = _inner(model)
    return inner.embed_tokens if layer == 0 else inner.layers[layer - 1]


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def capture(model, layers):
    """Record the residual stream (batch, seq, d) after each layer in ``layers``."""
    store: dict[int, object] = {}
    hooks = []
    for L in layers:
        def hook(module, inputs, output, L=L):
            store[L] = _hidden(output).detach()
        hooks.append(layer_module(model, L).register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()


@contextmanager
def patch(model, layer: int, position: int, vector):
    """Overwrite the residual stream at ``position`` after ``layer`` with ``vector``.

    Only the pass that covers ``position`` is changed (the prompt pass during
    generation), so later tokens see the patched state through the KV cache."""
    def hook(module, inputs, output):
        hs = _hidden(output)
        if hs.shape[1] <= position:
            return output
        hs = hs.clone()
        hs[:, position, :] = vector.to(device=hs.device, dtype=hs.dtype)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    h = layer_module(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def device_of(model):
    return next(model.parameters()).device


def residuals(model, input_ids: list[int], positions: list[int], layers=None):
    """Residual vectors at ``positions`` for every layer: float32 array (len(positions), n_layers + 1, d)."""
    import torch

    layers = list(range(n_layers(model) + 1)) if layers is None else list(layers)
    ids = torch.tensor([input_ids], device=device_of(model))
    with torch.no_grad(), capture(model, layers) as store:
        model(input_ids=ids)
    idx = torch.tensor(positions, device=ids.device)
    return np.stack([store[L][0].index_select(0, idx).float().cpu().numpy() for L in layers], axis=1)


def logits_at(model, input_ids: list[int], position: int):
    import torch

    ids = torch.tensor([input_ids[: position + 1]], device=device_of(model))
    with torch.no_grad():
        return model(input_ids=ids).logits[0, -1].float().cpu()


def lens_logits(model, vectors):
    """Logit lens: final norm + unembedding applied to residual vectors (..., d)."""
    import torch

    inner = _inner(model)
    head = model.get_output_embeddings()
    with torch.no_grad():
        v = torch.as_tensor(vectors, device=device_of(model), dtype=head.weight.dtype)
        return head(inner.norm(v)).float().cpu()


def logit_lens(model, vectors, targets) -> dict:
    """``vectors``: (n, L+1, d) residuals at lens positions; ``targets``: (n,) next-token ids.
    Returns per-layer mean log-probability and rank of the target, and top-1 accuracy."""
    import torch

    vectors = np.asarray(vectors)
    t = torch.as_tensor(np.asarray(targets))
    out = {"logprob": [], "rank": [], "top1": []}
    for L in range(vectors.shape[1]):
        lg = lens_logits(model, vectors[:, L])
        lp = torch.log_softmax(lg, -1)
        tl = lp.gather(1, t[:, None])[:, 0]
        rank = (lp > tl[:, None]).sum(1)
        out["logprob"].append(float(tl.mean()))
        out["rank"].append(float(rank.float().mean()))
        out["top1"].append(float((rank == 0).float().mean()))
    return out


def greedy_continue(model, tokenizer, input_ids: list[int], max_new_tokens: int = 12, patch_spec=None) -> str:
    """Greedy continuation, optionally with one residual patch ``(layer, position, vector)``."""
    import torch

    ids = torch.tensor([input_ids], device=device_of(model))
    kw = dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
              attention_mask=torch.ones_like(ids),
              pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    with torch.no_grad():
        if patch_spec is None:
            out = model.generate(input_ids=ids, **kw)
        else:
            with patch(model, *patch_spec):
                out = model.generate(input_ids=ids, **kw)
    return tokenizer.decode(out[0, len(input_ids):], skip_special_tokens=True, clean_up_tokenization_spaces=False)
