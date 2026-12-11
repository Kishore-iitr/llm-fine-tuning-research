"""Cache residual streams at the calculation positions of gold traces.

A cache is a directory with ``residuals.npz`` (one array per position kind,
shape (n_steps, n_layers + 1, d), float16, plus a ``valid_<kind>`` mask),
``meta.jsonl`` (one :class:`StepPos` per row) and ``info.json``.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

from offload.data.io import read_jsonl, write_json, write_jsonl
from offload.mech.model_io import n_layers, residuals
from offload.mech.positions import step_positions
from offload.prompts import TOOL_PROMPT

KINDS = ("read", "operand0", "operand1", "lens", "after")
PLACES = {"units": 0, "tens": 1, "hundreds": 2}


def _kind_positions(s) -> dict[str, int | None]:
    return {
        "read": s.read,
        "operand0": s.operands[0] if s.operands else None,
        "operand1": s.operands[-1] if len(s.operands) > 1 else None,
        "lens": s.lens,
        "after": s.after,
    }


def build_cache(model, tokenizer, problems: list[dict], fmt: str, layers=None, kinds=KINDS,
                system: str = TOOL_PROMPT, groups: dict | None = None, extras: dict | None = None,
                dtype=np.float16) -> dict:
    """``groups``/``extras``: optional per-problem CV group and extra metadata (minimal pairs)."""
    layers = list(range(n_layers(model) + 1)) if layers is None else list(layers)
    meta, arrays, valid = [], {k: [] for k in kinds}, {k: [] for k in kinds}
    for p in problems:
        if not p.get("segments"):
            continue
        ids, steps = step_positions(tokenizer, p, fmt, system, group=(groups or {}).get(p["id"]))
        if not steps:
            continue
        kp = [_kind_positions(s) for s in steps]
        pos = sorted({v for d in kp for k, v in d.items() if k in kinds and v is not None})
        R = residuals(model, ids, pos, layers)
        index = {q: i for i, q in enumerate(pos)}
        for s, d in zip(steps, kp):
            for k in kinds:
                if d[k] is None:
                    arrays[k].append(np.zeros(R.shape[1:], dtype=dtype))
                    valid[k].append(False)
                else:
                    arrays[k].append(R[index[d[k]]].astype(dtype))
                    valid[k].append(True)
            s.extra = dict((extras or {}).get(p["id"], {}))
            meta.append(s.to_dict())
    return {
        "meta": meta,
        "layers": layers,
        "fmt": fmt,
        "H": {k: np.stack(v) if v else np.zeros((0, len(layers), 0), dtype) for k, v in arrays.items()},
        "valid": {k: np.array(v, dtype=bool) for k, v in valid.items()},
    }


def save_cache(cache: dict, out_dir, info: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "residuals.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **cache["H"], **{f"valid_{k}": v for k, v in cache["valid"].items()})
    os.replace(tmp, out / "residuals.npz")
    write_jsonl(out / "meta.jsonl", cache["meta"])
    # info.json last: its presence means the cache is complete (mech.py --skip-existing)
    write_json(out / "info.json", {"layers": cache["layers"], "fmt": cache["fmt"], **(info or {})})
    return out


def load_cache(path) -> dict:
    p = Path(path)
    z = np.load(p / "residuals.npz")
    info = json.loads((p / "info.json").read_text(encoding="utf-8"))
    kinds = [k for k in z.files if not k.startswith("valid_")]
    return {"meta": read_jsonl(p / "meta.jsonl"), "layers": info["layers"], "fmt": info["fmt"], "info": info,
            "H": {k: z[k] for k in kinds}, "valid": {k: z[f"valid_{k}"] for k in kinds}}


def int_value(text: str) -> int | None:
    try:
        f = Fraction(text.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None
    return int(f) if f.denominator == 1 else None


def digit_labels(values: list[str], place: int) -> tuple[np.ndarray, np.ndarray]:
    """Digit at ``place`` (0 = units) of |value|; valid only for integers that have that place."""
    d = np.zeros(len(values), dtype=int)
    ok = np.zeros(len(values), dtype=bool)
    for i, v in enumerate(values):
        n = int_value(v)
        if n is None:
            continue
        n = abs(n)
        if place == 0 or n >= 10 ** place:
            d[i] = (n // 10 ** place) % 10
            ok[i] = True
    return d, ok


def flatten_pairs(pairs: list[dict]) -> tuple[list[dict], dict, dict]:
    """Minimal-pair records -> (problems, groups, extras) for :func:`build_cache`."""
    problems, groups, extras = [], {}, {}
    for r in pairs:
        for j, p in enumerate(r["problems"]):
            problems.append(p)
            groups[p["id"]] = r["id"]
            extras[p["id"]] = {"target_step": r["target_step"], "pair": r["id"], "member": j, "op": r["ops"][j]}
    return problems, groups, extras
