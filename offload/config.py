"""Run configuration.  A run is (model, condition, dataset, seed) plus options.

``configs/base.yaml`` holds the shared recipe; ``configs/models/*.yaml`` the
model paths; run lists (``configs/runs/*.yaml``) name runs by those four keys.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_base(path=None) -> dict:
    return load_yaml(path or CONFIG_DIR / "base.yaml")


def load_model(name: str) -> dict:
    p = CONFIG_DIR / "models" / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"no model config {p}")
    m = load_yaml(p)
    m.setdefault("name", name)
    return m


@dataclass
class RunConfig:
    model: str
    condition: str  # A, B, Bp, C, M-1, M-5, M-25, M-50, nA, nB, nBp, recovery
    dataset: str  # gsm8k | arithchain
    seed: int = 0
    full_ft: bool = False
    recovery_n: int | None = None
    init_adapter: str | None = None  # recovery runs continue from this (trained B) adapter
    require_programs: bool = False  # restrict every condition to problems that have a valid C program
    overrides: dict = field(default_factory=dict)  # training-recipe overrides

    @property
    def name(self) -> str:
        parts = [self.model, self.dataset, self.condition, f"s{self.seed}"]
        if self.full_ft:
            parts.append("full")
        if self.recovery_n:
            parts.append(f"rec{self.recovery_n}")
        return "__".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def recipe(base: dict, run: RunConfig) -> dict:
    """The training recipe for a run: base, then the ``recovery`` block for recovery runs
    (fixed batch and step count), then the run's own overrides."""
    r = copy.deepcopy(base["training"])
    if run.condition == "recovery":
        r = deep_update(r, base.get("recovery") or {})
    r = deep_update(r, run.overrides)
    if run.condition == "C" and r.get("max_length_program"):
        r["max_length"] = r["max_length_program"]
    r["learning_rate"] = r["lr_full"] if run.full_ft else r["lr_lora"]
    return r


def capped(limit: int | None, cap: int | None) -> int | None:
    """The smaller of two optional limits (None: no limit)."""
    vals = [x for x in (limit, cap) if x]
    return min(vals) if vals else None


def train_size(base: dict, dataset: str, limit: int | None = None) -> int | None:
    """Training problems for ``dataset``: ``base.train_size`` (absent: all), further capped by
    ``limit`` (smoke runs).  The first N ids in sorted (= generation) order."""
    return capped(limit, (base.get("train_size") or {}).get(dataset))


def load_runs(path) -> list[RunConfig]:
    """A run list: ``defaults`` merged into each entry of ``runs``; ``grid`` expands products."""
    spec = load_yaml(path)
    defaults = spec.get("defaults", {})
    runs = []
    for entry in spec.get("runs", []):
        runs.append(RunConfig(**deep_update(defaults, entry)))
    for g in spec.get("grid", []):
        g = deep_update(defaults, g)
        models = g.pop("models", [g.pop("model", None)])
        conds = g.pop("conditions", [g.pop("condition", None)])
        dsets = g.pop("datasets", [g.pop("dataset", None)])
        seeds = g.pop("seeds", [g.pop("seed", 0)])
        recs = g.pop("recovery_ns", [g.pop("recovery_n", None)])
        for m in models:
            for d in dsets:
                for c in conds:
                    for rn in recs:
                        for s in seeds:
                            runs.append(RunConfig(model=m, condition=c, dataset=d, seed=s, recovery_n=rn, **g))
    for r in runs:  # "runs/{model}__{dataset}__B__s{seed}/model" -> the matching B adapter
        if r.init_adapter and "{" in r.init_adapter:
            r.init_adapter = r.init_adapter.format(model=r.model, dataset=r.dataset, seed=r.seed)
    return runs


def shard(runs: list, spec: str | None) -> list:
    """``"i/n"``: every n-th run starting at i (one worker per GPU)."""
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec}")
    return runs[i::n]
