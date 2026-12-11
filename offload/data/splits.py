"""Held-out splits, mixtures (M-x%) and recovery sets.

Everything here is deterministic given a seed and the problem ids, so every
condition sees the same problems.
"""
from __future__ import annotations

import hashlib
import random


def stable_hash(*parts) -> int:
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:16], 16)


def split_holdout(ids: list[str], n_recovery: int = 1024, n_val: int = 500, seed: int = 0) -> dict[str, list[str]]:
    """Shuffle ids deterministically; first ``n_recovery`` -> recovery, next ``n_val`` -> val, rest -> train."""
    order = sorted(ids, key=lambda i: stable_hash("split", seed, i))
    if len(order) < n_recovery + n_val + 1:
        raise ValueError(f"only {len(order)} problems; cannot hold out {n_recovery}+{n_val}")
    return {
        "recovery": sorted(order[:n_recovery]),
        "val": sorted(order[n_recovery : n_recovery + n_val]),
        "train": sorted(order[n_recovery + n_val :]),
    }


def mixture_formats(ids: list[str], pct: float, seed: int = 0) -> dict[str, str]:
    """M-x%: exactly round(pct% of n) problems in A format, the rest in B; chosen per problem."""
    n_a = round(len(ids) * pct / 100.0)
    order = sorted(ids, key=lambda i: stable_hash("mix", seed, i))
    a_set = set(order[:n_a])
    return {i: ("A" if i in a_set else "B") for i in ids}


def recovery_subset(recovery_ids: list[str], n: int, seed: int = 0) -> list[str]:
    """Nested recovery sets: the 16-example set is inside the 64-example set, and so on."""
    if n > len(recovery_ids):
        raise ValueError(f"asked for {n} recovery problems, only {len(recovery_ids)} held out")
    order = sorted(recovery_ids, key=lambda i: stable_hash("recovery", seed, i))
    return order[:n]


def fixed_subset(ids: list[str], n: int, seed: int = 0, tag: str = "subset") -> list[str]:
    """A fixed subset (e.g. the 500-problem pass@k subset of a test set)."""
    if n >= len(ids):
        return list(ids)
    rng = random.Random(stable_hash(tag, seed))
    return sorted(rng.sample(list(ids), n))
