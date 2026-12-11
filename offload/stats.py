"""Statistics (spec section 6).

* McNemar's test for paired greedy accuracy (exact binomial when discordant
  pairs are few, chi-square with continuity correction otherwise).
* Paired bootstrap over problems (10,000 resamples, 95% percentile interval)
  for differences in any per-problem score (accuracy, pass@k, rates).
* Mean over seeds with the seed range.
* Holm's step-down correction over the planned comparisons.
* A difference *counts* only if it exceeds the seed range and its interval
  excludes zero (:func:`difference_counts`).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats as sps

# The four planned condition pairs; offload.analysis adds the base model against every adapter
# (and the native-format analogues) to the same Holm family.
PLANNED_COMPARISONS = [("A", "B"), ("B", "Bp"), ("A", "Bp"), ("B", "C")]


def mcnemar(a: Sequence[bool], b: Sequence[bool], exact_below: int = 25) -> dict:
    """Paired test of two models on the same problems.  ``a[i]``/``b[i]``: problem i correct."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same length")
    n01 = int(np.sum(~a & b))  # a wrong, b right
    n10 = int(np.sum(a & ~b))
    nd = n01 + n10
    if nd == 0:
        p = 1.0
        method = "none"
        stat = 0.0
    elif nd < exact_below:
        p = float(min(1.0, 2 * sps.binom.cdf(min(n01, n10), nd, 0.5)))
        method = "exact"
        stat = float(min(n01, n10))
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / nd
        p = float(sps.chi2.sf(stat, 1))
        method = "chi2_cc"
    return {"n01": n01, "n10": n10, "statistic": stat, "p": p, "method": method,
            "acc_a": float(a.mean()) if a.size else float("nan"), "acc_b": float(b.mean()) if b.size else float("nan")}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, alpha: float = 0.05,
                     seed: int = 0, stat=np.mean) -> dict:
    """Bootstrap CI for ``stat(b) - stat(a)`` resampling problems (rows) jointly."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired 1-d arrays required")
    n = a.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    if stat is np.mean:
        diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    else:
        diffs = np.array([stat(b[i]) - stat(a[i]) for i in idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    obs = float(stat(b) - stat(a))
    p = float(min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))
    return {"diff": obs, "ci_low": float(lo), "ci_high": float(hi), "p_boot": p, "n": int(n),
            "n_resamples": n_resamples}


def seed_summary(values: Sequence[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "range": float(v.max() - v.min()), "n_seeds": int(v.size)}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down adjusted p-values (monotone) and reject decisions."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[name] = {"p": p, "p_holm": running, "reject": running <= alpha}
    return out


def difference_counts(seed_means_a: Sequence[float], seed_means_b: Sequence[float], ci: tuple[float, float]) -> bool:
    """The spec's rule: the mean difference exceeds the seed range and the interval excludes zero."""
    a = np.asarray(seed_means_a, dtype=float)
    b = np.asarray(seed_means_b, dtype=float)
    diff = b.mean() - a.mean()
    seed_range = max(a.max() - a.min(), b.max() - b.min())
    excludes_zero = ci[0] > 0 or ci[1] < 0
    return bool(abs(diff) > seed_range and excludes_zero)


def compare_conditions(per_problem: dict[str, dict[int, dict[str, float]]], pairs=PLANNED_COMPARISONS,
                       metric: str = "correct", n_resamples: int = 10_000, alpha: float = 0.05) -> dict:
    """``per_problem[cond][seed][problem_id] = score``.  For each planned pair: seed-averaged
    per-problem scores, McNemar on seed-majority correctness (binary metrics), paired
    bootstrap on the seed-averaged scores, seed ranges, and Holm across the pairs."""
    res, pvals = {}, {}
    for ca, cb in pairs:
        if ca not in per_problem or cb not in per_problem:
            continue
        ids = sorted(set.intersection(*[set(d) for d in per_problem[ca].values()],
                                      *[set(d) for d in per_problem[cb].values()]))
        if not ids:
            continue
        ma = np.array([[per_problem[ca][s][i] for i in ids] for s in sorted(per_problem[ca])])
        mb = np.array([[per_problem[cb][s][i] for i in ids] for s in sorted(per_problem[cb])])
        boot = paired_bootstrap(ma.mean(0), mb.mean(0), n_resamples)
        entry = {
            "n_problems": len(ids),
            "a": seed_summary(ma.mean(1)),
            "b": seed_summary(mb.mean(1)),
            "bootstrap": boot,
        }
        binary = set(np.unique(ma)) <= {0, 1} and set(np.unique(mb)) <= {0, 1}
        if binary:
            # McNemar per seed pair; the reported p is the one on seed-majority correctness
            entry["mcnemar"] = mcnemar(ma.mean(0) >= 0.5, mb.mean(0) >= 0.5)
            entry["mcnemar_per_seed"] = [mcnemar(x, y) for x, y in zip(ma, mb)]
            p = entry["mcnemar"]["p"]
        else:
            p = boot["p_boot"]
        name = f"{ca}-{cb}"
        pvals[name] = p
        entry["counts"] = difference_counts(ma.mean(1), mb.mean(1), (boot["ci_low"], boot["ci_high"]))
        res[name] = entry
    for name, h in holm(pvals, alpha).items():
        res[name]["holm"] = h
    return res


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)
