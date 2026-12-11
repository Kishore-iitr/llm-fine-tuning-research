"""pass@k estimator and statistics."""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from offload.eval.passk import mean_pass_at_k, pass_at_k
from offload.stats import compare_conditions, difference_counts, holm, mcnemar, paired_bootstrap, seed_summary


def naive(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


@pytest.mark.parametrize("n", [1, 2, 5, 16, 64])
def test_matches_binomial_formula(n):
    for c in range(n + 1):
        for k in range(1, n + 1):
            assert pass_at_k(n, c, k) == pytest.approx(naive(n, c, k), abs=1e-12)


def test_edge_cases():
    assert pass_at_k(64, 0, 1) == 0.0
    assert pass_at_k(64, 64, 64) == 1.0
    assert pass_at_k(64, 1, 64) == 1.0
    assert pass_at_k(64, 32, 1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        pass_at_k(4, 5, 1)
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 5)


def test_unbiased_by_enumeration():
    """pass@k equals the probability that a random k-subset of the n samples contains a correct one."""
    n, c, k = 8, 3, 3
    samples = [1] * c + [0] * (n - c)
    subsets = list(itertools.combinations(range(n), k))
    exact = sum(any(samples[i] for i in s) for s in subsets) / len(subsets)
    assert pass_at_k(n, c, k) == pytest.approx(exact)


def test_monotone_and_stable():
    vals = [pass_at_k(1000, 3, k) for k in (1, 10, 100, 1000)]
    assert vals == sorted(vals) and all(0 <= v <= 1 for v in vals)
    assert mean_pass_at_k([64, 64], [0, 64], 1) == pytest.approx(0.5)


def test_mcnemar():
    a = [True] * 50 + [False] * 50
    b = [True] * 50 + [False] * 50
    assert mcnemar(a, b)["p"] == 1.0
    a = [True] * 100
    b = [True] * 70 + [False] * 30
    r = mcnemar(a, b)
    assert r["n10"] == 30 and r["n01"] == 0 and r["p"] < 1e-6 and r["method"] == "chi2_cc"
    r = mcnemar([True, True, True, False], [False, False, False, False])
    assert r["method"] == "exact" and r["p"] == pytest.approx(0.25)


def test_bootstrap_ci_covers_and_detects():
    rng = np.random.default_rng(0)
    a = rng.random(500) < 0.6
    b = rng.random(500) < 0.6
    r = paired_bootstrap(a, b, n_resamples=2000)
    assert r["ci_low"] < 0 < r["ci_high"] or abs(r["diff"]) < 0.08
    b2 = a | (rng.random(500) < 0.5)
    r2 = paired_bootstrap(a, b2, n_resamples=2000)
    assert r2["ci_low"] > 0


def test_holm():
    res = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert res["x"]["p_holm"] == pytest.approx(0.03)
    assert res["z"]["p_holm"] == pytest.approx(0.06)
    assert res["y"]["p_holm"] == pytest.approx(0.06)  # monotone
    assert res["x"]["reject"] and not res["y"]["reject"]


def test_seed_rule_and_compare():
    assert seed_summary([0.5, 0.6, 0.55])["range"] == pytest.approx(0.1)
    assert difference_counts([0.50, 0.52, 0.51], [0.60, 0.61, 0.62], (0.05, 0.12))
    assert not difference_counts([0.50, 0.60, 0.55], [0.60, 0.61, 0.62], (0.05, 0.12))  # within seed range
    assert not difference_counts([0.50, 0.52, 0.51], [0.60, 0.61, 0.62], (-0.01, 0.12))  # CI covers 0
    rnd = random.Random(0)
    ids = [f"p{i}" for i in range(300)]
    per = {
        "A": {s: {i: int(rnd.random() < 0.8) for i in ids} for s in range(3)},
        "B": {s: {i: int(rnd.random() < 0.5) for i in ids} for s in range(3)},
        "Bp": {s: {i: int(rnd.random() < 0.78) for i in ids} for s in range(3)},
    }
    res = compare_conditions(per, n_resamples=2000)
    assert set(res) == {"A-B", "B-Bp", "A-Bp"}
    assert res["A-B"]["holm"]["reject"] and res["A-B"]["counts"]
    assert res["A-B"]["bootstrap"]["diff"] < 0
