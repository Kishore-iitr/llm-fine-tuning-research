"""Unbiased pass@k (Chen et al., 2021).

    pass@k = 1 - C(n - c, k) / C(n, k)

computed stably as ``1 - prod_{i = n - c + 1}^{n} (1 - k / i)``, which avoids
huge binomials (n = 64 is fine either way, but the product form never
overflows or loses precision).
"""
from __future__ import annotations

from collections.abc import Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    if not (0 <= c <= n):
        raise ValueError(f"need 0 <= c <= n, got n={n}, c={c}")
    if not (1 <= k <= n):
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def mean_pass_at_k(ns: Sequence[int], cs: Sequence[int], k: int) -> float:
    vals = [pass_at_k(n, c, k) for n, c in zip(ns, cs)]
    return sum(vals) / len(vals) if vals else float("nan")
