"""Linear CKA between two models' residual streams at matched positions."""
from __future__ import annotations

import numpy as np


def linear_cka(X, Y) -> float:
    """Linear CKA (Kornblith et al., 2019) between (n, d1) and (n, d2) representations."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    if X.shape[0] < X.shape[1] or Y.shape[0] < Y.shape[1]:  # Gram form is cheaper when n < d
        Kx, Ky = X @ X.T, Y @ Y.T
        hsic = np.sum(Kx * Ky)
        den = np.linalg.norm(Kx) * np.linalg.norm(Ky)
    else:
        hsic = np.linalg.norm(Y.T @ X) ** 2
        den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(hsic / den) if den > 0 else float("nan")


def match_rows(meta_a: list[dict], meta_b: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Indices of rows present in both caches, matched on (problem, step)."""
    ib = {(m["problem"], m["step"]): i for i, m in enumerate(meta_b)}
    pairs = [(i, ib[(m["problem"], m["step"])]) for i, m in enumerate(meta_a) if (m["problem"], m["step"]) in ib]
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int)
    a, b = zip(*pairs)
    return np.array(a), np.array(b)


def cka_by_layer(cache_a: dict, cache_b: dict, kind: str = "read", kind_b: str | None = None) -> list[float]:
    ia, ib = match_rows(cache_a["meta"], cache_b["meta"])
    kb = kind_b or kind
    ok = cache_a["valid"][kind][ia] & cache_b["valid"][kb][ib]
    ia, ib = ia[ok], ib[ok]
    Ha, Hb = cache_a["H"][kind][ia], cache_b["H"][kb][ib]
    return [linear_cka(Ha[:, L], Hb[:, L]) for L in range(Ha.shape[1])]
