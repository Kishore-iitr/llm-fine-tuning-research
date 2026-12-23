"""The two linear probes of :mod:`offload.mech.probes`, fitted for many layers at once with torch.

scikit-learn's L-BFGS needs 13-28 s for one 10-way classifier on 3,250 real states of width 1,536
(4 CPU threads); a probing pass fits about 1,300, so it could not finish in a 12-hour session.  Both
problems here are the same convex problems scikit-learn solves, on the same standardised features:

* ridge: ``(X'X + alpha I) W = X'Y`` by Cholesky, intercept = the mean of Y;
* multinomial logistic regression: ``mean cross-entropy + |W|^2 / (2 C n)``, intercept not penalised.
  Solved by majorise-minimise with Bohning's bound (the Hessian is at most ``X'X / 2n`` per class, so
  one Cholesky factor per layer preconditions every step), with Nesterov momentum and restarts, until
  the largest gradient entry is below ``tol``.  scikit-learn stops at 1e-4 on the same gradient; the
  default here is tighter, so the two agree up to scikit-learn's own stopping error.

Shapes: X is (layers, rows, features).  Runs on the GPU if there is one, else on the CPU.
"""
from __future__ import annotations

import numpy as np
import torch

EPS64 = np.finfo(np.float64).eps


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def standardize(Htr: torch.Tensor, Hte: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """scikit-learn's StandardScaler, per layer: training mean and standard deviation, scale 1 for a
    feature that is constant up to rounding (e.g. every feature of layer 0 at one fixed token)."""
    n = Htr.shape[1]
    X = Htr.double()
    mean = X.mean(1, keepdim=True)
    var = (X - mean).square().mean(1, keepdim=True)
    constant = var <= n * EPS64 * var + (n * mean * EPS64) ** 2
    scale = torch.where(constant, torch.ones_like(var), var.sqrt())
    return ((X - mean) / scale).float(), ((Hte.double() - mean) / scale).float()


def gram(X: torch.Tensor) -> torch.Tensor:
    return (X.transpose(1, 2) @ X).double()


def ridge_predict(X, G, Xte, Y, alpha: float) -> torch.Tensor:
    """Predictions (layers, test rows, targets) of ridge regressions on the targets ``Y`` (rows, targets)."""
    Y = Y.to(X)
    ym = Y.mean(0, keepdim=True)
    A = G + alpha * torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
    W = torch.cholesky_solve((X.transpose(1, 2) @ (Y - ym)).double(), torch.linalg.cholesky(A))
    return Xte @ W.float() + ym


def logistic_predict(X, G, Xte, y, n_classes: int, C: float, tol: float = 1e-5, max_iter: int = 5000,
                     info: dict | None = None) -> torch.Tensor:
    """Predicted class indices (layers, test rows) of multinomial logistic regressions on ``y``
    (rows,), class indices ``0 .. n_classes - 1``."""
    L, n, d = X.shape
    lam = 1.0 / (C * n)
    eye = torch.eye(d, dtype=G.dtype, device=G.device)
    Minv = torch.cholesky_inverse(torch.linalg.cholesky(0.5 * G / n + lam * eye)).float()
    T = torch.nn.functional.one_hot(y, n_classes).to(X)
    W = X.new_zeros(L, d, n_classes)
    b = X.new_zeros(L, 1, n_classes)
    b[:] = T.mean(0).clamp_min(1e-12).log()
    out_W, out_b = W.clone(), b.clone()
    active = torch.arange(L, device=X.device)
    VW, Vb, t = W, b, X.new_ones(L, 1, 1)
    for it in range(1, max_iter + 1):
        R = (torch.softmax(X @ VW + Vb, -1) - T) / n
        gW, gb = X.transpose(1, 2) @ R + lam * VW, R.sum(1, keepdim=True)
        W1, b1 = VW - Minv @ gW, Vb - 2.0 * gb
        dW, db = W1 - W, b1 - b
        # gradient restart, per layer: drop the momentum when it points uphill
        up = ((gW * dW).sum((1, 2), keepdim=True) + (gb * db).sum((1, 2), keepdim=True)) > 0
        t = torch.where(up, torch.ones_like(t), t)
        t1 = (1 + (1 + 4 * t * t).sqrt()) / 2
        m = (t - 1) / t1
        VW, Vb, W, b, t = W1 + m * dW, b1 + m * db, W1, b1, t1
        if it % 5 == 0 or it == max_iter:
            worst = torch.maximum(gW.abs().amax((1, 2)), gb.abs().amax((1, 2)))
            done = worst <= tol
            if it == max_iter:
                if info is not None:
                    info["not_converged"] = int((~done).sum())
                done = torch.ones_like(done)
            if done.any():
                out_W[active[done]], out_b[active[done]] = W[done], b[done]
                keep = ~done
                active = active[keep]
                if not len(active):
                    break
                X_, Minv, W, b, VW, Vb, t = X[keep], Minv[keep], W[keep], b[keep], VW[keep], Vb[keep], t[keep]
                X = X_
    if info is not None:
        info["iterations"] = it
    return (Xte @ out_W + out_b).argmax(-1)
