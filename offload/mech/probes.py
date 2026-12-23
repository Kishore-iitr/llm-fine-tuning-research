"""Linear probes for result digits (spec section 7).

* Circular probe: ridge regression from the residual to (cos, sin)(2 pi d / 10);
  the predicted digit is the nearest angle.
* 10-way classifier: multinomial logistic regression on the digit.
* Five-fold cross-validation grouped by problem (or minimal pair), features
  standardised on the training fold.
* Controls: the majority-class rate, a shuffled-label null, and a *copy
  baseline*: the same classifier on one-hot operand digits and the operator,
  i.e. what a probe could reach if the residual only held copies of the operands.
* Operation-swap test on minimal pairs: a probe trained elsewhere must predict
  different digits for ``a+b`` and ``a*b`` when the results differ.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TWO_PI = 2 * np.pi


def circle(digits) -> np.ndarray:
    a = TWO_PI * np.asarray(digits, dtype=float) / 10
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def decode_circle(Y: np.ndarray) -> np.ndarray:
    ang = np.arctan2(Y[:, 1], Y[:, 0])
    return np.mod(np.rint(ang * 10 / TWO_PI), 10).astype(int)


class CircularProbe:
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, H, digits):
        self.scaler = StandardScaler().fit(H)
        self.reg = Ridge(alpha=self.alpha).fit(self.scaler.transform(H), circle(digits))
        return self

    def predict(self, H):
        return decode_circle(self.reg.predict(self.scaler.transform(H)))


class DigitClassifier:
    def __init__(self, C: float = 0.1, max_iter: int = 2000):
        self.C, self.max_iter = C, max_iter

    def fit(self, H, digits):
        digits = np.asarray(digits)
        self.scaler = StandardScaler().fit(H)
        # a training fold with one digit only (e.g. the hundreds digit of small results): predict it
        self.const = digits[0] if len(np.unique(digits)) < 2 else None
        if self.const is None:
            self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(self.scaler.transform(H), digits)
        return self

    def predict(self, H):
        if self.const is not None:
            return np.full(len(H), self.const)
        return self.clf.predict(self.scaler.transform(H))


PROBES = {"circular": CircularProbe, "classifier": DigitClassifier}


def folds(groups, k: int = 5):
    groups = np.asarray(groups)
    k = min(k, len(np.unique(groups)))
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def cross_val_layers(H, y, groups, probes=("circular", "classifier"), k: int = 5, transform=None,
                     alpha: float = 10.0, C: float = 0.1, device=None, chunk: int | None = None) -> dict:
    """Grouped k-fold accuracy of each probe at every layer: ``H`` (rows, layers, features) ->
    ``{probe: [{"accuracy", "chance", "n"}, ...one per layer]}``.  The same probes as
    :class:`CircularProbe` and :class:`DigitClassifier` (the reference in the tests), fitted for
    ``chunk`` layers together by :mod:`offload.mech.solvers`.
    ``transform(H_train, y_train, H_test, train_index) -> (H_train', H_test')`` is applied inside
    each fold, to a single layer (used by the projection test)."""
    import torch

    from offload.mech import solvers

    H, y = np.asarray(H, dtype=np.float32), np.asarray(y)
    n, L, _ = H.shape
    if transform is not None and L != 1:
        raise ValueError("a fold-wise transform works on one layer")
    dev = torch.device(device) if device else solvers.default_device()
    chunk = chunk or (10 if dev.type == "cuda" else 1)  # layers in GPU memory together
    correct = {p: np.zeros((L, n), dtype=bool) for p in probes}
    majority = np.zeros(n, dtype=bool)
    for tr, te in folds(groups, k):
        classes, idx, cnt = np.unique(y[tr], return_inverse=True, return_counts=True)
        majority[te] = y[te] == classes[np.argmax(cnt)]
        for a in range(0, L, chunk):
            Htr, Hte = H[tr, a : a + chunk], H[te, a : a + chunk]
            if transform is not None:
                Htr, Hte = (np.asarray(x, dtype=np.float32)[:, None] for x in transform(Htr[:, 0], y[tr], Hte[:, 0], tr))
            X, Xte = solvers.standardize(*(torch.from_numpy(np.ascontiguousarray(x.swapaxes(0, 1))).to(dev)
                                           for x in (Htr, Hte)))
            G = solvers.gram(X)
            for p in probes:
                if p == "circular":
                    pred = solvers.ridge_predict(X, G, Xte, torch.from_numpy(circle(y[tr])), alpha).cpu().numpy()
                    pred = np.stack([decode_circle(q) for q in pred])
                elif len(classes) < 3:  # one digit: predict it; two: scikit-learn's binomial model
                    pred = np.stack([DigitClassifier(C=C).fit(h, y[tr]).predict(g)
                                     for h, g in zip(Htr.swapaxes(0, 1), Hte.swapaxes(0, 1))])
                else:
                    info: dict = {}
                    pred = classes[solvers.logistic_predict(X, G, Xte, torch.from_numpy(idx).to(dev), len(classes), C,
                                                            info=info).cpu().numpy()]
                    if info.get("not_converged"):
                        print(f"[probes] {info['not_converged']} classifier fits stopped before converging")
                correct[p][a : a + chunk, te] = pred == y[te]
    return {p: [{"accuracy": float(c.mean()), "chance": float(majority.mean()), "n": n} for c in correct[p]]
            for p in probes}


def cross_val(H, y, groups, probe: str = "circular", k: int = 5, transform=None, **kw) -> dict:
    """:func:`cross_val_layers` for one probe on one layer's states (rows, features)."""
    H = np.asarray(H)
    return cross_val_layers(H[:, None], y, groups, (probe,), k, transform, **kw)[probe][0]


def shuffled_null(H, y, groups, probe: str = "circular", n_perm: int = 20, k: int = 5, seed: int = 0, **kw) -> dict:
    """Accuracy with labels permuted across the whole set (the probe's own capacity to overfit noise)."""
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    if probe == "circular" and not kw:
        accs = _circular_null(np.asarray(H, dtype=np.float32), perms, groups, k)
    else:
        accs = [cross_val(H, p, groups, probe, k, **kw)["accuracy"] for p in perms]
    return {"mean": float(np.mean(accs)), "p95": float(np.quantile(accs, 0.95)), "n_perm": n_perm}


def _circular_null(H, perms, groups, k, alpha: float = 10.0) -> list[float]:
    """The circular probe on every permutation at once: only the targets differ, so each fold's
    Cholesky factor is shared."""
    import torch

    from offload.mech import solvers

    dev = solvers.default_device()
    P = np.stack(perms)  # (permutations, rows)
    correct = np.zeros(P.shape, dtype=bool)
    for tr, te in folds(groups, k):
        X, Xte = solvers.standardize(torch.from_numpy(H[tr][None]).to(dev), torch.from_numpy(H[te][None]).to(dev))
        Y = np.concatenate([circle(p[tr]) for p in P], axis=1)
        pred = solvers.ridge_predict(X, solvers.gram(X), Xte, torch.from_numpy(Y), alpha)[0].cpu().numpy()
        for i, p in enumerate(P):
            correct[i, te] = decode_circle(pred[:, 2 * i : 2 * i + 2]) == p[te]
    return [float(c.mean()) for c in correct]


def null_p(observed: float, null_accs) -> float:
    null_accs = np.asarray(null_accs)
    return float((1 + np.sum(null_accs >= observed)) / (1 + len(null_accs)))


def operand_features(operand_values: list[list[str]], ops: list[str | None], places=(0, 1, 2), n_operands: int = 2):
    """Categorical features for the copy baseline: each operand's digits at ``places`` and the operator."""
    from offload.mech.cache import int_value

    rows = []
    for vals, op in zip(operand_values, ops):
        row = []
        for j in range(n_operands):
            n = int_value(vals[j]) if j < len(vals) else None
            for p in places:
                row.append(-1 if n is None else (abs(n) // 10 ** p) % 10)
        row.append(op or "?")
        rows.append([str(x) for x in row])
    return rows


def copy_baseline(operand_values, ops, y, groups, k: int = 5, C: float = 1.0) -> dict:
    X = OneHotEncoder(handle_unknown="ignore").fit_transform(operand_features(operand_values, ops)).toarray()
    y = np.asarray(y)
    correct = np.zeros(len(y), dtype=bool)
    for tr, te in folds(groups, k):
        if len(np.unique(y[tr])) < 2:  # one class in this training fold: the baseline predicts it
            correct[te] = y[te] == y[tr][0]
            continue
        clf = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
        correct[te] = clf.predict(X[te]) == y[te]
    return {"accuracy": float(correct.mean()), "n": int(len(y))}


def op_swap_test(model, Ha, Hb, ya, yb) -> dict:
    """``model``: a probe fitted on other data.  ``Ha/Hb``: states for the two members of
    each minimal pair, ``ya/yb`` their gold digits.  Only pairs whose digits differ count."""
    ya, yb = np.asarray(ya), np.asarray(yb)
    keep = ya != yb
    pa, pb = model.predict(np.asarray(Ha)[keep]), model.predict(np.asarray(Hb)[keep])
    return {
        "n_pairs": int(keep.sum()),
        "both_correct": float(np.mean((pa == ya[keep]) & (pb == yb[keep]))) if keep.any() else None,
        "member_accuracy": float(np.mean(np.r_[pa == ya[keep], pb == yb[keep]])) if keep.any() else None,
        "same_prediction": float(np.mean(pa == pb)) if keep.any() else None,
    }
