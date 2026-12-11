"""Remove digit information from the residual stream by projecting out the
*covariance* directions between the states and the digit's circle coordinates.

Why covariance directions and not the ridge probe's weights: after removing the
span of ``H_c^T Y_c`` the centred states have zero cross-covariance with the
labels, so every linear regression onto (cos, sin) -- whatever its
regularisation or feature scaling -- has zero weights.  Removing the ridge
weights ``(H^T H + a I)^{-1} H^T Y`` leaves that cross-covariance in place when
the noise is anisotropic, and a fresh probe still decodes the digit.

The directions are estimated on the training fold only and applied to both
folds (:func:`projection_transform`).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from offload.mech.probes import circle, cross_val


def value_directions(H, digits, kind: str = "circle"):
    """(d, 2) for the circle (cos, sin) coordinates; (d, 10) for one-hot digits."""
    H = np.asarray(H, dtype=np.float64)
    Y = circle(digits) if kind == "circle" else np.eye(10)[np.asarray(digits)]
    return (H - H.mean(0)).T @ (Y - Y.mean(0))


def project_out(H, U):
    Q, _ = np.linalg.qr(np.asarray(U, dtype=np.float64))
    return H - (H @ Q) @ Q.T


def ridge_directions(H, digits, alpha: float = 10.0):
    """The ridge probe's weights in raw coordinates (the approach *not* to use)."""
    sc = StandardScaler().fit(H)
    W = Ridge(alpha=alpha).fit(sc.transform(H), circle(digits)).coef_.T  # (d, 2) in scaled space
    return W / sc.scale_[:, None]


def projection_transform(kind: str = "circle", method: str = "covariance", labels=None):
    """A fold-wise transform for :func:`offload.mech.probes.cross_val`: estimate the
    directions on the training fold, remove them from both folds.  By default the
    directions come from the labels being probed; pass ``labels`` (an array over all
    rows) to remove the directions of *other* labels, e.g. the target digit while
    probing a control value."""
    def transform(Htr, ytr, Hte, train_index):
        lab = ytr if labels is None else np.asarray(labels)[train_index]
        if method == "covariance":
            U = value_directions(Htr, lab, kind)
        elif method == "ridge":
            U = ridge_directions(Htr, lab)
        else:
            raise ValueError(method)
        return project_out(Htr, U), project_out(Hte, U)

    return transform


def projection_test(H, target, control, groups, probes=("circular", "classifier"), kind: str = "circle",
                    method: str = "covariance", k: int = 5) -> dict:
    """Decode the ``target`` and ``control`` digits before and after removing the
    target's directions (estimated within each training fold from the target labels)."""
    H = np.asarray(H, dtype=np.float64)
    target, control = np.asarray(target), np.asarray(control)
    remove_target = projection_transform(kind, method, labels=target)
    out: dict = {"kind": kind, "method": method}
    for p in probes:
        out[p] = {
            "target_before": cross_val(H, target, groups, p, k),
            "target_after": cross_val(H, target, groups, p, k, transform=remove_target),
            "control_before": cross_val(H, control, groups, p, k),
            "control_after": cross_val(H, control, groups, p, k, transform=remove_target),
        }
    return out


def related_transform(label_sets, kind: str = "circle"):
    """Fold-wise transform that removes the covariance directions of several *other*
    labels at once (the ownership test).  ``label_sets``: list of ``(labels, valid)``
    arrays over all rows; each set's directions are estimated on its valid training rows."""
    sets = [(np.asarray(y), np.asarray(ok, dtype=bool)) for y, ok in label_sets]

    def transform(Htr, ytr, Hte, train_index):
        Us = []
        for y, ok in sets:
            m = ok[train_index]
            if m.sum() >= 20 and len(np.unique(y[train_index][m])) > 1:
                Us.append(value_directions(np.asarray(Htr)[m], y[train_index][m], kind))
        if not Us:
            return Htr, Hte
        U = np.hstack(Us)
        return project_out(Htr, U), project_out(Hte, U)

    return transform


def ownership_test(H, target, related: dict, groups, probes=("circular",), k: int = 5) -> dict:
    """The "owned" claim: decode the ``target`` digit before and after removing the
    covariance directions of every related value (``related``: name -> (labels, valid)
    over the same rows, e.g. each operand's digits and the result under the other
    operators).  If the result is only a by-product of linearly stored related values,
    its accuracy falls to chance; if it survives, the state carries the result itself.
    Each related value is also probed after the removal (it should be at chance, which
    shows the projection did its job)."""
    H = np.asarray(H, dtype=np.float64)
    target = np.asarray(target)
    tf = related_transform(list(related.values()))
    out: dict = {"related": sorted(related)}
    for p in probes:
        res = {"target_before": cross_val(H, target, groups, p, k),
               "target_after": cross_val(H, target, groups, p, k, transform=tf), "related_after": {}}
        for name, (y, ok) in related.items():
            ok = np.asarray(ok, dtype=bool)
            if ok.sum() >= 50 and len(np.unique(np.asarray(y)[ok])) > 1:
                g = np.asarray(groups)[ok]
                sub = related_transform([(np.asarray(yy)[ok], np.asarray(oo, dtype=bool)[ok])
                                         for yy, oo in related.values()])
                res["related_after"][name] = cross_val(H[ok], np.asarray(y)[ok], g, p, k, transform=sub)
        out[p] = res
    return out
