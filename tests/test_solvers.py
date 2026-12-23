"""The batched torch probes against scikit-learn, the reference."""
import numpy as np
import pytest

from offload.mech.probes import CircularProbe, cross_val, cross_val_layers, folds, shuffled_null


def data(n=600, d=40, layers=4, seed=0, digits=10):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, digits, n)
    A = rng.normal(size=(layers, digits, d))
    scale = np.exp(rng.normal(size=(layers, 1, d)))  # features on very different scales
    H = (np.stack([a[y] * 0.35 for a in A]) + rng.normal(size=(layers, n, d))) * scale + 5
    H[0] = 3.7  # like layer 0 at a fixed token: every feature constant
    return H.swapaxes(0, 1).astype(np.float32), y, np.arange(n) // 3


def reference(H, y, groups, probe):
    """Fold by fold with scikit-learn, stopping much later than its default."""
    ok = np.zeros(len(y), bool)
    for tr, te in folds(groups):
        if probe == "classifier":
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            sc = StandardScaler().fit(H[tr].astype(float))
            c = LogisticRegression(C=0.1, max_iter=20000, tol=1e-7).fit(sc.transform(H[tr].astype(float)), y[tr])
            ok[te] = c.predict(sc.transform(H[te].astype(float))) == y[te]
        else:
            ok[te] = CircularProbe().fit(H[tr], y[tr]).predict(H[te]) == y[te]
    return ok.mean()


@pytest.mark.parametrize("probe", ["circular", "classifier"])
def test_matches_scikit_learn_layer_by_layer(probe):
    H, y, g = data()
    new = cross_val_layers(H, y, g, (probe,), chunk=3)[probe]  # uneven chunks on purpose
    assert all(r["n"] == len(y) for r in new)
    for li in range(1, len(new)):  # at most one borderline row
        assert abs(new[li]["accuracy"] - reference(H[:, li], y, g, probe)) <= 1.01 / len(y), li
    # layer 0 carries nothing, so each fold gets one digit for all rows.  It is not compared with
    # scikit-learn: two digits can be exactly equally common in a fold, and either is then right.
    assert new[0]["accuracy"] < 0.15 and max(r["accuracy"] for r in new[1:]) > 0.2
    assert cross_val(H[:, 2], y, g, probe) == new[2]


def test_few_or_missing_digits():
    for digits in (1, 2, 3):
        H, y, g = data(n=300, digits=digits)
        r = cross_val_layers(H, y * 4, g)["classifier"]  # digits 0, 4, 8 only
        assert r[1]["accuracy"] >= r[1]["chance"] - 0.02 and (digits > 1 or r[1]["accuracy"] == 1.0)
    H, y, g = data(n=300)
    y[g != 0] %= 9  # digit 9 can only be in the first group: absent from a training fold
    y[:3] = 9
    assert 0 < cross_val_layers(H, y, g)["classifier"][1]["accuracy"] < 1


def test_shared_factor_null_equals_one_permutation_at_a_time():
    H, y, g = data(n=300)
    rng = np.random.default_rng(0)
    accs = [cross_val(H[:, 1], rng.permutation(y), g)["accuracy"] for _ in range(4)]
    s = shuffled_null(H[:, 1], y, g, n_perm=4)
    assert s["mean"] == pytest.approx(np.mean(accs), abs=1e-9) and s["n_perm"] == 4
