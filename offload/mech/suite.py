"""The probing suite over one cache: per-layer digit probes at each position kind,
controls (majority rate, shuffled null, copy baseline, positive controls), the
operation-swap test on minimal pairs, and the covariance-projection test."""
from __future__ import annotations

import numpy as np

from offload.mech.cache import PLACES, digit_labels
from offload.mech.probes import PROBES, copy_baseline, cross_val, op_swap_test, shuffled_null
from offload.mech.projection import ownership_test, projection_test


def _rows(cache, kind, place, values=None):
    vals = values if values is not None else [m["value"] for m in cache["meta"]]
    y, ok = digit_labels(vals, place)
    ok &= cache["valid"][kind]
    return np.where(ok)[0], y


def probe_suite(cache: dict, kinds=("read", "operand1", "after"), places=("units", "tens", "hundreds"),
                layers=None, probes=("circular", "classifier"), null_perms: int = 10, pairs_cache: dict | None = None,
                min_rows: int = 50) -> dict:
    L_all = list(range(len(cache["layers"])))
    layers = L_all if layers is None else list(layers)
    meta = cache["meta"]
    groups = np.array([m["group"] for m in meta])
    out: dict = {"layers": [cache["layers"][i] for i in layers], "n_steps": len(meta), "probes": {}, "controls": {}}

    for kind in kinds:
        for pname in places:
            place = PLACES[pname]
            idx, y = _rows(cache, kind, place)
            if len(idx) < min_rows:
                continue
            H = cache["H"][kind][idx].astype(np.float32)
            res = {p: [cross_val(H[:, li], y[idx], groups[idx], p) for li in layers] for p in probes}
            best = int(np.argmax([r["accuracy"] for r in res["circular"]]))
            res["best_layer"] = cache["layers"][layers[best]]
            res["null_at_best"] = shuffled_null(H[:, layers[best]], y[idx], groups[idx], "circular", null_perms)
            out["probes"][f"{kind}/{pname}"] = res

    # copy baseline: result digit from one-hot operand digits and the operator
    for pname in places:
        idx, y = _rows(cache, "read", PLACES[pname])
        if len(idx) >= min_rows:
            out["controls"][f"copy_baseline/{pname}"] = copy_baseline(
                [meta[i]["operand_values"] for i in idx], [meta[i]["op"] for i in idx], y[idx], groups[idx])

    # positive control: an operand's own units digit at its own token (the digit is in the input)
    ops0 = [m["operand_values"][0] if m["operand_values"] else "x" for m in meta]
    idx, y = _rows(cache, "operand0", 0, ops0)
    if len(idx) >= min_rows:
        H = cache["H"]["operand0"][idx].astype(np.float32)
        out["controls"]["operand0_own_units"] = [cross_val(H[:, li], y[idx], groups[idx], "circular")["accuracy"]
                                                 for li in layers]

    # covariance-projection test at the best read layer: target = result units digit,
    # control = first operand's units digit
    key = "read/units"
    if key in out["probes"]:
        Lb = cache["layers"].index(out["probes"][key]["best_layer"])
        y_t, ok_t = digit_labels([m["value"] for m in meta], 0)
        y_c, ok_c = digit_labels(ops0, 0)
        idx = np.where(ok_t & ok_c & cache["valid"]["read"])[0]
        if len(idx) >= min_rows:
            H = cache["H"]["read"][idx, Lb].astype(np.float64)
            out["projection"] = {"layer": cache["layers"][Lb],
                                 "covariance": projection_test(H, y_t[idx], y_c[idx], groups[idx]),
                                 "ridge_weights": projection_test(H, y_t[idx], y_c[idx], groups[idx],
                                                                  probes=("circular",), method="ridge")}

        # ownership: remove every related value's directions, then probe the result again
        own = ownership_suite(cache, Lb)
        if own is not None:
            out["ownership"] = own

    if pairs_cache is not None:
        out["op_swap"] = op_swap_suite(cache, pairs_cache, layers)
    return out


ALT_OPS = ("+", "-", "*", "/")


def _alt_value(operands: list[str], op: str):
    from fractions import Fraction

    try:
        a, b = (Fraction(x.replace(",", "")) for x in operands[:2])
    except (ValueError, ZeroDivisionError, AttributeError):
        return None
    if op == "+":
        v = a + b
    elif op == "-":
        v = a - b
    elif op == "*":
        v = a * b
    elif b != 0:
        v = a / b
    else:
        return None
    return str(int(v)) if v.denominator == 1 else None


def related_labels(meta: list[dict], place: int = 0, operand_places=(0, 1)) -> dict:
    """Labels for the values related to each step's result: every operand's digits at
    ``operand_places`` and the result's digit under each other operator."""
    rel: dict = {}
    for j in range(2):
        vals = [m["operand_values"][j] if len(m["operand_values"]) > j else "x" for m in meta]
        for pl in operand_places:
            rel[f"operand{j}/place{pl}"] = digit_labels(vals, pl)
    for op in ALT_OPS:
        vals = [(_alt_value(m["operand_values"], op) if m["op"] in ALT_OPS and m["op"] != op
                 and len(m["operand_values"]) >= 2 else None) or "x" for m in meta]
        rel[f"result_if_{op}"] = digit_labels(vals, place)
    return rel


def ownership_suite(cache: dict, layer_index: int, place: int = 0, min_rows: int = 50) -> dict | None:
    """The ownership test at one read layer for the result's digit at ``place``."""
    meta = cache["meta"]
    y, ok = digit_labels([m["value"] for m in meta], place)
    idx = np.where(ok & cache["valid"]["read"])[0]
    if len(idx) < min_rows:
        return None
    rel = {k: (v[0][idx], v[1][idx]) for k, v in related_labels(meta, place).items() if v[1][idx].sum() >= 20}
    groups = np.array([m["group"] for m in meta])[idx]
    H = cache["H"]["read"][idx, layer_index].astype(np.float64)
    res = ownership_test(H, y[idx], rel, groups)
    res["layer"] = cache["layers"][layer_index]
    res["place"] = place
    return res


def op_swap_suite(cache: dict, pairs_cache: dict, layers, place: int = 0, probe: str = "circular") -> dict:
    """Fit on ``cache`` (read position, result digit), test on op-swapped minimal pairs.
    ``pairs_cache`` rows have ``group`` = pair id and ``extra.target_step``."""
    y, ok = digit_labels([m["value"] for m in cache["meta"]], place)
    ok &= cache["valid"]["read"]
    pm = pairs_cache["meta"]
    by_pair: dict = {}
    for i, m in enumerate(pm):
        if m["step"] == m.get("extra", {}).get("target_step", -1):
            by_pair.setdefault(m["group"], []).append(i)
    pairs = [v for v in by_pair.values() if len(v) == 2]
    ia, ib = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    ya, oka = digit_labels([pm[i]["value"] for i in ia], place)
    yb, okb = digit_labels([pm[i]["value"] for i in ib], place)
    keep = oka & okb
    res = []
    for li in layers:
        model = PROBES[probe]().fit(cache["H"]["read"][ok, li].astype(np.float32), y[ok])
        res.append(op_swap_test(model, pairs_cache["H"]["read"][ia[keep], li].astype(np.float32),
                                pairs_cache["H"]["read"][ib[keep], li].astype(np.float32), ya[keep], yb[keep]))
    return {"layers": [cache["layers"][i] for i in layers], "results": res}
