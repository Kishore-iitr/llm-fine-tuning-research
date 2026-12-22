"""Mechanistic-analysis tools: positions, residual capture and patching, probes, the
covariance projection, CKA and the logit lens.  Synthetic data and the tiny model."""
import numpy as np
import pytest

from offload.mech.cka import linear_cka
from offload.mech.probes import (CircularProbe, circle, copy_baseline, cross_val, decode_circle, folds,
                                 op_swap_test, shuffled_null)
from offload.mech.projection import project_out, projection_test, value_directions

ARITH = {
    "id": "t1",
    "question": "The first store has 347 items. The second store has 28 more items than the first store. "
                "The third store has 12 times as many items as the second store. How many items does the third store have?",
    "answer": "4500",
    "segments": [
        {"type": "text", "text": "The second store has "},
        {"type": "calc", "expr": "347+28", "result": "375"},
        {"type": "text", "text": " items.\nThe third store has "},
        {"type": "calc", "expr": "375*12", "result": "4500"},
        {"type": "text", "text": " items.\nAnswer: 4500"},
    ],
}


# --- covariance projection (the parent session's request) ------------------------------

def _synthetic(n=1500, d=48, seed=0):
    """Target and control digits on two overlapping circle planes, anisotropic noise that is
    partly aligned with the target plane (where removing ridge weights is not enough)."""
    rng = np.random.default_rng(seed)
    target, control = rng.integers(0, 10, n), rng.integers(0, 10, n)
    groups = np.repeat(np.arange(n // 3), 3)
    P1 = np.linalg.qr(rng.normal(size=(d, 2)))[0]
    P2 = np.linalg.qr(0.6 * P1 @ rng.normal(size=(2, 2)) + rng.normal(size=(d, 2)))[0]
    A = rng.normal(size=(d, d)) * np.r_[np.full(4, 3.0), np.full(d - 4, 0.5)][None, :]
    A[:, :2] += 2.0 * P1
    H = 3.0 * circle(target) @ P1.T + 3.0 * circle(control) @ P2.T + rng.normal(size=(n, d)) @ A.T * 0.5
    return H, target, control, groups


def test_value_directions_matches_spec_and_zeroes_cross_covariance():
    H, t, _, _ = _synthetic()
    U = value_directions(H, t)
    Y = circle(t)
    assert U.shape == (H.shape[1], 2)
    assert np.allclose(U, (H - H.mean(0)).T @ (Y - Y.mean(0)))
    Hp = project_out(H, U)
    cross = (Hp - Hp.mean(0)).T @ (Y - Y.mean(0))
    assert np.abs(cross).max() < 1e-8 * np.abs(U).max()
    # projecting twice changes nothing (it is a projection)
    assert np.allclose(project_out(Hp, U), Hp)


def test_projection_removes_target_to_chance_and_keeps_control():
    H, t, c, g = _synthetic()
    r = projection_test(H, t, c, g)
    for probe in ("circular", "classifier"):
        res = r[probe]
        chance = res["target_after"]["chance"]
        # before: both values are decodable well above chance
        assert res["target_before"]["accuracy"] > chance + 0.25
        assert res["control_before"]["accuracy"] > chance + 0.25
        # after removing the target's covariance directions: target at chance ...
        assert res["target_after"]["accuracy"] < chance + 0.04, (probe, res["target_after"])
        # ... and the control value stays decodable (within a few points of before)
        assert res["control_after"]["accuracy"] > res["control_before"]["accuracy"] - 0.05, (probe, res)
    # the target is at the level of the shuffled-label null as well
    null = shuffled_null(project_out(H, value_directions(H, t)), t, g, n_perm=5)
    assert r["circular"]["target_after"]["accuracy"] <= null["p95"] + 0.03


def test_removing_ridge_weights_is_not_enough():
    H, t, c, g = _synthetic()
    r = projection_test(H, t, c, g, probes=("circular",), method="ridge")
    assert r["circular"]["target_after"]["accuracy"] > r["circular"]["target_after"]["chance"] + 0.2


# --- probes -------------------------------------------------------------------------------

def test_circle_roundtrip_and_probe():
    d = np.arange(10)
    assert (decode_circle(circle(d)) == d).all()
    rng = np.random.default_rng(1)
    y = rng.integers(0, 10, 600)
    H = np.c_[circle(y) * 4, rng.normal(size=(600, 20))]
    m = CircularProbe().fit(H[:400], y[:400])
    assert (m.predict(H[400:]) == y[400:]).mean() > 0.95


def test_grouped_folds_never_split_a_problem():
    groups = np.repeat(np.arange(40), 4)
    for tr, te in folds(groups, 5):
        assert not set(groups[tr]) & set(groups[te])


def test_null_and_chance_on_pure_noise():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 10, 500)
    H = rng.normal(size=(500, 16))
    g = np.arange(500)
    r = cross_val(H, y, g, "circular")
    assert r["accuracy"] < 0.2
    assert shuffled_null(H, y, g, n_perm=3)["mean"] < 0.2


def test_copy_baseline_copies_but_cannot_add():
    rng = np.random.default_rng(3)
    a, b = rng.integers(100, 1000, 800), rng.integers(100, 1000, 800)
    vals = [[str(x), str(z)] for x, z in zip(a, b)]
    ops = ["+"] * 800
    g = np.arange(800)
    assert copy_baseline(vals, ops, a % 10, g)["accuracy"] > 0.99  # a copy is linear in one-hot digits
    assert copy_baseline(vals, ops, (a + b) % 10, g)["accuracy"] < 0.3  # a sum mod 10 is not


def test_op_swap_test():
    class Oracle:
        def predict(self, H):
            return np.asarray(H)[:, 0].astype(int)

    ya, yb = np.array([1, 2, 3, 4]), np.array([5, 2, 7, 8])
    r = op_swap_test(Oracle(), ya[:, None], yb[:, None], ya, yb)
    assert r["n_pairs"] == 3 and r["both_correct"] == 1.0 and r["same_prediction"] == 0.0
    r = op_swap_test(Oracle(), ya[:, None], ya[:, None], ya, yb)  # predictions track the operands only
    assert r["same_prediction"] == 1.0 and r["both_correct"] == 0.0


def test_linear_cka_properties():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 30))
    Q = np.linalg.qr(rng.normal(size=(30, 30)))[0]
    assert linear_cka(X, X) == pytest.approx(1.0)
    assert linear_cka(X, 3.0 * X @ Q) == pytest.approx(1.0)  # orthogonal + isotropic scaling invariant
    assert linear_cka(X, rng.normal(size=(200, 30))) < 0.3
    Xw = rng.normal(size=(20, 64))  # n < d uses the Gram form
    assert linear_cka(Xw, Xw @ np.linalg.qr(rng.normal(size=(64, 64)))[0]) == pytest.approx(1.0)


# --- positions on real tokenizers ------------------------------------------------------------

@pytest.mark.parametrize("name", ["qwen2.5", "llama3.2", "smollm2"])
def test_step_positions(tokenizers, name):
    from offload.mech.positions import step_positions

    tok = tokenizers[name]
    ids_a, sa = step_positions(tok, ARITH, "A")
    ids_b, sb = step_positions(tok, ARITH, "B")
    ids_bp, sbp = step_positions(tok, ARITH, "Bp")
    assert ids_b == ids_bp and [s.to_dict() for s in sb] == [s.to_dict() for s in sbp]

    def dec(ids):
        return tok.decode(ids, clean_up_tokenization_spaces=False)

    for k, (a, b) in enumerate(zip(sa, sb)):
        assert dec(ids_a[: a.read + 1]).endswith(ARITH["segments"][1 + 2 * k]["expr"] + " =")
        assert dec(ids_b[: b.read + 1]).endswith(f"<calc>{b.expr}</calc>")
        for s, ids in ((a, ids_a), (b, ids_b)):
            # operand controls end exactly at each operand literal
            for pos, val in zip(s.operands, s.operand_values):
                assert dec(ids[: pos + 1]).endswith(val)
            # the lens target is the value's first token
            assert s.value.startswith(dec([s.lens_target]).strip())
            assert dec(ids[: s.lens + 1]).rstrip().endswith("=" if s.fmt == "A" else "<result>")
        assert a.op == b.op == ("+" if k == 0 else "*")
    assert dec(ids_b[: sb[0].after + 1]).endswith("</result>") or dec([ids_b[sb[0].after]]).startswith("</")


# --- residual capture, patching, lens on the tiny model -------------------------------------

@pytest.fixture(scope="module")
def tiny(tiny_backend):
    return tiny_backend.model, tiny_backend.tokenizer


def test_capture_matches_hidden_states_and_is_causal(tiny):
    import torch

    from offload.mech.model_io import n_layers, residuals
    from offload.mech.positions import step_positions

    model, tok = tiny
    ids, steps = step_positions(tok, ARITH, "B")
    r = steps[0].read
    full = residuals(model, ids, [r])[0]  # (L+1, d)
    prefix = residuals(model, ids[: r + 1], [r])[0]
    assert np.allclose(full, prefix, atol=1e-5)  # one pass over the full trace is enough
    with torch.no_grad():
        hs = model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    for L in range(n_layers(model)):  # the last entry of hidden_states is after the final norm
        assert np.allclose(full[L], hs[L][0, r].numpy(), atol=1e-5)


def test_patching(tiny):
    import torch

    from offload.mech.model_io import capture, greedy_continue, logits_at, patch, residuals
    from offload.mech.positions import prefix_ids

    model, tok = tiny
    ids = prefix_ids(tok, ARITH, "B", 0)
    p = len(ids) - 1
    own = residuals(model, ids, [p])[0]
    base = logits_at(model, ids, p)
    with patch(model, 1, p, torch.as_tensor(own[1])):
        same = logits_at(model, ids, p)
    assert torch.allclose(base, same, atol=1e-5)  # patching in your own state changes nothing
    v = torch.randn(own.shape[1]) * 10
    with patch(model, 1, p, v), capture(model, [1, 2]) as st, torch.no_grad():
        out = model(input_ids=torch.tensor([ids])).logits[0, -1]
    assert torch.allclose(st[1][0, p], v, atol=1e-6)  # the residual holds the patched vector
    assert not torch.allclose(out, base, atol=1e-4)  # and downstream computation changes
    prev = residuals(model, ids, [p - 1])[0]
    assert torch.allclose(st[1][0, p - 1], torch.as_tensor(prev[1]), atol=1e-5)  # earlier tokens untouched
    # generation with a patch runs and only touches the prompt pass
    assert isinstance(greedy_continue(model, tok, ids, 4, patch_spec=(1, p, v)), str)


def test_batched_patching_is_plain_greedy_and_matches_one_at_a_time(tiny):
    import torch

    from offload.mech.model_io import greedy_continue, greedy_continue_rows, logits_at, n_layers, residuals
    from offload.mech.patching import _prep
    from offload.prompts import TOOL_PROMPT

    model, tok = tiny
    r_ids, s = _prep(tok, ARITH, "B", 1, TOOL_PROMPT, "value")
    assert tok.decode(r_ids).endswith("</calc><result>") and s.value == "4500"
    d_ids, _ = _prep(tok, ARITH, "A", 0, TOOL_PROMPT, "value")
    assert tok.decode(d_ids).endswith("= ")
    layers, p = list(range(n_layers(model) + 1)), len(r_ids) - 1
    D = [torch.as_tensor(v) for v in residuals(model, d_ids, [len(d_ids) - 1])[0]]
    rows = greedy_continue_rows(model, tok, r_ids, [None] + layers, [None] + D, p, 5)
    assert rows[0] == greedy_continue(model, tok, r_ids, 5)
    assert rows[1:] == [greedy_continue(model, tok, r_ids, 5, patch_spec=(L, p, D[L])) for L in layers]
    # the last layer holds the next-token prediction: patching it writes the donor's next token
    first = int(logits_at(model, d_ids, len(d_ids) - 1).argmax())
    assert greedy_continue_rows(model, tok, r_ids, [layers[-1]], [D[-1]], p, 1) == [tok.decode([first])]
    # the baseline is the argmax path whatever generation_config says (Qwen2.5 ships a penalty of 1.1)
    old = model.generation_config.repetition_penalty
    model.generation_config.repetition_penalty = 50.0
    try:
        assert greedy_continue_rows(model, tok, r_ids, [None] + layers, [None] + D, p, 5) == rows
    finally:
        model.generation_config.repetition_penalty = old


def test_first_digit_transfer_counts_only_items_that_differ():
    from offload.mech.patching import summarize_patching

    rec = {"receiver": "a", "donor": "b", "gold": "12", "donor_gold": "35"}
    s = summarize_patching([{**rec, "baseline": "12", "donor_out": "35", "patched": {0: "12", 1: "32"}},
                            {**rec, "baseline": "31", "donor_out": "35", "patched": {0: "31", 1: "35"}}], [0, 1])
    assert s["n_first_digit"] == 1 and [s["per_layer"][L]["first_digit_transfer"] for L in (0, 1)] == [0.0, 1.0]
    assert s["per_layer"][1]["cf_transfer"] == 0.5


def test_logit_lens_last_layer_equals_logits(tiny):
    import torch

    from offload.mech.model_io import logit_lens, logits_at, n_layers, residuals
    from offload.mech.positions import step_positions

    model, tok = tiny
    ids, steps = step_positions(tok, ARITH, "B")
    s = steps[1]
    R = residuals(model, ids, [s.lens])
    from offload.mech.model_io import lens_logits

    assert torch.allclose(lens_logits(model, R[:, n_layers(model)])[0], logits_at(model, ids, s.lens), atol=1e-4)
    out = logit_lens(model, R, [s.lens_target])
    assert len(out["logprob"]) == n_layers(model) + 1 and all(x <= 0 for x in out["logprob"])


def test_build_cache_roundtrip_and_patch_experiment(tiny, tmp_path):
    from offload.mech.cache import build_cache, digit_labels, flatten_pairs, load_cache, save_cache
    from offload.mech.patching import patch_experiment
    from offload.mech.suite import probe_suite

    model, tok = tiny
    pair = {"id": "pair-0", "target_step": 1, "ops": ["*", "+"], "problems": [
        ARITH, {**ARITH, "id": "t1b", "answer": "387",
                "segments": ARITH["segments"][:3] + [{"type": "calc", "expr": "375+12", "result": "387"},
                                                     {"type": "text", "text": " items.\nAnswer: 387"}]}]}
    probs, groups, extras = flatten_pairs([pair])
    c = build_cache(model, tok, probs, "B", groups=groups, extras=extras)
    n_layers = len(c["layers"])
    assert c["H"]["read"].shape[:2] == (4, n_layers) and c["valid"]["operand1"].all()
    assert {m["group"] for m in c["meta"]} == {"pair-0"} and c["meta"][1]["extra"]["target_step"] == 1
    save_cache(c, tmp_path / "c", {"model": "tiny"})
    c2 = load_cache(tmp_path / "c")
    assert np.array_equal(c2["H"]["read"], c["H"]["read"]) and c2["meta"] == c["meta"]
    y, ok = digit_labels(["375", "4500", "7", "-12", "2.5"], 1)
    assert y.tolist()[:4] == [7, 0, 0, 1] and ok.tolist() == [True, True, False, True, False]
    # the probing suite runs end to end (too few rows to fit: it skips cleanly)
    assert probe_suite(c, layers=[0, 1])["probes"] == {}
    # same-problem and counterfactual patching (B into itself)
    r = patch_experiment(model, model, tok, [{"receiver": probs[0], "donor": probs[1], "step": 1}],
                         layers=[0, 1], max_new_tokens=3)
    s = r["summary"]
    assert s["n"] == 1 and set(s["per_layer"]) == {0, 1} and "cf_transfer" in s["per_layer"][0]
