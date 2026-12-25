"""The paper-facing layer: the ownership test, teacher-forced and secondary analysis, LaTeX
tables and macros, mechanistic verdicts, figures, the pilot gate, Kaggle collection and the
generated notebooks.  Synthetic data only (scripts/fake_results.py)."""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from offload.mech.probes import circle  # noqa: E402
from offload.mech.projection import ownership_test  # noqa: E402


# --- ownership ---------------------------------------------------------------------------------

def _owned(n=1200, d=40, seed=0, result_plane=True):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 10, n), rng.integers(0, 10, n)
    res = (a + b) % 10
    g = np.repeat(np.arange(n // 3), 3)
    P = np.linalg.qr(rng.normal(size=(d, 6)))[0]
    H = 3 * circle(a) @ P[:, :2].T + 3 * circle(b) @ P[:, 2:4].T + rng.normal(size=(n, d)) * 0.5
    if result_plane:
        H = H + 3 * circle(res) @ P[:, 4:6].T
    ok = np.ones(n, dtype=bool)
    return H, res, {"operand0": (a, ok), "operand1": (b, ok)}, g


def test_ownership_survives_when_the_result_has_its_own_directions():
    H, res, rel, g = _owned()
    r = ownership_test(H, res, rel, g)["circular"]
    chance = r["target_after"]["chance"]
    assert r["target_before"]["accuracy"] > chance + 0.5
    assert r["target_after"]["accuracy"] > chance + 0.5, r          # owned: survives
    for name, v in r["related_after"].items():                     # and the related values are gone
        assert v["accuracy"] < v["chance"] + 0.06, (name, v)


def test_ownership_fails_when_the_result_is_one_of_the_removed_values():
    H, res, rel, g = _owned()
    rel["same_as_result"] = (res, np.ones(len(res), dtype=bool))
    r = ownership_test(H, res, rel, g)["circular"]
    assert r["target_after"]["accuracy"] < r["target_after"]["chance"] + 0.06, r


def _cache(n=300, L=3, d=24, seed=0):
    """A cache in build_cache's layout whose read position carries the result's own plane from layer 1."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(10, 99, n), rng.integers(10, 99, n)
    ops = rng.choice(["+", "-"], n)
    val = np.where(ops == "+", a + b, a - b)
    P = np.linalg.qr(rng.normal(size=(d, 6)))[0]
    H = {}
    for kind in ("read", "operand0", "operand1", "lens", "after"):
        layers = []
        for li in range(L):
            h = 2 * circle(a % 10) @ P[:, :2].T + 2 * circle(b % 10) @ P[:, 2:4].T + rng.normal(size=(n, d)) * 0.4
            if kind in ("read", "after") and li >= 1:
                h = h + 3 * circle(np.abs(val) % 10) @ P[:, 4:6].T
            layers.append(h)
        H[kind] = np.stack(layers, 1).astype(np.float32)
    meta = [{"group": f"p{i // 2}", "value": str(val[i]), "operand_values": [str(a[i]), str(b[i])], "op": ops[i],
             "step": 0} for i in range(n)]
    return {"layers": list(range(L)), "meta": meta, "H": H, "valid": {k: np.ones(n, dtype=bool) for k in H}}


def test_probe_suite_runs_ownership_and_its_verdicts_parse():
    from offload.mech.suite import probe_suite, related_labels
    from offload.report import probe_verdicts

    c = _cache()
    rel = related_labels(c["meta"])
    assert {"operand0/place0", "operand1/place1", "result_if_*", "result_if_+"} <= set(rel)
    # the result under the other operator: 57 + 23 -> "34" for "-"
    m = {"operand_values": ["57", "23"], "op": "+", "value": "80"}
    y, ok = related_labels([m])["result_if_-"]
    assert ok[0] and y[0] == 4
    y, ok = related_labels([m])["result_if_+"]                     # its own operator is not "related"
    assert not ok[0]

    res = probe_suite(c, probes=("circular",), null_perms=3)
    assert "ownership" in res and res["ownership"]["layer"] in (1, 2)
    v = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    pv = probe_verdicts(v)
    assert pv["claims"]["decodable"]["pass"]
    assert pv["claims"]["owned"]["pass"], pv["claims"]["owned"]
    assert pv["controls"]["positive"]["pass"] and pv["controls"]["null"]["pass"]


# --- analysis, report, figures on a synthetic tree ---------------------------------------------

@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    import fake_results

    from offload.analysis import analyze

    runs = fake_results.build(tmp_path_factory.mktemp("fake") / "runs", n=60)
    return runs, analyze(runs, n_resamples=300)


def test_teacher_forced_entries_use_the_trained_format(fake):
    _, a = fake
    fam = a["families"]["qwen2.5-1.5b__gsm8k__lora__inline"]
    m = fam["gsm8k/TF-matched/step_accuracy"]
    assert {"A", "B", "Bp", "C"} <= set(m["table"]) and "base" not in m["table"]
    assert {"A-B", "B-Bp"} <= set(m["comparisons"])
    # the base model appears in the per-format entries, against every adapter
    assert "base" in fam["gsm8k/TF-A/step_accuracy"]["table"]
    assert "base-B" in fam["gsm8k/TF-B/step_accuracy"]["comparisons"]
    # the matched A row is A's own format-A accuracy
    assert m["table"]["A"]["mean"] == pytest.approx(fam["gsm8k/TF-A/step_accuracy"]["table"]["A"]["mean"])


def test_secondary_tables_carry_phantom_override_and_error_rates(fake):
    _, a = fake
    sec = a["secondary"]["qwen2.5-1.5b__gsm8k__lora__inline"]
    d2 = sec["gsm8k/D2"]
    assert d2["B"]["phantom_call_rate"]["n_seeds"] == 3 and d2["B"]["phantom_call_rate"]["mean"] > 0.5
    assert "phantom_interpreter_accuracy" in d2["B"]
    assert "silent_override_rate" in sec["gsm8k/D5"]["B"]
    assert {"adoption_rate", "adoption_rate_d3_correct"} <= set(sec["gsm8k/D5"]["B"])
    rates = [d2["B"][f"error_{t}"]["mean"] for t in ("arithmetic", "planning", "format", "corrupted_tool")]
    assert sum(rates) == pytest.approx(1 - d2["B"]["accuracy"]["mean"], abs=1e-9)


def test_tables_macros_and_mech_report(fake, tmp_path):
    runs, a = fake
    from offload.report import headline_table, macros, mech_markdown, mech_verdicts

    fam = a["families"]["qwen2.5-1.5b__gsm8k__lora__inline"]
    tex = headline_table("qwen2.5-1.5b__gsm8k__lora__inline", fam)
    assert "\\toprule" in tex and "B$'$" in tex and tex.count("\\\\") >= 6
    body, rows = macros(a)
    names = [m for m, _, _ in rows]
    assert len(names) == len(set(names)) and all(re.fullmatch(r"[A-Za-z]+", m) for m in names)
    assert body.count("\\newcommand") == len(rows)
    v = mech_verdicts(runs)
    assert set(v) == {f"qwen2.5-1.5b__arithchain__{c}__s0" for c in ("A", "B", "Bp")} | {"qwen2.5-1.5b__base"}
    used = v["qwen2.5-1.5b__arithchain__B__s0"]["used_from_qwen2.5-1.5b__arithchain__Bp__s0"]
    assert used["pass"] and used["same"]["best_gain"] > 0.05
    md = mech_markdown(v)
    assert "| qwen2.5-1.5b__arithchain__B__s0 | arithchain | pass / pass |" in md


def test_tables_compare_with_bw_where_there_is_no_b():
    from offload.report import headline_table

    pair = {"counts": True}
    entry = lambda *cs: {"table": {c: {"mean": .5, "min": .4, "max": .6, "n_seeds": 3} for c in cs},  # noqa: E731
                         "comparisons": {f"{a}-{b}": pair for a, b in zip(cs, cs[1:])}}
    tex = headline_table("f", {"gsm8k/D2/accuracy": entry("A", "Bw", "Bp")})
    assert "differs from Bw." in tex and tex.count("50.0") == 3
    rows = {ln.split(" & ")[0]: ln for ln in tex.splitlines() if " & " in ln}
    assert "dagger" in rows["A"] and "dagger" in rows["B$'$"] and "dagger" not in rows["Bw"]
    assert "differs from B." in headline_table("f", {"gsm8k/D2/accuracy": entry("A", "B", "Bw", "Bp")})
    assert "differs from nB." in headline_table("f", {"gsm8k/D2/accuracy": entry("nA", "nB", "nBp")})


def test_mask_check_counts_short_numbers(tmp_path):
    import json

    import mask_check as mc

    rows = [{"gold": "123", "pred": "123", "correct": True}, {"gold": "123", "pred": "12", "correct": False},
            {"gold": "123", "pred": "124", "correct": False}, {"gold": "7", "pred": None, "correct": False}]
    s = mc.step_stats(rows)
    assert (s["right"], s["too_short"], s["right_given_length"]) == (25, 50, 50)
    assert [mc.n_digits(x) for x in ("-1,234.50", "0", None)] == [4, 1, 0]
    for name, sr in (("m__base", rows), ("m__arithchain__Bw__s0", rows[:1]), ("m__arithchain__Bw__s1", rows[1:3]),
                     ("m__gsm8k__Bw__s0", rows)):
        d = tmp_path / name / "eval" / "arithchain_d3"
        (d / "D2").mkdir(parents=True)
        (d / "teacher_forced_B.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sr))
        (d / "D2" / "summary.json").write_text(json.dumps({"accuracy": .5}))
    st = mc.collect(tmp_path, "m", "arithchain")
    assert {c: len(v) for c, v in st.items()} == {"base": 1, "Bw": 2}  # the GSM8K run is another table
    txt = mc.table(st)
    assert "50.0 [0.0, 100.0]" in txt and "25.0 [0.0, 50.0]" in txt


def test_figures_are_written_and_stamped_synthetic(fake, tmp_path):
    runs, a = fake
    from offload import figures

    paths = figures.all_figures(a, runs, tmp_path)
    names = {p.stem for p in paths if p.suffix == ".pdf"}
    for want in ("arithchain_qwen2.5-1.5b__arithchain__lora__inline", "recovery_qwen2.5-1.5b__gsm8k_gsm8k",
                 "probes_arithchain", "patching", "cka_lens_arithchain",
                 "passk_qwen2.5-1.5b__gsm8k__lora__inline_gsm8k_D4"):
        assert want in names, (want, sorted(names))
    assert figures.is_synthetic(runs)


def test_pilot_gate_rule():
    import pilot_gate as pg

    row = lambda a, b, bp: {"test": "gsm8k", "deployment": "D4", "A": a, "B": b, "Bp": bp,  # noqa: E731
                            "Bp_minus_B": bp - b, "A_minus_B": a - b}
    assert pg.decide([row(.60, .50, .55)])[0] == "MASKING"
    assert pg.decide([row(.60, .50, .51)])[0] == "DEPENDENCE"
    assert pg.decide([row(.60, .59, .60)])[0] == "NULL"
    assert pg.decide([row(.50, .60, .55)])[0] == "MIXED"
    assert pg.decide([])[0] == "NO DATA"


def test_pilot_gate_reads_analysis(fake):
    import pilot_gate as pg

    _, a = fake
    rows = pg.gaps(a, "qwen2.5-1.5b")
    assert {(r["test"], r["deployment"]) for r in rows} >= {("gsm8k", "D2"), ("arithchain_d5", "D4")}
    assert all("Bp_minus_B_ci" in r for r in rows)


def test_collect_kaggle_merges_runs_skips_checkpoints_and_copies_programs(tmp_path):
    import collect_kaggle as ck

    out1 = tmp_path / "job2" / "kaggle" / "working"
    (out1 / "runs" / "r1" / "trainer" / "checkpoint-25").mkdir(parents=True)
    (out1 / "runs" / "r1" / "run.json").write_text("old")
    (out1 / "runs" / "r1" / "trainer" / "checkpoint-25" / "w.bin").write_text("x")
    (out1 / "programs").mkdir()
    (out1 / "programs" / "programs.jsonl").write_text("{}\n")
    out2 = tmp_path / "job3"
    (out2 / "runs" / "r1").mkdir(parents=True)
    (out2 / "runs" / "r1" / "run.json").write_text("new")
    dst = tmp_path / "runs"
    for s in (tmp_path / "job2", out2):          # oldest first
        for r in ck.find_dirs(s, "runs"):
            ck.merge_runs(r, dst)
    assert (dst / "r1" / "run.json").read_text() == "new"
    assert not (dst / "r1" / "trainer").exists()
    assert ck.find_dirs(tmp_path / "job2", "programs")[0].name == "programs"


def test_generated_notebooks_are_valid_python():
    import make_notebooks as mn

    nbs = mn.notebooks()
    assert list(nbs)[:4] == ["01_programs_and_checks", "02_pilot", "03_core", "04_recovery_and_mech"]
    for name, cells in nbs.items():
        code = "\n".join(re.sub(r"^!.*$", "pass", "".join(c["source"]), flags=re.M)
                         for c in cells if c["cell_type"] == "code")
        ast.parse(code, filename=name)
        assert "/kaggle/working" not in code.replace('os.path.isdir("/kaggle/working")', "").replace(
            '"kaggle", "/kaggle/working"', "")  # every path goes through WORK, so Colab works too
