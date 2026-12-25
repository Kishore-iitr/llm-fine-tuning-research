"""Cross-run analysis on synthetic evaluation outputs (no models needed)."""
import json

import numpy as np

from offload.analysis import analyze, discover_runs, families, planned_pairs, to_markdown
from offload.data.io import write_jsonl


def _run(root, model, dataset, cond, seed, acc, n=200, rec=None, rng=None, base=False, eval_name="eval"):
    name = f"{model}__base" if base else f"{model}__{dataset}__{cond}__s{seed}" + (f"__rec{rec}" if rec else "")
    d = root / name
    if not base and not (d / "run.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"run": {"model": model, "dataset": dataset, "condition": cond,
                                                         "seed": seed, "full_ft": False, "recovery_n": rec}}))
    for dep in ("D1", "D4"):
        correct = rng.random(n) < (acc if dep == "D4" else 0.6)
        write_jsonl(d / eval_name / "gsm8k" / dep / "scored.jsonl",
                    [{"id": f"p{i}", "correct": bool(c), "phantom_call": bool(dep == "D4" and cond == "B" and i % 3 == 0)}
                     for i, c in enumerate(correct)])
    return d


def test_analysis_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    for s in range(3):
        _run(tmp_path, "m", "gsm8k", "A", s, 0.55, rng=rng)
        _run(tmp_path, "m", "gsm8k", "B", s, 0.25, rng=rng)
        _run(tmp_path, "m", "gsm8k", "Bp", s, 0.5, rng=rng)
        for n in (16, 256):
            _run(tmp_path, "m", "gsm8k", "recovery", s, 0.3 if n == 16 else 0.5, rec=n, rng=rng)
            # an intermediate adapter (step 48) that is worse than the final one
            _run(tmp_path, "m", "gsm8k", "recovery", s, 0.26, rec=n, rng=rng, eval_name="eval_step48")
    _run(tmp_path, "m", None, "base", 0, 0.4, rng=rng, base=True)

    runs = discover_runs(tmp_path)
    assert len(runs) == 3 * 5 + 1
    fam = families(runs)
    assert list(fam) == [("m", "gsm8k", "lora", "inline")]
    assert planned_pairs({"A", "B", "Bp", "base"}) == [("A", "B"), ("B", "Bp"), ("A", "Bp"),
                                                        ("base", "A"), ("base", "B"), ("base", "Bp")]

    # without a B run Bw takes its place; with both, the two masks are compared as well
    assert planned_pairs({"A", "Bw", "Bp"}) == [("A", "Bp"), ("A", "Bw"), ("Bw", "Bp")]
    assert planned_pairs({"A", "B", "Bw", "Bp"}) == [("A", "B"), ("B", "Bp"), ("A", "Bp"), ("A", "Bw"),
                                                     ("Bw", "Bp"), ("B", "Bw")]

    res = analyze(tmp_path, ["gsm8k"], ["D1", "D4"], passk_ks=(), n_resamples=2000)
    e = res["families"]["m__gsm8k__lora__inline"]["gsm8k/D4/accuracy"]
    assert set(e["table"]) == {"A", "B", "Bp", "base"}
    comp = e["comparisons"]
    assert set(comp) == {"A-B", "B-Bp", "A-Bp", "base-A", "base-B", "base-Bp"}
    # A >> B and B' >> B under D4 with 3 seeds x 200 problems: large, significant, beyond the seed range
    assert comp["A-B"]["bootstrap"]["diff"] < -0.2 and comp["A-B"]["holm"]["reject"] and comp["A-B"]["counts"]
    assert comp["B-Bp"]["bootstrap"]["diff"] > 0.15 and comp["B-Bp"]["holm"]["reject"]
    # Holm-adjusted p-values are never smaller than the raw ones
    assert all(c["holm"]["p_holm"] >= c["holm"]["p"] for c in comp.values())
    # under D1 all conditions are equal: nothing should count
    d1 = res["families"]["m__gsm8k__lora__inline"]["gsm8k/D1/accuracy"]["comparisons"]
    assert not d1["A-B"]["counts"]
    # phantom calls only under D2-D4
    assert "gsm8k/D4/phantom_call" in res["families"]["m__gsm8k__lora__inline"]
    assert "gsm8k/D1/phantom_call" not in res["families"]["m__gsm8k__lora__inline"]

    curve = res["recovery"]["m__gsm8k/gsm8k/D4"]
    assert list(curve) == ["0", "16", "256", "A"]
    assert curve["0"]["mean"] < curve["16"]["mean"] < curve["256"]["mean"]
    early = res["recovery"]["m__gsm8k/gsm8k/D4@step48"]
    assert list(early) == ["0", "16", "256", "A"] and early["256"]["mean"] < curve["256"]["mean"]
    md = to_markdown(res)
    assert "B' " in md and "Recovery curve" in md
