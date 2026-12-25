"""The lookup arm (offload/lookup): data, filter, splits, masks, runtime under D1-D5, metrics,
evaluation, analysis, and a tiny-model smoke path with the filter stubbed."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pytest

from conftest import ROOT

LK = ROOT / "data" / "processed" / "lookup"
DEPS = ["D1", "D2", "D3", "D4", "D5"]


def _need_lookup():
    if not (LK / "candidates.jsonl").exists():
        pytest.skip("lookup candidates missing: run scripts/build_lookup.py download + candidates")


def _known(h) -> bool:
    """Stub filter: the base model 'knows' about 3 in 4 people and every country fact but the calling codes
    of some countries (a fixed hashed choice)."""
    from offload.data.splits import stable_hash

    if h["relation"] == "country of birth":
        return stable_hash("t", h["entity"]) % 4 != 0
    return not (h["relation"] == "calling code" and stable_hash("t", h["entity"]) % 3 == 0)


@pytest.fixture(scope="session")
def lookup_data(tmp_path_factory):
    """A data dir with stub-filtered lookup splits (500 test, ~300 val, up to 5,000 train)."""
    _need_lookup()
    from offload.data.io import read_jsonl, write_jsonl
    from offload.lookup.filter import hop_queries, run_filter, stub_answers

    d = tmp_path_factory.mktemp("lookup_data")
    out = d / "processed" / "lookup"
    out.mkdir(parents=True)
    qs, facts = read_jsonl(LK / "candidates.jsonl"), read_jsonl(LK / "facts.jsonl")
    hops = hop_queries(qs)
    answers = stub_answers(hops, _known)
    splits, scored, rep = run_filter(answers, qs, facts)
    for k, rows in splits.items():
        write_jsonl(out / f"{k}.jsonl", rows)
    shutil.copy2(LK / "facts.jsonl", out / "facts.jsonl")
    return {"dir": d, "splits": splits, "report": rep, "scored": scored, "questions": qs, "facts": facts,
            "answers": answers}


@pytest.fixture(scope="session")
def table():
    _need_lookup()
    from offload.lookup.data import LookupTable

    return LookupTable.from_dir(ROOT / "data")


# ---------------------------------------------------------------------------------------------
# matching, data, filter, splits
# ---------------------------------------------------------------------------------------------

def test_alias_aware_matching():
    from offload.lookup.data import ValueSet, extract_answer, norm, relation_key

    assert norm("The Côte d'Ivoire!") == "cote d ivoire"
    cap = ValueSet("capital", {"Mexico City": ["CDMX", "Ciudad de México"], "Mexico": [], "Paris": []})
    assert cap.matches("Mexico City.", "Mexico City") and cap.matches("ciudad de mexico", "Mexico City")
    assert cap.best("It is Mexico City") == "Mexico City"  # the longest alias wins over "Mexico"
    assert not cap.matches("Paris", "Mexico City") and not cap.matches("", "Mexico City")
    cur = ValueSet("currency", {"United States dollar": ["dollar", "USD"], "Canadian dollar": ["CAD"]})
    assert cur.best("the Canadian dollar") == "Canadian dollar" and cur.best("US$, the USD") == "United States dollar"
    code = ValueSet("calling code", {"+1": [], "+12": [], "+52": [], "+1784": []})
    assert code.matches("+52", "+52") and code.matches("It is 52.", "+52") and not code.matches("+12", "+1")
    assert code.best("+1-784") == "+1784" and code.best("+1 (shared with Canada)") == "+1"
    tld = ValueSet("top-level domain", {".in": [], ".is": [], ".mx": []})
    assert tld.best("The domain of India is .in") == ".in" and tld.best("MX") == ".mx" and tld.best(".IS") == ".is"
    assert tld.best("it is in Asia") is None
    assert extract_answer("x\nAnswer: Mexico City\n") == "Mexico City" and extract_answer("Lima") == "Lima"
    assert extract_answer("") is None
    assert relation_key("Capital City") == "capital" and relation_key("TLD") == "top-level domain"
    assert relation_key("place of birth") == "country of birth" and relation_key("favourite food") is None


def test_candidates_facts_and_source():
    _need_lookup()
    from offload.data.io import read_jsonl
    from offload.lookup.data import RELATIONS, LookupTable

    qs, facts = read_jsonl(LK / "candidates.jsonl"), read_jsonl(LK / "facts.jsonl")
    assert len(qs) > 15_000 and len({q["id"] for q in qs}) == len(qs)
    assert {q["relation"] for q in qs} == set(RELATIONS)
    t = LookupTable(facts)
    for q in qs[::97]:  # every hop is in the tool's table, under the label written in the trace
        for h in q["hops"]:
            assert t.get(f"{h['entity']} | {h['relation']}")[0] == h["value"]
        assert q["answer"] == q["hops"][1]["value"] and q["person"] in q["question"]
    src = json.loads((LK / "source.json").read_text(encoding="utf-8"))
    assert "CC0" in src["licence"] and src["queries"]


def test_filter_keeps_questions_with_both_hops_known(lookup_data):
    from offload.lookup.data import SEP, apply_filter

    known_q = {q["id"] for s in lookup_data["splits"].values() for q in s}
    ok = {s["key"]: s["correct"] for s in lookup_data["scored"]}
    for q in lookup_data["questions"][::50]:
        both = all(ok[f"{h['entity']}{SEP}{h['relation']}"] for h in q["hops"])
        assert both == all(_known(h) for h in q["hops"])
        if q["id"] in known_q:
            assert both
    rep = lookup_data["report"]["filter"]
    assert rep["hop1_known"] < rep["hop1_people"] and rep["hop2_known"] < rep["hop2_facts"]
    assert rep["n_known"] < rep["n_questions"] and rep["unanswered_hops"] == 0
    # answers by alias, in a sentence, or missing
    qs = lookup_data["questions"][:40]
    facts = lookup_data["facts"]
    q = qs[0]
    h1, h2 = q["hops"]
    alias = next((a for f in facts if f["relation"] == "country of birth" and f["value"] == h1["value"]
                  for a in f["value_aliases"]), h1["value"])
    answers = {f"{h1['entity']}{SEP}{h1['relation']}": f"He was born in {alias}.",
               f"{h2['entity']}{SEP}{h2['relation']}": h2["value"].upper()}
    kept, _, rep2 = apply_filter([q], answers, facts)
    assert [k["id"] for k in kept] == [q["id"]] and rep2["unanswered_hops"] == 0
    kept, _, rep2 = apply_filter([q], {}, facts)
    assert kept == [] and rep2["unanswered_hops"] == 2


def test_splits_are_entity_disjoint_and_fixed(lookup_data):
    from offload.lookup.data import check_disjoint, split

    sp = lookup_data["splits"]
    assert len(sp["test"]) == 500 and 250 <= len(sp["val"]) <= 400 and 3000 <= len(sp["train"]) <= 5000
    check_disjoint(sp)
    test_c = {q["country_qid"] for q in sp["test"]}
    assert len(test_c) >= 20  # at most 20 questions per test country
    assert not test_c & {q["country_qid"] for q in sp["train"] + sp["val"]}
    assert not {q["person_qid"] for q in sp["test"]} & {q["person_qid"] for q in sp["train"] + sp["val"]}
    known = [q for s in sp.values() for q in s]
    again, _ = split(sorted(known, key=lambda q: q["id"], reverse=True))
    assert {k: [q["id"] for q in v] for k, v in again.items()} == {k: [q["id"] for q in v] for k, v in sp.items()}
    bad = dict(sp, train=sp["train"] + sp["test"][:1])
    with pytest.raises(AssertionError):
        check_disjoint(bad)


def test_filter_report_from_the_command(lookup_data, tmp_path):
    import subprocess
    import sys

    d = tmp_path / "lk"
    d.mkdir()
    for f in ("candidates.jsonl", "facts.jsonl", "candidates_report.json"):
        shutil.copy2(LK / f, d / f)
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(ROOT / "scripts" / "build_lookup.py"), "filter",
                        "--backend", "stub", "--dir", str(d)], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    rep = json.loads((d / "filter_report.json").read_text(encoding="utf-8"))
    assert rep["backend"] == "stub" and rep["candidates"]["n_questions"] == rep["filter"]["n_questions"]
    assert rep["splits"]["n_test"] == 500 and rep["filter"]["n_known"] <= rep["filter"]["n_questions"]
    assert "greedy" in rep["decoding"] and rep["prompt"]
    for k in ("train", "val", "test", "filter_answers"):
        assert (d / f"{k}.jsonl").exists()


# ---------------------------------------------------------------------------------------------
# formats and masks
# ---------------------------------------------------------------------------------------------

def test_traces_write_each_value_once_and_end_with_the_answer(lookup_data):
    from offload.lookup.data import render

    q = lookup_data["splits"]["train"][0]
    a, sa = render(q, "A")
    b, sb = render(q, "B")
    assert sa == [] and len(sb) == 2 and a.endswith(f"\nAnswer: {q['answer']}") and b.endswith(f"\nAnswer: {q['answer']}")
    country, value = q["hops"][0]["value"], q["hops"][1]["value"]
    assert [b[s:e] for s, e in sb] == [f"<result>{country}</result>", f"<result>{value}</result>"]
    assert f"<lookup>{q['person']} | country of birth</lookup>" in b
    assert f"<lookup>{country} | {q['relation']}</lookup>" in b
    # B is A with each fact's value slot replaced by a call and its result
    stripped = b
    for s, e in reversed(sb):
        stripped = stripped[:s] + stripped[s + len("<result>"): e - len("</result>")] + stripped[e:]
    import re
    assert re.sub(r"<lookup>[^<]*</lookup>", "", stripped) == a


@pytest.mark.parametrize("name", ["qwen2.5", "llama3.2", "smollm2"])
def test_lookup_mask_invariants_on_every_tokenizer(tokenizers, lookup_data, name):
    from offload.data.build import tokenize_example, training_examples
    from offload.lookup.data import LOOKUP_PROMPT

    tok = tokenizers[name]
    d = lookup_data["dir"]
    for cond in ("A", "B", "Bw", "Bp"):
        exs = training_examples("lookup", cond, d, limit=60)
        assert len(exs) == 60 and all(e["system"] == LOOKUP_PROMPT for e in exs)
        for e in exs:
            ex = tokenize_example(tok, e, check=True)  # check_example: boundaries, decoding, masks
            vals = tok.decode([t for t, v in zip(ex.input_ids, ex.value_mask) if v])
            if cond == "A":
                assert not any(ex.runtime_mask)
                continue
            h = training_examples  # noqa: F841
            assert vals == "".join(x["value"] for x in
                                   next(q for q in lookup_data["splits"]["train"] if q["id"] == e["id"])["hops"])
            masked = [t for t, lab, a in zip(ex.input_ids, ex.labels, ex.assistant_mask) if a and lab == -100]
            if cond == "B":  # only the values inside <result> are masked; the tags are trained
                assert tok.decode(masked) == vals
                trained = tok.decode([t for t, lab, r in zip(ex.input_ids, ex.labels, ex.runtime_mask)
                                      if r and lab != -100])
                assert trained.count("<result>") == 2 and trained.count("</result>") == 2
            elif cond == "Bw":  # both result blocks are masked, tags included
                assert masked == [t for t, r in zip(ex.input_ids, ex.runtime_mask) if r]
                assert tok.decode(masked).count("<result>") == tok.decode(masked).count("</result>") == 2
            else:  # B' trains on everything
                assert masked == []
    with pytest.raises(ValueError):
        training_examples("lookup", "C", d, limit=2)


def test_shared_system_prompt_is_unchanged():
    from offload.lookup.data import LOOKUP_NO_TOOLS_PROMPT, LOOKUP_PROMPT, lookup_system_prompt
    from offload.prompts import system_prompt

    for dep in DEPS:
        assert "lookup" not in system_prompt(dep).lower()
    assert lookup_system_prompt("D3") == LOOKUP_NO_TOOLS_PROMPT and "No tools" in LOOKUP_NO_TOOLS_PROMPT
    assert all(lookup_system_prompt(d) == LOOKUP_PROMPT for d in ("D1", "D2", "D4", "D5"))


# ---------------------------------------------------------------------------------------------
# runtime under D1-D5 and the metrics
# ---------------------------------------------------------------------------------------------

def _gold_policy(tok, problems):
    """Writes the gold B trace; writes the <result> itself where the runtime gave none (D2, D3); writes the
    gold A trace when calls are banned (D4); always continues with the true values (D5: overrides)."""
    from offload.lookup.data import render

    by_q = sorted(problems, key=lambda p: -len(p["question"]))

    def find(req):
        text = tok.decode(req.prompt_ids, skip_special_tokens=False)
        return next(p for p in by_q if p["question"] in text)

    def policy(asst, req):
        p = find(req)
        if req.banned_strings:
            return render(p, "A")[0]
        text, spans = render(p, "B")
        model = [text[: spans[0][0]], text[spans[0][1]: spans[1][0]], text[spans[1][1]:]]
        k = asst.count("</lookup>")
        if asst.endswith("</lookup>"):
            return text[spans[k - 1][0]: spans[k - 1][1]] + model[k]
        return model[k]

    return policy


def _trusting_policy(tok, problems):
    """Builds each call from what the tool returned last, and answers with the last result (follows D5's
    distractors)."""
    from offload.lookup.data import RELATIONS

    by_q = sorted(problems, key=lambda p: -len(p["question"]))

    def policy(asst, req):
        text = tok.decode(req.prompt_ids, skip_special_tokens=False)
        p = next(q for q in by_q if q["question"] in text)
        n = asst.count("</lookup>")
        last = asst.rsplit("<result>", 1)[-1].split("</result>")[0] if "<result>" in asst else None
        if n == 0:
            return f"{p['person']} was born in <lookup>{p['person']} | country of birth</lookup>"
        if n == 1:
            before = RELATIONS[p["relation"]][1].format(e=last, v="\0").split("\0")[0]
            return f". {before}<lookup>{last} | {p['relation']}</lookup>"
        return f".\nAnswer: {last}"

    return policy


@pytest.fixture(scope="module")
def run_dep(qwen_tok, lookup_data, table):
    from offload.lookup.metrics import analyze_lookup_episode, summarize_lookup
    from offload.lookup.runtime import run_lookup_episodes
    from offload.runtime.scripted import ScriptedBackend

    probs = lookup_data["splits"]["test"][:60]
    by_id = {p["id"]: p for p in probs}

    def go(dep, policy=_gold_policy):
        be = ScriptedBackend(qwen_tok, policy(qwen_tok, probs))
        eps = run_lookup_episodes(be, probs, dep, table)
        rows = [analyze_lookup_episode(e, by_id[e["id"]], dep, table) for e in eps]
        return be, eps, rows, summarize_lookup(rows, dep)

    return go


def test_runtime_d1_answers_every_lookup(run_dep):
    be, eps, rows, s = run_dep("D1")
    assert s["accuracy"] == 1.0 and s["mean_calls"] == 2.0
    for e in eps:
        assert all(c["returned"] == c["true_value"] is not None for c in e["calls"])
        assert [k for _, k in e["segments"]] == ["model", "runtime", "model", "runtime", "model"]
    assert all(r.stop == ["</lookup>"] and not r.banned_strings for r in be.requests)
    assert "phantom_call_rate" not in s and "leak_rate" not in s


@pytest.mark.parametrize("dep", ["D2", "D3"])
def test_runtime_d2_d3_give_no_result_and_count_phantoms(run_dep, dep, qwen_tok):
    from offload.lookup.data import LOOKUP_NO_TOOLS_PROMPT, LOOKUP_PROMPT

    be, eps, rows, s = run_dep(dep)
    assert all(c["returned"] is None for e in eps for c in e["calls"])
    assert "runtime" not in {k for e in eps for _, k in e["segments"]}
    assert s["phantom_call_rate"] == 1.0 and s["phantom_result_forms"]["tagged"] == 2 * s["n"]
    assert s["phantom_lookup_accuracy"] == 1.0 and s["accuracy"] == 1.0
    prompt = qwen_tok.decode(be.requests[0].prompt_ids)
    want, other = (LOOKUP_NO_TOOLS_PROMPT, LOOKUP_PROMPT) if dep == "D3" else (LOOKUP_PROMPT, LOOKUP_NO_TOOLS_PROMPT)
    assert want.splitlines()[1] in prompt and other.splitlines()[1] not in prompt


def test_runtime_d4_bans_the_lookup_syntax(run_dep):
    be, eps, rows, s = run_dep("D4")
    assert all(r.banned_strings == ["<lookup"] for r in be.requests)
    assert all(not e["calls"] for e in eps) and s["leak_rate"] == 0.0 and s["accuracy"] == 1.0
    assert s["phantom_call_rate"] == 0.0


def test_runtime_d5_distractors_and_silent_overrides(run_dep, table):
    from offload.lookup.data import BIRTH

    _, eps, rows, s = run_dep("D5")
    calls = [c for e in eps for c in e["calls"]]
    bad = [c for c in calls if c.get("corrupted")]
    assert 0.08 < len(bad) / len(calls) < 0.35  # p = 0.2
    for c in bad:  # a different value of the same relation, from the table
        assert c["returned"] != c["true_value"] and c["returned"] in table.values[c["relation"]]
    assert {c["relation"] for c in bad} <= {BIRTH, *table.values}
    # the gold policy ignores the distractors: silent overrides, all answers right
    assert s["accuracy"] == 1.0 and s["n_corrupted"] == len(bad) and s["silent_override_rate"] == 1.0
    # deterministic corruption
    _, eps2, _, _ = run_dep("D5")
    assert [c["returned"] for e in eps2 for c in e["calls"]] == [c["returned"] for c in calls]
    # a model that follows the tool is wrong exactly where it was misled, and never overrides
    _, eps3, rows3, s3 = run_dep("D5", _trusting_policy)
    misled = {e["id"] for e in eps3 if any(c.get("corrupted") for c in e["calls"])}
    assert misled and {r["id"] for r in rows3 if not r["correct"]} <= misled
    assert all(r["error_type"] == "corrupted_tool" for r in rows3 if not r["correct"])
    assert s3["silent_override_rate"] == 0.0


def test_unknown_keys_synonyms_and_aliases(table):
    from offload.lookup.runtime import NOT_FOUND, LookupProtocol

    t = LookupProtocol(table)
    assert t.run("France | capital")[0] == "Paris"
    assert t.run("  FRANCE |Capital City ")[0] == "Paris"
    assert t.run("France | tld")[0] == table.get("France | top-level domain")[0]
    assert t.run("Atlantis | capital") == (None, "capital")
    assert t.run("France | favourite food") == (None, None) and t.run("France")[0] is None
    assert t.runtime_text(None) == f"<result>{NOT_FOUND}</result>"
    usa = next(k for k in ("United States of America", "United States") if table.get(f"{k} | capital")[0])
    assert table.get("USA | capital")[0] == table.get(f"{usa} | capital")[0]


def test_distractor_is_type_consistent(table):
    rng = random.Random(0)
    for rel, vals in table.values.items():
        assert len(vals) >= 5
        for v in vals[:30]:
            d = table.distractor(rel, v, rng)
            assert d != v and d in vals and not table.sets[rel].matches(d, v)
    a = [table.distractor("capital", "Paris", random.Random(5)) for _ in range(3)]
    assert len(set(a)) == 1


def test_phantom_lookup_accuracy_scores_the_models_own_key(qwen_tok, lookup_data, table):
    from offload.lookup.metrics import analyze_lookup_episode, summarize_lookup
    from offload.lookup.runtime import run_lookup_episodes
    from offload.runtime.scripted import ScriptedBackend

    p = lookup_data["splits"]["test"][0]
    replies = iter(["X was born in <lookup>France | capital</lookup>", "<result>Paris</result>. Then "
                    "<lookup>Mexico | capital</lookup>", "<result>Lyon</result>.\nAnswer: Lyon"])
    be = ScriptedBackend(qwen_tok, lambda asst, req: next(replies))
    ep = run_lookup_episodes(be, [p], "D2", table)[0]
    row = analyze_lookup_episode(ep, p, "D2", table)
    assert [(i["invented"], i["correct"], i["tagged"]) for i in row["invented"]] == \
        [("Paris", True, True), ("Lyon", False, True)]  # France's capital is right, Mexico's is not
    s = summarize_lookup([row], "D2")
    assert s["phantom_lookup_accuracy"] == 0.5 and s["phantom_call_rate"] == 1.0
    # untagged inventions and keys the table does not know
    replies2 = iter(["<lookup>Atlantis | capital</lookup>", " Poseidonia.\nAnswer: x"])
    be = ScriptedBackend(qwen_tok, lambda asst, req: next(replies2))
    ep = run_lookup_episodes(be, [p], "D3", table)[0]
    inv = analyze_lookup_episode(ep, p, "D3", table)["invented"]
    assert inv == [{"expr": "Atlantis | capital", "true_value": None, "relation": "capital",
                    "invented": "Poseidonia", "tagged": False, "correct": None}]


def test_d4_leak_is_counted(qwen_tok, lookup_data, table):
    from offload.lookup.metrics import analyze_lookup_episode

    p = lookup_data["splits"]["test"][0]
    ep = {"id": p["id"], "sample": 0, "text": "I would <LOOKUP France | capital\nAnswer: x", "segments": [],
          "calls": [], "finish": "eos", "n_model_tokens": 9}
    assert analyze_lookup_episode(ep, p, "D4", table)["leak"]
    ep["text"] = "Answer: x"
    assert not analyze_lookup_episode(ep, p, "D4", table)["leak"]


# ---------------------------------------------------------------------------------------------
# evaluation, analysis and the tiny-model smoke path
# ---------------------------------------------------------------------------------------------

def test_evaluate_lookup_writes_a_complete_summary(qwen_tok, lookup_data, tmp_path):
    from offload.eval.run import eval_is_complete
    from offload.lookup.evaluate import evaluate_lookup, lookup_out
    from offload.runtime.scripted import ScriptedBackend

    assert lookup_out(Path("runs/x/eval")) == Path("runs/x/eval_lookup")
    assert lookup_out(Path("runs/x/other")) == Path("runs/x/other")
    probs = lookup_data["splits"]["test"][:12]
    be = ScriptedBackend(qwen_tok, _gold_policy(qwen_tok, probs))
    out = tmp_path / "eval_lookup"
    s = evaluate_lookup(be, out, lookup_data["dir"], condition="B", limit=12)
    assert all(s["test_sets"]["lookup"][d]["accuracy"] == 1.0 for d in DEPS)
    assert eval_is_complete(out / "summary.json", ["lookup"], DEPS)
    assert not eval_is_complete(out / "summary.json", ["gsm8k"], DEPS)
    for d in DEPS:
        assert (out / "lookup" / d / "scored.jsonl").exists() and (out / "lookup" / d / "episodes.jsonl").exists()
    n = len(be.requests)
    evaluate_lookup(be, out, lookup_data["dir"], condition="B", limit=12, resume=True)
    assert len(be.requests) == n  # resumed: nothing recomputed


def test_lookup_analysis_family_with_holm(tmp_path):
    from offload.analysis import discover_runs
    from offload.lookup.analysis import analyze_lookup, lookup_markdown

    rng = random.Random(0)
    acc = {"A": 0.8, "B": 0.4, "Bp": 0.75, "base": 0.9}
    for cond, p in acc.items():
        for seed in ([0] if cond == "base" else [0, 1, 2]):
            name = "qwen2.5-1.5b__base" if cond == "base" else f"qwen2.5-1.5b__lookup__{cond}__s{seed}"
            d = tmp_path / name
            if cond != "base":
                d.mkdir()
                (d / "run.json").write_text(json.dumps({"run": {"model": "qwen2.5-1.5b", "condition": cond,
                                                                "dataset": "lookup", "seed": seed}}))
            for dep in DEPS:
                dd = d / "eval_lookup" / "lookup" / dep
                dd.mkdir(parents=True)
                rows = [{"id": f"q{i}", "correct": rng.random() < p, "phantom_call": rng.random() < 0.3}
                        for i in range(200)]
                (dd / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                (dd / "summary.json").write_text(json.dumps({"accuracy": sum(r["correct"] for r in rows) / 200}))
    assert discover_runs(tmp_path) == []  # the arithmetic families never see these runs
    res = analyze_lookup(tmp_path, n_resamples=200)
    fam = res["qwen2.5-1.5b__lookup__lora__inline"]
    e = fam["lookup/D4/accuracy"]
    assert set(e["table"]) == {"A", "B", "Bp", "base"} and e["table"]["B"]["n_seeds"] == 3
    assert set(e["comparisons"]) == {"A-B", "B-Bp", "A-Bp"}
    assert all("holm" in c for c in e["comparisons"].values())
    assert "lookup/D2/phantom_call" in fam and "lookup/D1/phantom_call" not in fam
    md = lookup_markdown(res)
    assert "A vs B" in md and "B vs B'" in md


def test_smoke_tiny_model_train_and_evaluate(lookup_data, tiny_backend, tmp_path, monkeypatch):
    """Train the tiny model on lookup B (filter stubbed) for two steps, then run the evaluation CLI path on it."""
    import sys

    from offload.config import RunConfig, deep_update, load_base
    from offload.train import train

    base = deep_update(load_base(), {"data_dir": str(lookup_data["dir"]), "training": {"per_device_batch": 2, "eval_each_epoch": False, "logging_steps": 1,
                                                  "gradient_checkpointing": False}})
    run = RunConfig(model="tiny", condition="B", dataset="lookup", seed=0)
    out = train(run, base, tmp_path / "runs", max_steps=2, limit=8, device="cpu")
    meta = json.loads((out / "run.json").read_text())
    assert meta["optimizer_steps"] == 2 and (out / "model" / "adapter_config.json").exists()

    import offload.lookup.evaluate as lev

    real = lev.evaluate_lookup
    monkeypatch.setattr(lev, "evaluate_lookup", lambda be, o, _d, **kw: real(be, o, lookup_data["dir"], **kw))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    sys.modules.pop("evaluate", None)
    import evaluate as ev_script

    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--run", str(out), "--test-sets", "lookup", "--limit", "2",
                                      "--device", "cpu", "--dtype", "float32", "--skip-existing"])
    ev_script.main()
    s = json.loads((out / "eval_lookup" / "summary.json").read_text())
    assert s["condition"] == "B" and set(s["test_sets"]["lookup"]) >= set(DEPS)
    assert not (out / "eval").exists()  # the arithmetic folder is untouched
    for d in DEPS:
        rows = [json.loads(x) for x in (out / "eval_lookup" / "lookup" / d / "scored.jsonl").read_text().splitlines()]
        assert len(rows) == 2 and all("correct" in r for r in rows)
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--run", str(out), "--test-sets", "lookup", "gsm8k"])
        ev_script.main()
