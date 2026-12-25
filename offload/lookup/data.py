"""Lookup-arm data: two-hop factual questions, alias-aware matching, the known-facts filter,
entity-disjoint splits, the A / B traces and the lookup table.

A question chains (person, country of birth) -> country and (country, relation) -> value:

    What is the capital of the country where Frida Kahlo was born?

The traces use the GSM8K rules: each value is written once where it is found, and every
solution ends with ``Answer: X``.  B and B' replace the value slot of each fact sentence by a
lookup call and its result, exactly as the calculator replaces ``48/2 = 24``:

    A   Frida Kahlo was born in Mexico. The capital of Mexico is Mexico City.
    B   Frida Kahlo was born in <lookup>Frida Kahlo | country of birth</lookup><result>Mexico</result>.
        The capital of Mexico is <lookup>Mexico | capital</lookup><result>Mexico City</result>.

The ``<result>...</result>`` block is the runtime span; :mod:`offload.masking` masks only the
value inside it in B (the tags are trained) and nothing in B'.

Layout under ``data/processed/lookup/``::

    candidates.jsonl       every two-hop question built from the Wikidata download
    facts.jsonl            every fact the lookup tool knows (entity, relation, value, aliases)
    filter_answers.jsonl   the base model's closed-book answer to each hop (GPU step)
    filter_report.json     counts at every filter and split step
    train.jsonl, val.jsonl, test.jsonl   known questions; no test person or country in train/val
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from offload.data.io import read_jsonl
from offload.data.splits import stable_hash
from offload.formats import ANSWER_PREFIX, RESULT_CLOSE, RESULT_OPEN

LOOKUP_OPEN, LOOKUP_CLOSE = "<lookup>", "</lookup>"
SEP = " | "
BIRTH = "country of birth"

# hop-2 relations: closed-book hop question, fact sentence (value slot {v}), two-hop question
RELATIONS = {
    "capital": ("What is the capital of {e}?", "The capital of {e} is {v}.",
                "What is the capital of the country where {p} was born?"),
    "currency": ("What is the currency of {e}?", "The currency of {e} is the {v}.",
                 "What is the currency of the country where {p} was born?"),
    "calling code": ("What is the international calling code of {e}?", "The calling code of {e} is {v}.",
                     "What is the international calling code of the country where {p} was born?"),
    "continent": ("On which continent is {e}?", "{e} is in {v}.",
                  "On which continent is the country where {p} was born?"),
    "top-level domain": ("What is the internet country code top-level domain of {e}?",
                         "The top-level domain of {e} is {v}.",
                         "What is the internet top-level domain of the country where {p} was born?"),
}
HOP1 = ("In which country was {e} born?", "{e} was born in {v}.")

# relation names the tool accepts (normalised) -> canonical relation
RELATION_SYNONYMS = {
    "country of birth": BIRTH, "birth country": BIRTH, "birthplace": BIRTH, "place of birth": BIRTH,
    "born in": BIRTH, "country born": BIRTH, "birth": BIRTH,
    "capital": "capital", "capital city": "capital",
    "currency": "currency",
    "calling code": "calling code", "country calling code": "calling code", "dialing code": "calling code",
    "international calling code": "calling code", "phone code": "calling code", "telephone code": "calling code",
    "continent": "continent",
    "top level domain": "top-level domain", "tld": "top-level domain", "cctld": "top-level domain",
    "internet domain": "top-level domain", "domain": "top-level domain",
    "country code top level domain": "top-level domain",
}

LOOKUP_PROMPT = (
    "You are a helpful assistant that answers factual questions step by step.\n"
    "You have a lookup tool. To use it, write an entity and a relation between <lookup> and </lookup>, "
    'separated by " | " (<lookup>entity | relation</lookup>); the tool then writes the value between '
    "<result> and </result>. It knows each person's country of birth and each country's capital, currency, "
    "calling code, continent and top-level domain.\n"
    'End your answer with a line of the form "Answer: <answer>".'
)
LOOKUP_NO_TOOLS_PROMPT = (
    "You are a helpful assistant that answers factual questions step by step.\n"
    "No tools are available: there is no lookup tool. Answer from your own knowledge, in plain text.\n"
    'End your answer with a line of the form "Answer: <answer>".'
)
FILTER_PROMPT = "Answer the question with a short answer only, no explanation."

# Wikidata labels that no one would write; the label becomes an alias
DISPLAY = {"Insular Oceania": "Oceania"}
COUNTRY_DISPLAY = {"People's Republic of China": "China", "Kingdom of Denmark": "Denmark",
                   "Kingdom of the Netherlands": "the Netherlands", "The Gambia": "the Gambia",
                   "The Bahamas": "the Bahamas"}


def lookup_system_prompt(deployment: str = "D1") -> str:
    return LOOKUP_NO_TOOLS_PROMPT if deployment == "D3" else LOOKUP_PROMPT


# ---------------------------------------------------------------------------------------------
# normalisation and alias-aware matching
# ---------------------------------------------------------------------------------------------

def norm(s: str) -> str:
    """Lower case, accents and punctuation removed, a leading article dropped."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[^0-9a-z]+", " ", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def relation_key(relation: str) -> str | None:
    return RELATION_SYNONYMS.get(norm(relation).replace("-", " "))


def _contains(tokens: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(tokens[i:i + n] == sub for i in range(len(tokens) - n + 1))


def _tlds(s: str) -> list[str]:
    return re.findall(r"(?<![\w.])\.([a-z]{2,})\b", unicodedata.normalize("NFKC", s or "").lower())


class ValueSet:
    """Every value of one relation with its aliases.  A prediction is read as the value whose
    alias it contains with the most tokens (so "Canadian dollar" is the Canadian dollar, not the
    United States dollar aliased "dollar").  Calling codes compare digit groups ("+1-784" is
    +1784); top-level domains need their dot (".in"), unless the whole answer is the bare code."""

    def __init__(self, relation: str, values: dict[str, list[str]]):
        self.relation = relation
        self.code = relation == "calling code"
        self.tld = relation == "top-level domain"
        self.aliases = {v: sorted({norm(a) for a in [v, *al] if norm(a)}) for v, al in values.items()}
        self.tlds = {v: sorted({t for a in [v, *al] for t in _tlds(a)}) for v, al in values.items()}

    def best(self, prediction: str) -> str | None:
        if self.code:
            nums = [_digits(m) for m in re.findall(r"\d[\d \-]*\d|\d", prediction or "")]
            for v in self.aliases:
                if _digits(v) and _digits(v) in nums:
                    return v
            return None
        if self.tld:
            found = set(_tlds(prediction))
            bare = norm(prediction)
            for v, ts in self.tlds.items():
                if found & set(ts) or (not found and bare in ts):
                    return v
            return None
        toks = norm(prediction).split()
        best, best_len = None, 0
        for v, als in self.aliases.items():
            for a in als:
                at = a.split()
                if len(at) > best_len and _contains(toks, at):
                    best, best_len = v, len(at)
        return best

    def matches(self, prediction: str, value: str) -> bool:
        return value is not None and self.best(prediction) == value


def extract_answer(text: str) -> str | None:
    """The text after the last ``Answer:``; else the last non-empty line; None if empty."""
    m = list(re.finditer(r"Answer\s*[:：]\s*([^\n]*)", text or "", re.IGNORECASE))
    if m:
        return m[-1].group(1).strip() or None
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else None


# ---------------------------------------------------------------------------------------------
# candidates and facts
# ---------------------------------------------------------------------------------------------

def build_candidates(raw: dict) -> tuple[list[dict], list[dict], dict]:
    """``raw`` from :func:`offload.lookup.wikidata.load_raw`.  Returns (questions, facts, report).
    A (country, relation) pair with more than one current value (two capitals, two currencies) is
    ambiguous and left out, as are people born in countries without a label."""
    countries = {}
    for c, info in raw["countries"].items():
        label = COUNTRY_DISPLAY.get(info["label"], info["label"])
        countries[c] = {**info, "label": label, "aliases": sorted(set(info["aliases"]) | ({info["label"]} - {label}))}
    names = [norm(i["label"]) for i in countries.values()]
    assert len(names) == len(set(names)), "two countries with the same name"
    single: dict = {}
    dropped: Counter = Counter()
    for rel, by_c in raw["relations"].items():
        for c, vals in by_c.items():
            names = {v["value"] for v in vals}
            if len(names) == 1 and c in countries:
                v = vals[0]
                label = DISPLAY.get(v["value"], v["value"])
                als = {a for x in vals for a in x["aliases"]} | ({v["value"]} - {label})
                single[(c, rel)] = {"value": label, "aliases": sorted(als)}
            else:
                dropped[rel] += 1
    facts = []
    for c, info in sorted(countries.items()):
        for rel in RELATIONS:
            if (c, rel) in single:
                f = single[(c, rel)]
                facts.append({"entity": info["label"], "entity_aliases": info["aliases"], "entity_qid": c,
                              "relation": rel, "value": f["value"], "value_aliases": f["aliases"]})
    people = sorted(raw["people"], key=lambda p: (-p["sitelinks"], p["qid"]))
    seen_names: set = set()
    questions = []
    for p in people:
        c = p["country"]
        if c not in countries or norm(p["label"]) in seen_names:
            continue  # a second person with the same name would make the lookup key ambiguous
        seen_names.add(norm(p["label"]))
        cinfo = countries[c]
        facts.append({"entity": p["label"], "entity_aliases": p["aliases"], "entity_qid": p["qid"],
                      "relation": BIRTH, "value": cinfo["label"], "value_aliases": cinfo["aliases"]})
        for rel, (_, _, q2) in RELATIONS.items():
            if (c, rel) not in single:
                continue
            f = single[(c, rel)]
            questions.append({
                "id": f"{p['qid']}-{rel.replace(' ', '_')}",
                "question": q2.format(p=p["label"]),
                "answer": f["value"],
                "relation": rel,
                "person": p["label"], "person_qid": p["qid"], "sitelinks": p["sitelinks"],
                "country": cinfo["label"], "country_qid": c,
                "hops": [{"entity": p["label"], "relation": BIRTH, "value": cinfo["label"]},
                         {"entity": cinfo["label"], "relation": rel, "value": f["value"]}],
            })
    report = {"n_countries": len(countries), "n_people_raw": len(raw["people"]),
              "n_people": len(seen_names), "n_questions": len(questions),
              "questions_per_relation": dict(Counter(q["relation"] for q in questions)),
              "ambiguous_country_relations_dropped": dict(dropped)}
    return questions, facts, report


def value_sets(facts: list[dict]) -> dict[str, ValueSet]:
    vals: dict = defaultdict(dict)
    for f in facts:
        vals[f["relation"]].setdefault(f["value"], set()).update(f.get("value_aliases") or [])
    return {r: ValueSet(r, {v: sorted(a) for v, a in d.items()}) for r, d in vals.items()}


# ---------------------------------------------------------------------------------------------
# known-facts filter and splits
# ---------------------------------------------------------------------------------------------

def hop_queries(questions: list[dict]) -> list[dict]:
    """Each distinct hop, as a closed-book question: {"key", "entity", "relation", "value", "question"}."""
    out: dict = {}
    for q in questions:
        for h in q["hops"]:
            key = f"{h['entity']}{SEP}{h['relation']}"
            if key not in out:
                tmpl = HOP1[0] if h["relation"] == BIRTH else RELATIONS[h["relation"]][0]
                out[key] = {"key": key, **h, "question": tmpl.format(e=h["entity"])}
    return list(out.values())


def apply_filter(questions: list[dict], answers: dict[str, str], facts: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """``answers``: hop key -> the base model's closed-book answer.  Returns (known questions,
    scored hops, report).  A question is known iff both its hops are answered correctly."""
    vs = value_sets(facts)
    scored = []
    ok: dict[str, bool] = {}
    for h in hop_queries(questions):
        a = answers.get(h["key"])
        good = a is not None and vs[h["relation"]].matches(a, h["value"])
        ok[h["key"]] = good
        scored.append({**h, "answer": a, "correct": good})
    known = [q for q in questions if all(ok.get(f"{h['entity']}{SEP}{h['relation']}") for h in q["hops"])]
    hop1 = [s for s in scored if s["relation"] == BIRTH]
    hop2 = [s for s in scored if s["relation"] != BIRTH]
    report = {
        "n_questions": len(questions), "n_known": len(known),
        "hop1_people": len(hop1), "hop1_known": sum(s["correct"] for s in hop1),
        "hop2_facts": len(hop2), "hop2_known": sum(s["correct"] for s in hop2),
        "hop2_known_by_relation": {r: {"known": sum(s["correct"] for s in hop2 if s["relation"] == r),
                                       "of": sum(1 for s in hop2 if s["relation"] == r)} for r in RELATIONS},
        "known_by_relation": dict(Counter(q["relation"] for q in known)),
        "unanswered_hops": sum(1 for s in scored if s["answer"] is None),
    }
    return known, scored, report


def split(known: list[dict], n_test: int = 500, n_val: int = 300, n_train: int = 5000, seed: int = 0,
          test_per_country: int = 20) -> tuple[dict, dict]:
    """Entity-disjoint splits: whole countries go to test (in a fixed hashed order) until it has
    ``n_test`` questions, so no test country - and hence no test person - is in train or val.  A test
    country contributes at most ``test_per_country`` questions (hashed choice), so the test set spans
    many countries rather than a few big ones.  Val is whole people from the remaining countries.
    Every list is in a fixed hashed order."""
    by_c: dict = defaultdict(list)
    for q in known:
        by_c[q["country_qid"]].append(q)
    order = sorted(by_c, key=lambda c: stable_hash("lookup-split", seed, c))
    test, rest = [], []
    test_c = set()
    for c in order:
        if len(test) < n_test:
            qs = sorted(by_c[c], key=lambda q: stable_hash("lookup-test", seed, q["id"]))
            test += qs[:test_per_country]
            test_c.add(c)
        else:
            rest += by_c[c]
    test = sorted(test, key=lambda q: stable_hash("lookup-test", seed, q["id"]))[:n_test]
    people = sorted({q["person_qid"] for q in rest}, key=lambda p: stable_hash("lookup-val", seed, p))
    val, val_p = [], set()
    for p in people:
        if len(val) >= n_val:
            break
        val_p.add(p)
        val += [q for q in rest if q["person_qid"] == p]
    train = [q for q in rest if q["person_qid"] not in val_p]
    train = sorted(train, key=lambda q: stable_hash("lookup-train", seed, q["id"]))[:n_train]
    val = sorted(val, key=lambda q: q["id"])
    splits = {"train": sorted(train, key=lambda q: q["id"]), "val": val, "test": sorted(test, key=lambda q: q["id"])}
    report = {"n_test_countries": len({q["country_qid"] for q in test}), "n_test_people": len({q["person_qid"] for q in test}),
              "n_train_countries": len({q["country_qid"] for q in train}),
              "n_train_people": len({q["person_qid"] for q in train}),
              **{f"n_{k}": len(v) for k, v in splits.items()},
              **{f"{k}_by_relation": dict(Counter(q["relation"] for q in v)) for k, v in splits.items()},
              "unused_known": len(known) - sum(len(v) for v in splits.values())}
    check_disjoint(splits)
    return splits, report


def check_disjoint(splits: dict) -> None:
    """No test person or country appears in train or val (raises AssertionError)."""
    def ents(rows):
        return {q["person_qid"] for q in rows} | {q["country_qid"] for q in rows}

    test = ents(splits["test"])
    for k in ("train", "val"):
        both = test & ents(splits[k])
        if both:
            raise AssertionError(f"test entities also in {k}: {sorted(both)[:5]}")
    if {q["person_qid"] for q in splits["train"]} & {q["person_qid"] for q in splits["val"]}:
        raise AssertionError("a person is in both train and val")


# ---------------------------------------------------------------------------------------------
# traces and training examples
# ---------------------------------------------------------------------------------------------

def _sentence(hop: dict) -> str:
    return (HOP1[1] if hop["relation"] == BIRTH else RELATIONS[hop["relation"]][1])


def render(q: dict, fmt: str) -> tuple[str, list[tuple[int, int]]]:
    """(assistant text, runtime spans) for format "A" or "B" (B' has B's text)."""
    parts, spans, off = [], [], 0
    for i, h in enumerate(q["hops"]):
        before, after = _sentence(h).format(e=h["entity"], v="\0").split("\0")
        before = before[:1].upper() + before[1:]  # "the Netherlands is in Europe." -> "The ..."
        lead = (" " if i else "") + before
        parts.append(lead)
        off += len(lead)
        if fmt == "A":
            slot = h["value"]
        elif fmt == "B":
            call = f"{LOOKUP_OPEN}{h['entity']}{SEP}{h['relation']}{LOOKUP_CLOSE}"
            res = f"{RESULT_OPEN}{h['value']}{RESULT_CLOSE}"
            slot = call + res
            spans.append((off + len(call), off + len(slot)))
        else:
            raise ValueError(f"lookup format {fmt}: use A or B")
        parts.append(slot + after)
        off += len(slot) + len(after)
    tail = f"\n{ANSWER_PREFIX}{q['answer']}"
    parts.append(tail)
    return "".join(parts), spans


def lookup_dir(data_dir) -> Path:
    return Path(data_dir) / "processed" / "lookup"


def load_split(data_dir, split_name: str) -> list[dict]:
    p = lookup_dir(data_dir) / f"{split_name}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run scripts/build_lookup.py filter (GPU; --backend stub on CPU)")
    return read_jsonl(p)


def training_examples(condition: str, data_dir, split: str = "train", limit: int | None = None) -> list[dict]:
    """Examples for A, B, Bw or Bp on the lookup questions (same dict layout as offload.data.build)."""
    from offload.formats import get_condition

    cond = get_condition(condition)
    if cond.fmt not in ("A", "B"):
        raise ValueError(f"the lookup arm has A, B, Bw and B' only (got {condition})")
    rows = load_split(data_dir, split)
    if limit:
        rows = rows[:limit]
    out = []
    for q in rows:
        text, spans = render(q, cond.fmt)
        out.append({"id": q["id"], "fmt": cond.fmt, "system": LOOKUP_PROMPT, "user": q["question"],
                    "assistant": text, "runtime_spans": [list(s) for s in spans], "mask_runtime": cond.mask_runtime})
    return out


# ---------------------------------------------------------------------------------------------
# the lookup table (the tool)
# ---------------------------------------------------------------------------------------------

class LookupTable:
    """(entity, relation) -> value, keyed by normalised entity names (labels and aliases) and
    canonical relations; unknown keys give None."""

    def __init__(self, facts: list[dict]):
        self.table: dict[tuple[str, str], str] = {}
        self.values: dict[str, list[str]] = defaultdict(list)
        for f in facts:
            for name in [f["entity"], *(f.get("entity_aliases") or [])]:
                k = (norm(name), f["relation"])
                if k[0] and k not in self.table:
                    self.table[k] = f["value"]
            if f["value"] not in self.values[f["relation"]]:
                self.values[f["relation"]].append(f["value"])
        for r in self.values:
            self.values[r].sort()
        self.sets = value_sets(facts)

    @classmethod
    def from_dir(cls, data_dir) -> "LookupTable":
        return cls(read_jsonl(lookup_dir(data_dir) / "facts.jsonl"))

    @staticmethod
    def parse_key(call: str) -> tuple[str, str | None]:
        """``"Frida Kahlo | country of birth"`` -> (entity, canonical relation or None)."""
        if "|" not in call:
            return call.strip(), None
        ent, rel = call.rsplit("|", 1)
        return ent.strip(), relation_key(rel)

    def get(self, call: str) -> tuple[str | None, str | None]:
        """(value, canonical relation) for a call's text; value None if unknown."""
        ent, rel = self.parse_key(call)
        if rel is None:
            return None, None
        return self.table.get((norm(ent), rel)), rel

    def distractor(self, relation: str, true_value: str, rng) -> str:
        """A different value of the same relation (type-consistent corruption for D5)."""
        cands = [v for v in self.values.get(relation, []) if v != true_value
                 and not self.sets[relation].matches(v, true_value)]
        return rng.choice(cands) if cands else true_value
