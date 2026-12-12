"""Download the facts of the lookup arm from Wikidata (CC0) with SPARQL.

Hop 1 is (person, country of birth): the most-linked people (Wikidata sitelinks) born in each
sovereign state, the country being that of the birthplace (a country statement without an end
date).  Hop 2 is a property of that country: capital, currency, calling code, continent,
top-level domain.  Labels and English aliases of every entity and value are kept, for
alias-aware answer matching.

Every query result is saved as it arrives under ``data/raw/wikidata_lookup/`` (one file per
query), so an interrupted download continues; ``meta.json`` records the queries and dates.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# QLever's Wikidata mirror (University of Freiburg): the whole people query takes seconds, where the
# public Wikidata Query Service times out on it (and rate-limits during outages).
ENDPOINT = "https://qlever.cs.uni-freiburg.de/api/wikidata"
USER_AGENT = "research-data-builder/0.1 (python urllib)"  # generic: no personal details
PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
"""

COUNTRIES_Q = """SELECT ?c ?cLabel (GROUP_CONCAT(DISTINCT ?alt; separator="|") AS ?alts) WHERE {
  ?c wdt:P31 wd:Q3624078 . FILTER NOT EXISTS { ?c wdt:P576 ?end }
  ?c rdfs:label ?cLabel . FILTER(LANG(?cLabel) = "en")
  OPTIONAL { ?c skos:altLabel ?alt . FILTER(LANG(?alt) = "en") } } GROUP BY ?c ?cLabel"""

# hop-2 relations: Wikidata property, and whether the value is an item (with label and aliases)
RELATION_PROPS = {"capital": ("P36", True), "currency": ("P38", True), "calling code": ("P474", False),
                  "continent": ("P30", True), "top-level domain": ("P78", True)}

# current statements only: no end date, not deprecated
ITEM_REL_Q = """SELECT ?c ?v ?vLabel (GROUP_CONCAT(DISTINCT ?alt; separator="|") AS ?alts) WHERE {{
  ?c wdt:P31 wd:Q3624078 . FILTER NOT EXISTS {{ ?c wdt:P576 ?end }}
  ?c p:{prop} ?st . ?st ps:{prop} ?v . FILTER NOT EXISTS {{ ?st pq:P582 ?stEnd }}
  FILTER NOT EXISTS {{ ?st wikibase:rank wikibase:DeprecatedRank }}
  ?v rdfs:label ?vLabel . FILTER(LANG(?vLabel) = "en")
  OPTIONAL {{ ?v skos:altLabel ?alt . FILTER(LANG(?alt) = "en") }} }} GROUP BY ?c ?v ?vLabel"""

LITERAL_REL_Q = """SELECT ?c ?v WHERE {{
  ?c wdt:P31 wd:Q3624078 . FILTER NOT EXISTS {{ ?c wdt:P576 ?end }}
  ?c p:{prop} ?st . ?st ps:{prop} ?v . FILTER NOT EXISTS {{ ?st pq:P582 ?stEnd }}
  FILTER NOT EXISTS {{ ?st wikibase:rank wikibase:DeprecatedRank }} }}"""

# people born in a place whose current country is a sovereign state; the per-country cap (the most
# linked first) is applied in load_raw
PEOPLE_Q = """SELECT ?p ?pLabel ?sl ?c (GROUP_CONCAT(DISTINCT ?alt; separator="|") AS ?alts) WHERE {{
  ?p wikibase:sitelinks ?sl . FILTER(?sl >= {min_sitelinks})
  ?p wdt:P31 wd:Q5 . ?p wdt:P19 ?place . ?place p:P17 ?st . ?st ps:P17 ?c . ?c wdt:P31 wd:Q3624078 .
  FILTER NOT EXISTS {{ ?st pq:P582 ?stEnd }} FILTER NOT EXISTS {{ ?c wdt:P576 ?cEnd }}
  ?p rdfs:label ?pLabel . FILTER(LANG(?pLabel) = "en")
  OPTIONAL {{ ?p skos:altLabel ?alt . FILTER(LANG(?alt) = "en") }} }} GROUP BY ?p ?pLabel ?sl ?c"""


def sparql(query: str, retries: int = 4, timeout: float = 120.0) -> list[dict]:
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": PREFIXES + query})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["results"]["bindings"]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Wikidata query failed after {retries} attempts: {e}") from e
            time.sleep(10 * (attempt + 1))
    return []


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _val(row: dict, key: str) -> str | None:
    return row[key]["value"] if key in row else None


def _alts(row: dict) -> list[str]:
    s = _val(row, "alts") or ""
    return sorted({a for a in s.split("|") if a})


def _cached(path: Path, query: str, log) -> list[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = sparql(query)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log(f"[wikidata] {path.name}: {len(rows)} rows")
    time.sleep(1.0)  # be polite to the public endpoint
    return rows


def download(out_dir, per_country: int = 40, min_sitelinks: int = 25, log=print) -> dict:
    """Fetch countries, their hop-2 relations and every person with at least ``min_sitelinks``
    sitelinks born in one of them, into ``out_dir`` (one file per query)."""
    out = Path(out_dir)
    queries = {"countries": COUNTRIES_Q}
    _cached(out / "countries.json", COUNTRIES_Q, log)
    for rel, (prop, is_item) in RELATION_PROPS.items():
        q = (ITEM_REL_Q if is_item else LITERAL_REL_Q).format(prop=prop)
        queries[f"relation {rel}"] = q
        _cached(out / f"relation_{prop}.json", q, log)
    q = PEOPLE_Q.format(min_sitelinks=min_sitelinks)
    queries["people"] = q
    _cached(out / "people.json", q, log)
    meta = {"endpoint": ENDPOINT, "source": "Wikidata via QLever", "licence": "CC0 1.0 (Wikidata)",
            "per_country": per_country, "min_sitelinks": min_sitelinks, "queries": queries}
    meta_path = out / "meta.json"
    if not meta_path.exists():
        meta["downloaded"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["n_countries"] = len(json.loads((out / "countries.json").read_text(encoding="utf-8")))
    return meta


def load_raw(raw_dir) -> dict:
    """The downloaded files as {"countries": {qid: {label, aliases}}, "relations": {rel: {country qid:
    [{"value", "aliases"}]}}, "people": [{qid, label, aliases, sitelinks, country}]}.  A person born in
    places of more than one country (historical borders) is dropped."""
    raw = Path(raw_dir)
    rows = json.loads((raw / "countries.json").read_text(encoding="utf-8"))
    countries = {qid(r["c"]["value"]): {"label": _val(r, "cLabel"), "aliases": _alts(r)} for r in rows}
    relations: dict = {}
    for rel, (prop, is_item) in RELATION_PROPS.items():
        vals: dict = {}
        for r in json.loads((raw / f"relation_{prop}.json").read_text(encoding="utf-8")):
            c = qid(r["c"]["value"])
            if is_item:
                v = {"value": _val(r, "vLabel"), "aliases": _alts(r), "qid": qid(r["v"]["value"])}
            else:
                v = {"value": _val(r, "v"), "aliases": []}
            if v["value"] and not (is_item and v["value"] == v.get("qid")):  # no English label: skip
                vals.setdefault(c, []).append(v)
        relations[rel] = vals
    per_country = json.loads((raw / "meta.json").read_text(encoding="utf-8")).get("per_country", 40) \
        if (raw / "meta.json").exists() else 40
    born: dict = {}
    for r in json.loads((raw / "people.json").read_text(encoding="utf-8")):
        p = qid(r["p"]["value"])
        rec = born.setdefault(p, {"qid": p, "label": _val(r, "pLabel"), "aliases": set(),
                                  "sitelinks": int(float(_val(r, "sl") or 0)), "countries": set()})
        rec["countries"].add(qid(r["c"]["value"]))
        rec["aliases"].update(_alts(r))
    by_c: dict = {}
    for p in born.values():
        if len(p["countries"]) == 1 and p["label"]:
            by_c.setdefault(next(iter(p["countries"])), []).append(p)
    people = []
    for c, ps in sorted(by_c.items()):
        for p in sorted(ps, key=lambda x: (-x["sitelinks"], x["qid"]))[:per_country]:
            people.append({"qid": p["qid"], "label": p["label"], "aliases": sorted(p["aliases"]),
                           "sitelinks": p["sitelinks"], "country": c})
    return {"countries": countries, "relations": relations, "people": people}
