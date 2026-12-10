"""Method 1: multi-level, query-adaptive dataset descriptions.

One LLM call per table turns the AutoDDG-style evidence (title, original description, content profile, sample rows)
plus the rule-based time/place facts (facts.py) into a layered description:

    L0  summary      one sentence
    L1  keywords     search terms, synonyms, related concepts
    L2  facets       temporal  (years, time unit)        <- verified by the profile where possible
                     spatial   (coverage, geographic level)
                     breakdown (what one row is, the attributes it can be split by)
                     measures  (what is counted or measured) + topics

Retrieval text is assembled from the layers. `render(ml, facets)` keeps the core (summary, keywords, measures,
topics) and adds only the facets asked for; `query_facets(query)` decides which facets a query asks for, so the
query-adaptive representation of a dataset depends on the query (and a query year inside the dataset's year range is
added as a matching term).
"""

from __future__ import annotations

import json
import re

from method1.facts import STATE_NAMES, facts_text

FACETS = ("temporal", "spatial", "breakdown")

SYSTEM_PROMPT = (
    "You write structured metadata for tabular datasets so that people and search engines can find them. "
    "Use only the evidence given. Never invent years, places, or columns. Answer with one JSON object and nothing else."
)

PROMPT = """Dataset title: {title}
Publisher: {publisher}
Original description: {description}
Size: {n_rows} rows, {n_cols} columns
Column names: {columns}

Time and place facts found by rules in the actual data (trust these over the title or description):
{facts}

Content profile (from the data profiler):
{profile}

Sample rows (CSV, same column order as above, no header):
{sample}

Return this JSON object:
{{
  "summary": "one sentence, at most 30 words: what the data is about, whose data it is, and its scope",
  "keywords": ["15 to 25 search terms a user might type: topic words, synonyms, expanded abbreviations, related concepts; no generic words like dataset, data, table, csv"],
  "measures": ["3 to 8 things the data counts or measures, in plain words, e.g. 'number of births', 'median rent'"],
  "topics": ["1 to 3 broad subject areas, e.g. 'public health', 'education'"],
  "temporal": {{"start_year": "first year covered, as a number, or null", "end_year": "last year covered, as a number, or null", "granularity": "one of: day, week, month, quarter, year, multi-year, single point in time, or null", "note": "short phrase, e.g. 'monthly counts 1990-2018', or null"}},
  "spatial": {{"coverage": "area covered, e.g. 'United States', 'New York City', or null", "granularity": "one of: national, state, county, city, ZIP code, census tract, point location, facility, country, or null", "places": ["up to 8 named places that appear in the data"]}},
  "entity": "what one row represents, e.g. 'one hospital', 'one state per year'",
  "breakdowns": ["up to 10 attributes the data can be split or filtered by, in plain words, e.g. 'age group', 'sex', 'occupation'"]
}}
Use null (or an empty list) for anything the evidence does not support."""

# ----------------------------------------------------------------------------------------------------- prompt input


def _cap(text: str, max_chars: int) -> str:
    text = text or ""
    return text if len(text) <= max_chars else text[:max_chars] + f"\n... [{len(text) - max_chars} more characters cut]"


def _cap_sample(sample_csv: str, max_rows: int, max_cell: int, max_chars: int, max_line: int = 1200) -> str:
    """First rows of the sample, long cells and very wide lines shortened (the header is in `Column names`)."""
    lines = (sample_csv or "").splitlines()[1: max_rows + 1]
    lines = [re.sub(r"[^,\"]{%d,}" % (max_cell + 1), lambda m: m.group(0)[:max_cell] + "…", ln) for ln in lines]
    lines = [ln if len(ln) <= max_line else ln[:max_line] + " …" for ln in lines]
    return _cap("\n".join(lines), max_chars)


def build_messages(table: dict, facts: dict, *, max_profile_chars: int = 6000, max_sample_rows: int = 8,
                   max_cell_chars: int = 120, max_sample_chars: int = 5000, max_columns: int = 120) -> list[dict]:
    cols = table.get("columns") or []
    col_text = ", ".join(cols[:max_columns]) + (f", ... ({len(cols) - max_columns} more)" if len(cols) > max_columns else "")
    profile = "\n".join(s for s in [table.get("structural_profile"), table.get("basic_profile")] if s)
    user = PROMPT.format(
        title=table.get("title") or "",
        publisher=table.get("publisher") or "unknown",
        description=_cap(table.get("original_description") or "(none)", 1500),
        n_rows=table.get("n_rows"), n_cols=table.get("n_cols"),
        columns=col_text or "(unknown)",
        facts=facts_text(facts),
        profile=_cap(profile, max_profile_chars),
        sample=_cap_sample(table.get("sample_csv") or "", max_sample_rows, max_cell_chars, max_sample_chars),
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ------------------------------------------------------------------------------------------------------ LLM output


class ParseError(ValueError):
    pass


def _as_list(v) -> list[str]:
    if isinstance(v, str):
        v = [v]
    return [str(x).strip() for x in (v or []) if x and str(x).strip() and str(x).strip().lower() != "null"]


def _as_str(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return None if not s or s.lower() in ("null", "none", "unknown", "n/a") else s


def _as_year(v) -> int | None:
    try:
        y = int(str(v)[:4])
    except (TypeError, ValueError):
        return None
    return y if 1700 <= y <= 2035 else None


def parse_response(text: str) -> dict:
    """The model's JSON, normalized to the multi-level schema. Raises ParseError."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ParseError("no JSON object in the answer")
    try:
        raw = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise ParseError(f"invalid JSON: {e}") from e
    summary = _as_str(raw.get("summary"))
    keywords = _as_list(raw.get("keywords"))
    if not summary or not keywords:
        raise ParseError("summary or keywords missing")
    t, s = raw.get("temporal") or {}, raw.get("spatial") or {}
    return {
        "summary": summary,
        "keywords": keywords,
        "measures": _as_list(raw.get("measures")),
        "topics": _as_list(raw.get("topics")),
        "temporal": {"start_year": _as_year(t.get("start_year")), "end_year": _as_year(t.get("end_year")),
                     "granularity": _as_str(t.get("granularity")), "note": _as_str(t.get("note"))},
        "spatial": {"coverage": _as_str(s.get("coverage")), "granularity": _as_str(s.get("granularity")),
                    "places": _as_list(s.get("places"))[:8]},
        "entity": _as_str(raw.get("entity")),
        "breakdowns": _as_list(raw.get("breakdowns"))[:10],
    }


def merge_facts(ml: dict, facts: dict) -> dict:
    """Profile-verified years and time unit override the model's; the model fills in what the rules did not find."""
    out = json.loads(json.dumps(ml))
    ft, t = facts["temporal"], out["temporal"]
    if ft["start_year"]:
        t["start_year"], t["end_year"] = ft["start_year"], ft["end_year"]
        t["source"] = "profile"
    else:
        t["source"] = "llm" if t["start_year"] else None
    if t["start_year"] and t["end_year"] and t["start_year"] > t["end_year"]:
        t["start_year"], t["end_year"] = t["end_year"], t["start_year"]
    if not t["granularity"] and ft["resolution"]:
        t["granularity"] = ft["resolution"]
    s, fs = out["spatial"], facts["spatial"]
    if not s["coverage"] and fs["coverage_hint"]:
        s["coverage"] = fs["coverage_hint"]
    if not s["granularity"] and fs["levels"]:
        s["granularity"] = fs["levels"][0]
    return out


# --------------------------------------------------------------------------------------------- retrieval text

GRANULARITY_WORDS = {
    "day": "daily, by day, per day, date",
    "week": "weekly, by week, per week",
    "month": "monthly, by month, per month",
    "quarter": "quarterly, by quarter",
    "year": "annual, yearly, by year, per year",
    "multi-year": "multi-year, over several years, trend",
}
GEO_WORDS = {
    "national": "national, nationwide, country level",
    "state": "by state, state level, statewide, states",
    "county": "by county, county level, counties",
    "city": "by city, city level, municipal, municipality",
    "zip code": "by ZIP code, postal code",
    "census tract": "census tract, neighborhood",
    "point location": "location, latitude longitude, map, address",
    "facility": "by facility, site level",
    "country": "by country, international",
}


def _granularity_phrase(g: str | None, table: dict) -> str:
    if not g:
        return ""
    key = g.lower().strip()
    for k, words in table.items():
        if k in key:
            return words
    return g


def temporal_text(ml: dict, query_years: list[int] | None = None) -> str:
    t = ml["temporal"]
    parts = []
    a, b = t.get("start_year"), t.get("end_year")
    if a and b:
        parts.append(f"Time coverage: {a}" + (f" to {b}" if b != a else ""))
        decades = sorted({y // 10 * 10 for y in range(a, b + 1)})
        if len(decades) <= 15:
            parts.append("decades " + " ".join(f"{d}s" for d in decades))
        if query_years:  # query-adaptive: say so when the dataset covers the year the query asks about
            hits = [y for y in query_years if a <= y <= b]
            if hits:
                parts.append("covers " + " ".join(map(str, hits)))
    if t.get("granularity"):
        parts.append(f"time unit {t['granularity']}: {_granularity_phrase(t['granularity'], GRANULARITY_WORDS)}")
    if t.get("note"):
        parts.append(t["note"])
    return ". ".join(parts)


def spatial_text(ml: dict) -> str:
    s = ml["spatial"]
    parts = []
    if s.get("coverage"):
        parts.append(f"Geographic coverage: {s['coverage']}")
    if s.get("granularity"):
        parts.append(f"geographic level {s['granularity']}: {_granularity_phrase(s['granularity'], GEO_WORDS)}")
    if s.get("places"):
        parts.append("places: " + ", ".join(s["places"]))
    return ". ".join(parts)


def breakdown_text(ml: dict) -> str:
    parts = []
    if ml.get("entity"):
        parts.append(f"Each row: {ml['entity']}")
    if ml.get("breakdowns"):
        parts.append("broken down by " + ", ".join(ml["breakdowns"]))
    return ". ".join(parts)


def level_text(ml: dict, level: str) -> str:
    """Fixed (query-independent) levels: L0, L1, core, full."""
    summary = ml["summary"].rstrip(". ")
    kw = "Keywords: " + ", ".join(ml["keywords"])
    core = [summary, kw]
    if ml.get("measures"):
        core.append("Measures: " + ", ".join(ml["measures"]))
    if ml.get("topics"):
        core.append("Topics: " + ", ".join(ml["topics"]))
    if level == "L0":
        return summary
    if level == "L1":
        return f"{summary} {kw}"
    if level == "core":
        return ". ".join(core)
    if level == "full":
        return render(ml, set(FACETS))
    raise ValueError(level)


def render(ml: dict, facets: set[str], query_years: list[int] | None = None) -> str:
    """Core text plus the requested facets."""
    parts = [level_text(ml, "core")]
    if "temporal" in facets:
        parts.append(temporal_text(ml, query_years))
    if "spatial" in facets:
        parts.append(spatial_text(ml))
    if "breakdown" in facets:
        parts.append(breakdown_text(ml))
    return ". ".join(p for p in parts if p)


# ------------------------------------------------------------------------------------------------ query analysis

TEMPORAL_CUES = re.compile(
    r"\b(1[7-9]\d\d|20[0-3]\d|\d{4}s|decades?|years?|yearly|annual(ly)?|months?|monthly|weeks?|weekly|daily|days?|"
    r"quarters?|quarterly|trends?|increas\w*|decreas\w*|recent|historic\w*|over time|since|per second|"
    r"hourly|century|time series|school year|fiscal)\b", re.I)
SPATIAL_CUES = re.compile(
    r"\b(us|u\.s\.?|usa|united states|americans?|america|national|nationwide|states?|county|counties|city|cities|"
    r"municipalit\w*|municipal|town|borough|zip|regions?|regional|countr(y|ies)|world|global|international|local|"
    r"neighborhoods?)\b", re.I)
BREAKDOWN_CUES = re.compile(
    r"\b(by|per|vs\.?|versus|difference|distribution|compar\w*|age|ages|bracket|groups?|gender|sex|race|ethnic\w*|"
    r"occupations?|education\w*|educated|income|types?|categor\w*|causes?|kinds?)\b", re.I)


def query_years(query: str) -> list[int]:
    return [int(y) for y in re.findall(r"\b(1[7-9]\d\d|20[0-3]\d)\b", query)]


def query_facets(query: str) -> set[str]:
    """Which facets a query asks about (rule-based, transparent)."""
    q = query.lower()
    facets = set()
    if TEMPORAL_CUES.search(q):
        facets.add("temporal")
    if SPATIAL_CUES.search(q) or any(re.search(rf"\b{re.escape(n)}\b", q) for n in STATE_NAMES):
        facets.add("spatial")
    if BREAKDOWN_CUES.search(q):
        facets.add("breakdown")
    return facets


def adaptive_text(ml: dict, query: str) -> str:
    return render(ml, query_facets(query), query_years(query))
