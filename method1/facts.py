"""Rule-based time and place facts from a notebook-01 table profile (no LLM).

The LLM gets these as verified evidence, so the temporal and spatial layers of a multi-level description come from the
data, not from the model's guess. Sources, in order of trust:

1. `structural_profile` (datamart_profiler): "Temporal coverage ... resolution R, from A to B" and "Spatial coverage".
2. `basic_profile`: integer year-like columns ("year", "fy", ...) with their minimum and maximum.
3. Column names: years in headers ("2010", "FY2015"), and place columns (state, county, zip, ...).
4. Sample values: US state names or postal codes in the sample rows.
"""

from __future__ import annotations

import csv
import io
import re

YEAR_MIN, YEAR_MAX = 1700, 2035
RESOLUTION_ORDER = ["second", "minute", "hour", "day", "week", "month", "quarter", "year"]

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "PR": "Puerto Rico",
}
STATE_NAMES = {v.lower() for v in US_STATES.values()}

# column-name pattern -> geographic level
GEO_COLUMN_LEVELS = [
    (r"\b(state|states|stabbr|st_abbr|state_?name|state_?code)\b", "state"),
    (r"\b(county|counties|fips)\b", "county"),
    (r"\b(city|cities|town|municipality|municipal)\b", "city"),
    (r"\b(zip|zipcode|zip_?code|postal)\b", "ZIP code"),
    (r"\b(borough|boro)\b", "borough"),
    (r"\b(tract|census_?tract|block_?group)\b", "census tract"),
    (r"\b(country|countries|nation)\b", "country"),
    (r"\b(region|division)\b", "region"),
    (r"\b(lat|latitude|lon|lng|longitude|location|geocoded)\b", "point location"),
    (r"\b(address|street)\b", "address"),
]
TIME_COLUMN_RESOLUTIONS = [
    (r"\b(date|datetime|timestamp|day)\b", "day"),
    (r"\b(week|wk)\b", "week"),
    (r"\b(month|mon|mo)\b", "month"),
    (r"\b(quarter|qtr)\b", "quarter"),
    (r"\b(year|yr|fy|fiscal_?year|calendar_?year|years)\b", "year"),
]
YEAR_COLUMN = re.compile(r"\b(year|yr|fy|fiscal_?year|calendar_?year|data_?year|report_?year)\b", re.I)


def _words(name: str) -> str:
    """'StateAbbr_2010' -> 'state abbr 2010' so word-boundary patterns match column names."""
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return re.sub(r"[_\-./()]+", " ", name).lower()


def _year(s: str) -> int | None:
    m = re.match(r"(\d{4})", s.strip())
    if m and YEAR_MIN <= int(m.group(1)) <= YEAR_MAX:
        return int(m.group(1))
    return None


def _finest(resolutions: list[str]) -> str | None:
    known = [r for r in resolutions if r in RESOLUTION_ORDER]
    return min(known, key=RESOLUTION_ORDER.index) if known else None


def temporal_facts(table: dict) -> dict:
    years: list[int] = []
    resolutions: list[str] = []
    columns: list[str] = []
    evidence: list[str] = []

    for m in re.finditer(r"\*\*Temporal coverage\*\* for columns (.+?) with resolution (\w+), from (\S+) to (\S+?)[;.]",
                         table.get("structural_profile") or ""):
        cols, res, start, end = m.groups()
        ys = [y for y in (_year(start), _year(end)) if y]
        if ys:
            years += ys
            resolutions.append(res.lower())
            columns.append(cols.strip())
            evidence.append(f"profiler: {cols.strip()} from {start} to {end} ({res})")

    for m in re.finditer(r"\*\*([^*]+)\*\*: Data is of type integer\.[^\n]*?Minimum ([\d.e+]+), maximum ([\d.e+]+)",
                         table.get("basic_profile") or ""):
        col, lo, hi = m.groups()
        if not YEAR_COLUMN.search(_words(col)):
            continue
        try:
            lo_y, hi_y = int(float(lo)), int(float(hi))
        except ValueError:
            continue
        if YEAR_MIN <= lo_y <= hi_y <= YEAR_MAX:
            years += [lo_y, hi_y]
            resolutions.append("year")
            columns.append(col)
            evidence.append(f"year column {col}: {lo_y} to {hi_y}")

    header_years = sorted({y for c in table.get("columns") or [] for y in map(int, re.findall(r"(?<!\d)(\d{4})(?!\d)", c))
                           if 1900 <= y <= YEAR_MAX})
    if len(header_years) >= 2:
        years += [header_years[0], header_years[-1]]
        resolutions.append("year")
        evidence.append(f"years in column names: {header_years[0]} to {header_years[-1]}")

    for c in table.get("columns") or []:
        w = _words(c)
        for pat, res in TIME_COLUMN_RESOLUTIONS:
            if re.search(pat, w):
                resolutions.append(res)
                if c not in columns:
                    columns.append(c)
                break

    return {
        "start_year": min(years) if years else None,
        "end_year": max(years) if years else None,
        "resolution": _finest(resolutions),
        "time_columns": columns[:10],
        "evidence": evidence[:8],
    }


def _sample_values(table: dict, max_rows: int = 50) -> list[list[str]]:
    sample = table.get("sample_csv") or ""
    try:
        rows = list(csv.reader(io.StringIO(sample)))
    except csv.Error:
        return []
    return rows[1:max_rows + 1]


def spatial_facts(table: dict) -> dict:
    levels: list[str] = []
    columns: list[str] = []
    evidence: list[str] = []

    for m in re.finditer(r"\*\*Spatial coverage\*\* for columns (.+?), with type (\w+)", table.get("structural_profile") or ""):
        cols, kind = m.groups()
        levels.append("point location")
        columns.append(cols.strip())
        evidence.append(f"profiler: {cols.strip()} ({kind})")

    for c in table.get("columns") or []:
        w = _words(c)
        for pat, level in GEO_COLUMN_LEVELS:
            if re.search(pat, w):
                if level not in levels:
                    levels.append(level)
                if c not in columns:
                    columns.append(c)
                break

    has_state_column = "state" in levels
    states: set[str] = set()
    for row in _sample_values(table):
        for v in row:
            v = v.strip()
            if v.upper() in US_STATES and len(v) == 2 and v.isupper():
                states.add(US_STATES[v])
            elif v.lower() in STATE_NAMES:
                states.add(v.title())
    if len(states) >= 2:
        evidence.append(f"US states in sample rows: {', '.join(sorted(states)[:8])}{' ...' if len(states) > 8 else ''}")
        if "state" not in levels:
            levels.insert(0, "state")
    coverage = None
    if len(states) >= 5:
        coverage = "United States (many states)"
    elif len(states) == 1 and has_state_column:  # a lone "Georgia" in a country column is not the US state
        coverage = f"{next(iter(states))}, United States"

    return {"levels": levels[:6], "geo_columns": columns[:10], "coverage_hint": coverage,
            "n_states_in_sample": len(states), "evidence": evidence[:8]}


def table_facts(table: dict) -> dict:
    return {"temporal": temporal_facts(table), "spatial": spatial_facts(table)}


def facts_text(facts: dict) -> str:
    """The facts as short lines for the prompt (only what was found)."""
    t, s = facts["temporal"], facts["spatial"]
    lines = []
    if t["start_year"]:
        span = str(t["start_year"]) if t["start_year"] == t["end_year"] else f"{t['start_year']} to {t['end_year']}"
        lines.append(f"- Years found in the data: {span}")
    if t["resolution"]:
        lines.append(f"- Finest time unit seen: {t['resolution']}")
    if t["time_columns"]:
        lines.append(f"- Time columns: {', '.join(t['time_columns'][:6])}")
    if s["levels"]:
        lines.append(f"- Geographic levels in the columns: {', '.join(s['levels'])}")
    if s["geo_columns"]:
        lines.append(f"- Place columns: {', '.join(s['geo_columns'][:6])}")
    if s["coverage_hint"]:
        lines.append(f"- Place coverage hint: {s['coverage_hint']}")
    lines += [f"- {e}" for e in t["evidence"] + s["evidence"]]
    return "\n".join(lines) if lines else "- none found by the rules"
