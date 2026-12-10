"""Method 1 tests: rule facts, parsing, rendering, query facets and one generation call, all offline (no LLM)."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "mac")]

from method1 import multilevel as m  # noqa: E402
from method1.facts import spatial_facts, table_facts, temporal_facts  # noqa: E402

TABLE = {
    "id": "t1", "title": "Births by month and state", "publisher": "CDC", "original_description": "Monthly births.",
    "n_rows": 3, "n_cols": 4, "columns": ["Year", "Month", "State", "Births"],
    "basic_profile": "**Year**: Data is of type integer. There are 3 unique values. Mean 2001, standard deviation 1. "
                     "Minimum 1995, maximum 2005. Main value ranges: 1995 to 2005. \n**Births**: Data is of type integer.",
    "structural_profile": "**Temporal coverage** for columns Date with resolution month, from 1995-01-01 to 2006-12-01; "
                          "main ranges 1995-01-01 to 2006-12-01.",
    "sample_csv": "Year,Month,State,Births\n1995,1,NY,100\n1996,2,CA,120\n1997,3,TX,90\n",
}

ANSWER = {
    "summary": "Monthly counts of births in US states, 1995 to 2006.",
    "keywords": ["births", "natality", "newborns", "fertility"],
    "measures": ["number of births"],
    "topics": ["public health"],
    "temporal": {"start_year": 1990, "end_year": 2010, "granularity": "month", "note": None},
    "spatial": {"coverage": "United States", "granularity": "state", "places": ["New York", "California"]},
    "entity": "one state per month",
    "breakdowns": ["state", "month"],
}


def test_temporal_facts_take_profile_years_and_finest_unit():
    t = temporal_facts(TABLE)
    assert (t["start_year"], t["end_year"]) == (1995, 2006)
    assert t["resolution"] == "month"


def test_spatial_facts_find_state_column_and_states():
    s = spatial_facts(TABLE)
    assert s["levels"][0] == "state"
    assert s["n_states_in_sample"] == 3


def test_lone_state_name_without_state_column_is_not_a_us_state():
    t = {"columns": ["country", "value"], "sample_csv": "country,value\nGeorgia,1\nGeorgia,2\n"}
    assert spatial_facts(t)["coverage_hint"] is None


def test_parse_accepts_fenced_json_and_rejects_missing_summary():
    ml = m.parse_response("```json\n" + json.dumps(ANSWER) + "\n```")
    assert ml["keywords"][0] == "births" and ml["temporal"]["granularity"] == "month"
    with pytest.raises(m.ParseError):
        m.parse_response(json.dumps({**ANSWER, "summary": None}))
    with pytest.raises(m.ParseError):
        m.parse_response("no json here")


def test_profile_years_override_the_model():
    ml = m.merge_facts(m.parse_response(json.dumps(ANSWER)), table_facts(TABLE))
    assert (ml["temporal"]["start_year"], ml["temporal"]["end_year"]) == (1995, 2006)
    assert ml["temporal"]["source"] == "profile"


def test_levels_nest_and_adaptive_adds_only_asked_facets():
    ml = m.merge_facts(m.parse_response(json.dumps(ANSWER)), table_facts(TABLE))
    l0, l1, core, full = (m.level_text(ml, lv) for lv in ("L0", "L1", "core", "full"))
    assert l0 in l1 and len(l0) < len(l1) < len(core) < len(full)
    by_month = m.adaptive_text(ml, "births by month")
    assert "monthly" in by_month and "Geographic coverage" not in by_month
    plain = m.adaptive_text(ml, "cancer mortality rates")
    assert plain == core


def test_query_year_inside_range_adds_covers_term():
    ml = m.merge_facts(m.parse_response(json.dumps(ANSWER)), table_facts(TABLE))
    assert "covers 2000" in m.adaptive_text(ml, "births 2000")
    assert "covers" not in m.adaptive_text(ml, "births 1945")


@pytest.mark.parametrize("query,facets", [
    ("births by month", {"temporal", "breakdown"}),
    ("vacant houses us", {"spatial"}),
    ("house rent statistics new york by decade", {"temporal", "spatial", "breakdown"}),
    ("cancer mortality rates", set()),
    ("2010 traffic offense arrests", {"temporal"}),
])
def test_query_facets(query, facets):
    assert m.query_facets(query) == facets


def test_build_messages_caps_wide_samples():
    wide = {**TABLE, "columns": [f"c{i}" for i in range(300)],
            "sample_csv": ",".join(f"c{i}" for i in range(300)) + "\n" + ",".join("x" * 50 for _ in range(300)) + "\n"}
    text = m.build_messages(wide, table_facts(wide))[1]["content"]
    assert "(180 more)" in text and len(text) < 12000


class StubLLM:
    """Stands in for zen_common.CachingLLMClient: first answer is not JSON, the retry is."""

    def __init__(self):
        self.calls = []

    @contextmanager
    def step(self, name):
        yield {"calls": 0}

    def chat_completions_create(self, model, messages, **kw):
        self.calls.append(messages)
        text = "Sure! Here it is." if len(self.calls) == 1 else json.dumps(ANSWER)
        return {"choices": [{"message": {"content": text}}]}


def test_describe_retries_once_on_unparseable_answer():
    pytest.importorskip("autoddg")
    from method1.generate import describe

    llm = StubLLM()
    ml, raw, facts, _ = describe(llm, "claude-haiku-5-5", TABLE)
    assert len(llm.calls) == 2 and "could not be used" in llm.calls[1][-1]["content"]
    assert ml["temporal"]["start_year"] == 1995 and raw["temporal"]["start_year"] == 1990
