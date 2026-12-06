"""Tests for evaluation/open_corpus.py and labeling/agreement.py on a tiny hand-made benchmark."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "labeling"))

import open_corpus as oc  # noqa: E402

DOCS = {
    "d1": ("Monthly births by state", "Number of births per month for each US state."),
    "d2": ("County births", "Births by county and year."),
    "d3": ("Police officers employed", "Trend in number of police officers since 1945."),
    "d4": ("Crime reports", "Reported crimes and police staffing by city."),
    "d5": ("Weather stations", "Daily temperature readings."),
    "d6": ("Birth weight study", "Infant birth weight survey results."),
}
QUERIES = {"Q1": "births by month", "Q2": "number police officer"}
POOLS = {"Q1": ["d1", "d2", "d5"], "Q2": ["d3", "d4", "d5"]}
QRELS = [("Q1", "d1", 2), ("Q1", "d2", 1), ("Q1", "d5", 0), ("Q2", "d3", 2), ("Q2", "d4", 0), ("Q2", "d5", 0)]


@pytest.fixture()
def bench(tmp_path):
    b = tmp_path / "src" / "benchmark"
    b.mkdir(parents=True)
    (b / "queries.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in QUERIES.items()))
    (b / "qrels.tsv").write_text("".join(f"{q}\t{d}\t{g}\n" for q, d, g in QRELS))  # no header, like notebook 01
    (b / "pools.json").write_text(json.dumps(POOLS))
    (b / "docs.jsonl").write_text("".join(json.dumps({"id": i, "title": t, "description": s}) + "\n"
                                          for i, (t, s) in DOCS.items()))
    llm = tmp_path / "llm_qrels.tsv"
    # d2 is outside Q2's pool (open setting only); d6 is in no pool; the LLM also tries to overrule a human label
    llm.write_text("qid\tdoc_id\tgrade\nQ1\td1\t0\nQ2\td2\t1\nQ1\td6\t2\n")
    desc = tmp_path / "descriptions.jsonl"
    desc.write_text("".join(json.dumps({"id": i, "model": "m", "ufd": f"ufd {s}", "sfd": f"sfd {t} {s}"}) + "\n"
                            for i, (t, s) in DOCS.items() if i != "d5"))
    return tmp_path / "src", llm, desc


def test_parse_qrels_with_and_without_header():
    assert oc.parse_qrels("Q1\td1\t2\nQ1\td2\t0\n") == {"Q1": {"d1": 2, "d2": 0}}
    assert oc.parse_qrels("qid\tdoc_id\tgrade\nQ1\td1\t1\n") == {"Q1": {"d1": 1}}


def test_merge_keeps_human_grades():
    m = oc.merge_qrels({"Q1": {"d1": 2}}, {"Q1": {"d1": 0, "d6": 1}, "Q2": {"d4": 1}})
    assert m == {"Q1": {"d1": 2, "d6": 1}, "Q2": {"d4": 1}}


def test_ndcg_matches_autoddg():
    from autoddg.ranking import compute_ndcg

    grades = {"a": 2, "b": 0, "c": 1, "d": 1}
    ranking = ["b", "c", "a", "d"]
    for k in (1, 2, 3, 5):
        ref = compute_ndcg([float(grades[d]) for d in ranking], sorted(map(float, grades.values()), reverse=True), k)
        assert oc.ndcg(ranking, grades, k, set(grades)) == pytest.approx(ref)
    # relevant documents outside the corpus do not count towards the ideal ranking
    assert oc.ndcg(["a"], {"a": 1, "zz": 2}, 5, {"a"}) == pytest.approx(1.0)


def test_recall_judged_and_paired_test():
    grades = {"a": 2, "b": 0, "c": 1}
    assert oc.recall(["x", "a", "y", "c"], grades, 2, {"a", "c", "x", "y"}) == 0.5
    assert oc.judged(["x", "a", "b", "y"], grades, 4) == 0.5
    assert oc.paired_test([0.5] * 10, [0.5] * 10) == 1.0
    assert oc.paired_test([0.9] * 12, [0.1] * 12) < 0.01


def test_cli_end_to_end(bench, tmp_path):
    src, llm, desc = bench
    out = tmp_path / "eval"
    r = subprocess.run([sys.executable, str(ROOT / "evaluation" / "open_corpus.py"), "--source", str(src),
                        "--llm-labels", str(llm), "--descriptions", str(desc), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "corpus 5 docs" in r.stdout  # d6 is in no pool, so not in the corpus

    rows = list(csv.DictReader(open(out / "per_query.csv")))
    keys = {(x["setting"], x["qrels"], x["variant"]) for x in rows}
    assert ("pool", "human+llm", "Original") not in keys  # pools are fully judged by humans
    for v in ("Original", "UFD", "SFD", "Original+SFD", "random ranking"):
        for setting, qname in (("pool", "human"), ("pool", "llm"), ("open", "human"), ("open", "human+llm"),
                               ("open", "llm")):
            assert (setting, qname, v) in keys
    pick = {(x["setting"], x["qrels"], x["variant"], x["index"], x["qid"]): x for x in rows}
    # Q1 pool: BM25 puts d1 (births + month) first, d2 second -> perfect ranking
    assert float(pick[("pool", "human", "Original", "title+description", "Q1")]["ndcg@5"]) == pytest.approx(1.0)
    # Q2 open: human labels know one relevant doc (d3); the LLM adds d2 from another pool; human d1 stays 2 for Q1
    assert pick[("open", "human", "Original", "title+description", "Q2")]["n_relevant"] == "1"
    assert pick[("open", "human+llm", "Original", "title+description", "Q2")]["n_relevant"] == "2"
    assert pick[("open", "human+llm", "Original", "title+description", "Q1")]["n_relevant"] == "2"
    assert pick[("open", "human", "Original", "title+description", "Q1")]["n_docs"] == "5"
    # LLM only: its own grades everywhere (d1 -> 0 for Q1, d6 is outside the corpus; d2 relevant to Q2, not in Q2's pool)
    assert pick[("open", "llm", "Original", "title+description", "Q1")]["n_relevant"] == "0"
    assert pick[("open", "llm", "Original", "title+description", "Q2")]["n_relevant"] == "1"
    assert pick[("pool", "llm", "Original", "title+description", "Q2")]["n_relevant"] == "0"

    paired = list(csv.DictReader(open(out / "paired.csv")))
    assert {p["variant"] for p in paired} == {"UFD", "SFD", "Original+SFD"}
    assert all(0 < float(p["p"]) <= 1 for p in paired)
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert all(0 <= float(s["ndcg@10"]) <= 1 for s in summary)
    # queries without any relevant document under a label set are left out of its averages
    s_llm = next(s for s in summary if (s["setting"], s["qrels"], s["variant"], s["index"])
                 == ("open", "llm", "Original", "title+description"))
    assert (s_llm["n_queries"], s_llm["n_without_relevant"]) == ("1", "1")


def test_agreement_keeps_first_qrels_line(bench):
    import agreement

    src, _, _ = bench
    q = agreement.ntcir_qrels(src)
    assert q[("Q1", "d1")] == 2 and len(q) == len(QRELS)
