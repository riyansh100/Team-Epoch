"""Offline tests for agentic/ (no network, no LLM)."""

import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", message="transformers and torch not available")

from agentic.data import load, load_generated  # noqa: E402
from agentic.first_stage import BM25Ranker, ndcg  # noqa: E402
from agentic.levels import build, first_sentence  # noqa: E402


def test_ndcg_matches_hand_computation():
    grades = {"a": 2, "b": 0, "c": 1}
    universe = ["a", "b", "c", "d"]
    # ranking c, a, b: DCG@3 = 1/log2(2) + 3/log2(3) + 0 ; ideal a, c: 3/1 + 1/log2(3)
    dcg = 1 + 3 / math.log2(3)
    idcg = 3 + 1 / math.log2(3)
    assert math.isclose(ndcg(["c", "a", "b"], grades, universe, 3), dcg / idcg)
    assert ndcg(["a", "c", "b"], grades, universe, 3) == 1.0


def test_ideal_uses_whole_universe_not_just_retrieved():
    # a relevant doc missing from the ranking must still count in the ideal
    grades = {"a": 1, "b": 1}
    assert ndcg(["a"], grades, ["a", "b", "c"], 2) < 1.0


def test_benchmark_shapes():
    b = load()
    assert len(b.queries) == 37 and len(b.datasets) == 437
    assert len(b.qids("human")) + len(b.dropped["human"]) == 37
    assert len(b.qids("llm")) + len(b.dropped["llm"]) == 37
    for ls in ("human", "llm"):
        for q in b.qids(ls):
            assert any(v > 0 for v in b.grades[ls][q].values())
    q = b.qids("human")[0]
    assert b.universe("human", q) == sorted(b.grades["human"][q])
    assert len(b.universe("llm", b.qids("llm")[0])) == 437


def test_bm25_ranks_every_dataset_and_reuses_the_index():
    b = load()
    ranker = BM25Ranker(b, {d: ds.description for d, ds in b.datasets.items()})
    q = b.qids("human")[0]
    u = b.universe("human", q)
    assert sorted(ranker.rank(b.queries[q], u)) == u
    for q in b.qids("llm")[:3]:
        assert len(ranker.rank(b.queries[q], b.universe("llm", q))) == 437
    assert len(ranker._rankers) == 2  # one index for the judged datasets, one for all datasets


def test_load_generated_keeps_last_row_and_rejects_mixed_models(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text('{"id": "a", "model": "m", "ufd": "old"}\n{"id": "a", "model": "m", "ufd": "new"}\n'
                 '{"id": "b", "model": "m", "error": "x"}\n')
    rows, model = load_generated(f)
    assert model == "m" and rows["a"]["ufd"] == "new" and "b" not in rows
    f.write_text('{"id": "a", "model": "m"}\n{"id": "b", "model": "n"}\n')
    try:
        load_generated(f)
        raise AssertionError("mixed models accepted")
    except ValueError:
        pass


def test_levels_partial_build():
    b = load()
    ds = next(iter(b.datasets.values()))
    lv = build(ds, None, None)
    assert lv["L0"].startswith(ds.title[:20])
    assert lv["sources"] == {"L0": "original", "L1_topic": False, "L2": "original", "L3_profile": False}
    gen = {"ufd": "A short UFD. Second sentence.", "topic": "Public Health"}
    lv = build(ds, None, gen)
    assert "A short UFD." in lv["L0"] and "Topic: Public Health" in lv["L1"] and lv["L2"] == gen["ufd"]
    assert lv["sources"]["L0"] == "ufd"
    lv = build(ds, None, gen, l0_source="original")
    assert "A short UFD." not in lv["L0"] and lv["sources"]["L0"] == "original" and lv["L2"] == gen["ufd"]


def test_first_sentence():
    assert first_sentence("One. Two.") == "One."
    assert first_sentence("") == ""


# Agent on the team's caching client, with a scripted fake in place of `claude -p`

from types import SimpleNamespace  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mac"))
import zen_common as zc  # noqa: E402

from agentic.agent import GUIDANCE, RerankAgent, parse_json  # noqa: E402


class FakeCLI:
    """Answers like mac/claude_cli.ClaudeCLIClient, with scripted texts and fixed usage (117 tokens a call)."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, **params):
        usage = SimpleNamespace(prompt_tokens=110, completion_tokens=7, total_tokens=117)
        msg = SimpleNamespace(role="assistant", content=next(self.replies))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage, model=model)


def make_llm(replies, cache=None):
    return zc.CachingLLMClient(FakeCLI(replies), cache, send_temperature=False, max_retries=0, verbose=False)


LEVELS = {d: {"L0": f"{d} l0", "L1": f"{d} l1", "L2": f"{d} l2", "L3": f"{d} l3"} for d in ("x", "y", "z")}


def test_parse_json_handles_fences_and_prose():
    assert parse_json('Sure:\n```json\n{"action": "final", "ranking": ["D1"]}\n```') == {"action": "final",
                                                                                        "ranking": ["D1"]}
    assert parse_json('{"a": "brace } in string"}') == {"a": "brace } in string"}
    assert parse_json("no json") is None
    assert parse_json('{broken {"action": "final"}') == {"action": "final"}


def test_static_condition_ranks_and_counts_tokens(tmp_path):
    llm = make_llm(['{"action":"final","ranking":["D3","D1"],"selected":["D3"]}'], str(tmp_path / "c.sqlite"))
    res = RerankAgent(llm, "m").run("q", ["x", "y", "z"], LEVELS, "static_L2")
    assert res.ranking == ["z", "x", "y"]  # omitted D2 appended in BM25 order
    assert res.selected == ["z"] and not res.fallback
    assert res.usage["total_tokens"] == 117 and res.usage["calls"] == 1


def test_progressive_expands_then_finalizes():
    llm = make_llm(['{"action":"expand","requests":[{"doc":"D2","level":"L1"},{"doc":"D9","level":"L1"},'
                    '{"doc":"D2","level":"L1"}]}',
                    '{"action":"final","ranking":["D2","D1","D3"],"selected":["D2"]}'])
    res = RerankAgent(llm, "m").run("q", ["x", "y", "z"], LEVELS, "progressive")
    assert res.ranking == ["y", "x", "z"] and res.turns == 2
    assert res.expands["L1"] == 1 and res.invalid_requests == 2  # unknown doc + duplicate level
    assert "y l1" in res.transcript[1]["sent"]
    assert res.usage["total_tokens"] == 2 * 117


def test_explore_condition_only_changes_the_guidance():
    sent = {}
    for cond in ("progressive", "progressive_explore"):
        llm = make_llm(['{"action":"final","ranking":["D1"],"selected":[]}'])
        sent[cond] = RerankAgent(llm, "m").run("q", ["x"], LEVELS, cond).transcript[0]["sent"]
    assert GUIDANCE["progressive_explore"] in sent["progressive_explore"]
    assert sent["progressive"].replace(GUIDANCE["progressive"], GUIDANCE["progressive_explore"]) == \
        sent["progressive_explore"]


def test_unparseable_twice_falls_back_to_bm25():
    llm = make_llm(["nonsense", "still nonsense"])
    res = RerankAgent(llm, "m").run("q", ["x", "y", "z"], LEVELS, "static_L3")
    assert res.fallback and res.ranking == ["x", "y", "z"] and res.turns == 2


def test_expand_budget_forces_final():
    # budget 1: the first round asks for 2 expansions and gets only 1; asking again forces the final answer
    llm = make_llm(['{"action":"expand","requests":[{"doc":"D1","level":"L2"},{"doc":"D2","level":"L2"}]}',
                    '{"action":"expand","requests":[{"doc":"D3","level":"L2"}]}',
                    '{"action":"final","ranking":["D1"],"selected":[]}'])
    res = RerankAgent(llm, "m", max_expands=1).run("q", ["x", "y", "z"], LEVELS, "progressive")
    assert res.expands["L2"] == 1 and res.forced_final and res.turns == 3 and res.ranking[0] == "x"
    assert "Budget exhausted" in res.transcript[-1]["sent"]


def test_cache_replays_without_calling(tmp_path):
    db = str(tmp_path / "c.sqlite")
    RerankAgent(make_llm(['{"action":"final","ranking":["D1"],"selected":[]}'], db), "m").run(
        "q", ["x"], LEVELS, "static_L2")
    llm = make_llm([], db)  # would raise StopIteration if called
    res = RerankAgent(llm, "m").run("q", ["x"], LEVELS, "static_L2")
    assert res.usage["cached_calls"] == 1 and llm.stats["api_calls"] == 0


def test_hardneg_metrics_follow_ranks():
    from agentic.run_hardneg import hardneg_metrics

    grades = {"p1": 2, "p2": 1, "n1": 0, "n2": 0, "x": 0}
    pairs = [("p1", "n1", "time"), ("p2", "n2", "attributes")]
    # n1 is ranked first: hard negative on top, above the best relevant; pair (p1, n1) wrong, (p2, n2) right
    m, per_pair = hardneg_metrics(["n1", "p1", "p2", "x", "n2"], grades, pairs)
    assert m == {"hn_top1": 1.0, "hn_above_pos": 1.0, "pair_acc": 0.5}
    assert [p["correct"] for p in per_pair] == [0.0, 1.0]
    assert [p["diff_type"] for p in per_pair] == ["time", "attributes"]

    m, _ = hardneg_metrics(["p1", "x", "n1", "p2", "n2"], grades, pairs)
    assert m == {"hn_top1": 0.0, "hn_above_pos": 0.0, "pair_acc": 1.0}


def test_read_hardneg_bench(tmp_path):
    from agentic.run_hardneg import read_bench

    (tmp_path / "queries.tsv").write_text("q1\tbirths by month\n", encoding="utf-8")
    (tmp_path / "qrels.tsv").write_text("q1\ta\t2\nq1\tb\t0\n", encoding="utf-8")
    (tmp_path / "pools.json").write_text('{"q1": ["b", "a"]}', encoding="utf-8")
    (tmp_path / "hardnegs.csv").write_text("qid,pos_doc,neg_doc,diff_type\nq1,a,b,time\n", encoding="utf-8")
    queries, qrels, pools, pairs = read_bench(tmp_path)
    assert queries == {"q1": "births by month"}
    assert qrels == {"q1": {"a": 2, "b": 0}}
    assert pools == {"q1": ["b", "a"]}
    assert pairs == {"q1": [("a", "b", "time")]}
