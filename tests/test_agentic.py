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
    assert len(ranker._engines) == 2  # one index for the judged datasets, one for all datasets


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
    assert lv["sources"] == {"L1_topic": False, "L2": "original", "L3_profile": False}
    gen = {"ufd": "A short UFD. Second sentence.", "topic": "Public Health"}
    lv = build(ds, None, gen)
    assert "A short UFD." in lv["L0"] and "Topic: Public Health" in lv["L1"] and lv["L2"] == gen["ufd"]


def test_first_sentence():
    assert first_sentence("One. Two.") == "One."
    assert first_sentence("") == ""


# Agent and CLI client, with a scripted runner instead of the real command

from agentic.agent import RerankAgent, parse_json  # noqa: E402
from agentic.claude_client import ClaudeCLIClient, ClaudeCLIError, serialize  # noqa: E402


def fake_runner(replies):
    """Return a runner that answers with the given texts in order and fixed usage."""
    it = iter(replies)

    def run(system, user, model, timeout):
        return {"is_error": False, "result": next(it), "duration_ms": 5,
                "usage": {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 0,
                          "output_tokens": 7}, "modelUsage": {model: {}}}
    return run


LEVELS = {d: {"L0": f"{d} l0", "L1": f"{d} l1", "L2": f"{d} l2", "L3": f"{d} l3"} for d in ("x", "y", "z")}


def test_parse_json_handles_fences_and_prose():
    assert parse_json('Sure:\n```json\n{"action": "final", "ranking": ["D1"]}\n```') == {"action": "final",
                                                                                        "ranking": ["D1"]}
    assert parse_json('{"a": "brace } in string"}') == {"a": "brace } in string"}
    assert parse_json("no json") is None
    assert parse_json('{broken {"action": "final"}') == {"action": "final"}


def test_serialize_multiturn():
    sys_, user = serialize([{"role": "system", "content": "S"}, {"role": "user", "content": "u1"},
                            {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}])
    assert sys_ == "S" and "<assistant>\na1" in user and user.endswith("u2")


def test_static_condition_ranks_and_counts_tokens(tmp_path):
    llm = ClaudeCLIClient(str(tmp_path / "c.sqlite"),
                          runner=fake_runner(['{"action":"final","ranking":["D3","D1"],"selected":["D3"]}']))
    res = RerankAgent(llm, "m").run("q", ["x", "y", "z"], LEVELS, "static_L2")
    assert res.ranking == ["z", "x", "y"]  # omitted D2 appended in BM25 order
    assert res.selected == ["z"] and not res.fallback
    assert res.usage["total_tokens"] == 117 and res.usage["calls"] == 1


def test_progressive_expands_then_finalizes():
    llm = ClaudeCLIClient(None, runner=fake_runner([
        '{"action":"expand","requests":[{"doc":"D2","level":"L1"},{"doc":"D9","level":"L1"},'
        '{"doc":"D2","level":"L1"}]}',
        '{"action":"final","ranking":["D2","D1","D3"],"selected":["D2"]}']))
    res = RerankAgent(llm, "m").run("q", ["x", "y", "z"], LEVELS, "progressive")
    assert res.ranking == ["y", "x", "z"] and res.turns == 2
    assert res.expands["L1"] == 1 and res.invalid_requests == 2  # unknown doc + duplicate level
    assert "y l1" in res.transcript[1]["sent"]
    assert res.usage["total_tokens"] == 2 * 117


def test_unparseable_twice_falls_back_to_bm25():
    llm = ClaudeCLIClient(None, runner=fake_runner(["nonsense", "still nonsense"]))
    res = RerankAgent(llm, "m").run("q", ["x", "y", "z"], LEVELS, "static_L3")
    assert res.fallback and res.ranking == ["x", "y", "z"] and res.turns == 2


def test_expand_budget_forces_final():
    # budget 1: the first round asks for 2 expansions and gets only 1; asking again forces the final answer
    llm = ClaudeCLIClient(None, runner=fake_runner([
        '{"action":"expand","requests":[{"doc":"D1","level":"L2"},{"doc":"D2","level":"L2"}]}',
        '{"action":"expand","requests":[{"doc":"D3","level":"L2"}]}',
        '{"action":"final","ranking":["D1"],"selected":[]}']))
    res = RerankAgent(llm, "m", max_expands=1).run("q", ["x", "y", "z"], LEVELS, "progressive")
    assert res.expands["L2"] == 1 and res.forced_final and res.turns == 3 and res.ranking[0] == "x"
    assert "FORCE" not in res.transcript[-1]["sent"] and "Budget exhausted" in res.transcript[-1]["sent"]


def test_cache_replays_without_calling(tmp_path):
    db = str(tmp_path / "c.sqlite")
    reply = ['{"action":"final","ranking":["D1"],"selected":[]}']
    RerankAgent(ClaudeCLIClient(db, runner=fake_runner(reply)), "m").run("q", ["x"], LEVELS, "static_L2")
    llm = ClaudeCLIClient(db, runner=fake_runner([]))  # would raise StopIteration if called
    res = RerankAgent(llm, "m").run("q", ["x"], LEVELS, "static_L2")
    assert res.usage["cached_calls"] == 1 and llm.stats["api_calls"] == 0


def test_limit_and_login_errors_stop_without_retry():
    for text, kind in (("Claude usage limit reached", "limit"), ("Please run /login", "auth")):
        llm = ClaudeCLIClient(None, runner=lambda *a, t=text: {"is_error": True, "result": t})
        try:
            llm.chat_completions_create("m", [{"role": "user", "content": "q"}])
            raise AssertionError("no error raised")
        except ClaudeCLIError as e:
            assert e.kind == kind and llm.stats["api_calls"] == 1
