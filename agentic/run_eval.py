"""Run the agent conditions and write one row per query and condition.

    python -m agentic.run_eval --model claude-haiku-5-5 --variant sfd \
        --descriptions ntcir_ddg_labels/descriptions.jsonl --description-model claude-haiku-5-5 \
        --label-sets llm --limit 5 --out results/m4_pilot.csv

Claude is called through mac/claude_cli.py (`claude -p`) behind mac/zen_common.CachingLLMClient, the
same client the description generator uses: SQLite cache, retries and token counts.

For each query, BM25 ranks the query's datasets and the top k go to the agent. The final
ranking is the agent's order for the top k, then the rest in BM25 order. A BM25-only row
(a_bm25) is written for the same queries.

Output columns include ndcg@5/10, recall_at_k (share of relevant datasets in the top k),
selection precision/recall, turns, token counts, latency and expansion counts.
Transcripts go to <out>.transcripts.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="transformers and torch not available")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mac"))
import zen_common as zc  # noqa: E402
from claude_cli import ClaudeCLIClient  # noqa: E402

from agentic.agent import CONDITIONS, AgentResult, RerankAgent  # noqa: E402
from agentic.data import LABEL_SETS, load  # noqa: E402
from agentic.first_stage import VARIANTS, BM25Ranker, doc_texts, ndcg  # noqa: E402

USAGE_COLUMNS = ("calls", "cached_calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_s")


def load_levels(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["doc_id"]: r for r in rows}


def ndcg_scores(ranking: list[str], grades: dict[str, int], universe: list[str]) -> dict:
    return {f"ndcg@{k}": round(ndcg(ranking, grades, universe, k), 4) for k in (5, 10)}


def selection_metrics(selected: list[str], grades: dict[str, int]) -> dict:
    """Precision and recall of the datasets the agent selected."""
    relevant = {d for d, g in grades.items() if g > 0}
    hits = len(set(selected) & relevant)
    return {"sel_n": len(selected),
            "sel_precision": round(hits / len(selected), 4) if selected else "",
            "sel_recall": round(hits / len(relevant), 4) if relevant else ""}


def agent_columns(res: AgentResult) -> dict:
    return {"turns": res.turns, **{k: res.usage[k] for k in USAGE_COLUMNS},
            **{f"expands_{lv}": n for lv, n in res.expands.items()},
            "invalid_requests": res.invalid_requests, "fallback": res.fallback, "forced_final": res.forced_final}


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))  # union of columns, in first-seen order
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict], label_sets: list[str], conditions: list[str]) -> None:
    for label_set in label_sets:
        for cond in ["a_bm25"] + conditions:
            subset = [r for r in rows if r["label_set"] == label_set and r["condition"] == cond]
            if subset:
                tokens = statistics.mean(int(r.get("total_tokens") or 0) for r in subset)
                print(f"  {label_set:5s} {cond:11s} n={len(subset):2d}"
                      f" ndcg@5={statistics.mean(r['ndcg@5'] for r in subset):.3f}"
                      f" ndcg@10={statistics.mean(r['ndcg@10'] for r in subset):.3f} tokens/q={tokens:,.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--label-sets", default=",".join(LABEL_SETS))
    ap.add_argument("--variant", default="original", choices=VARIANTS)
    ap.add_argument("--descriptions", type=Path)
    ap.add_argument("--description-model", help="model to use when the descriptions file has several")
    ap.add_argument("--effort", default="low", help="--effort passed to Claude Code ('' = default)")
    ap.add_argument("--levels", type=Path, default=Path("results/levels.jsonl"))
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, help="first N queries per label set (pilot)")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-expands", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--cache", type=Path, default=Path("results/m4_llm_cache.sqlite"))
    ap.add_argument("--out", type=Path, default=Path("results/m4_results.csv"))
    args = ap.parse_args()

    conditions, label_sets = args.conditions.split(","), args.label_sets.split(",")
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}")

    bench = load()
    texts, desc_model = doc_texts(bench, args.variant, args.descriptions, args.description_model)
    ranker = BM25Ranker(bench, texts)
    levels = load_levels(args.levels)
    level_sources = next(iter(levels.values()))["sources"]
    llm = zc.CachingLLMClient(ClaudeCLIClient(effort=args.effort or None), str(args.cache), send_temperature=False,
                              max_retries=2)
    agent = RerankAgent(llm, args.model, max_turns=args.max_turns, max_expands=args.max_expands,
                        max_tokens=args.max_tokens)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(args.out.with_suffix(".transcripts.jsonl"), "w", encoding="utf-8") as transcripts:
        try:
            for label_set in label_sets:
                for qid in bench.qids(label_set)[: args.limit]:
                    query, grades = bench.queries[qid], bench.grades[label_set][qid]
                    universe = bench.universe(label_set, qid)
                    bm25 = ranker.rank(query, universe)
                    top = bm25[: args.k]
                    n_relevant = sum(g > 0 for g in grades.values())
                    base = {"method": "m4", "model": "", "label_set": label_set, "qid": qid, "query": query,
                            "k": args.k, "n_docs": len(universe), "n_relevant": n_relevant,
                            "recall_at_k": round(sum(grades.get(d, 0) > 0 for d in top) / n_relevant, 4),
                            "variant": args.variant, "description_model": desc_model or "",
                            "effort": args.effort or "default",
                            "levels_L2": level_sources["L2"], "levels_L3_profile": level_sources["L3_profile"]}

                    rows.append({**base, "condition": "a_bm25", **ndcg_scores(bm25, grades, universe)})
                    print(f"{label_set} {qid} a_bm25 ndcg@10={rows[-1]['ndcg@10']:.3f} "
                          f"recall@{args.k}={base['recall_at_k']:.2f}", flush=True)

                    for cond in conditions:
                        res = agent.run(query, top, levels, cond)
                        ranking = res.ranking + bm25[args.k:]
                        rows.append({**base, "condition": cond, "model": args.model,
                                     **ndcg_scores(ranking, grades, universe),
                                     **selection_metrics(res.selected, grades), **agent_columns(res)})
                        transcripts.write(json.dumps({"label_set": label_set, "qid": qid, "condition": cond,
                                                      "model": args.model, "candidates": top,
                                                      "transcript": res.transcript}, ensure_ascii=False) + "\n")
                        transcripts.flush()
                        print(f"{label_set} {qid} {cond:11s} ndcg@10={rows[-1]['ndcg@10']:.3f} "
                              f"tok={res.usage['total_tokens']:6d} turns={res.turns} exp={res.expands} "
                              f"fb={res.fallback}", flush=True)
        except (zc.FatalAPIError, zc.RetriesExhausted) as e:
            print(f"stopped: {e}  (finished calls are cached; re-run to continue)")
        finally:
            if rows:
                write_csv(args.out, rows)
                print(f"wrote {len(rows)} rows to {args.out}")
                print_summary(rows, label_sets, conditions)


if __name__ == "__main__":
    main()
