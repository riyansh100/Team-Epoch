"""Run the agent on the Direction 3 hard-negative pools.

A hard negative is a dataset on the same topic as a relevant one that misses the query on one
point (time, place, columns or level of detail). Each query's pool holds its relevant datasets,
its hard negatives and some random ones. Grades come from the pool's qrels.tsv (LLM labels).

    python -m agentic.run_hardneg --bench ../Team-Epoch-d3/direction3/out/benchmark_strict \
        --model claude-haiku-5-5 --variant sfd \
        --descriptions ntcir_ddg_labels/descriptions.jsonl --description-model claude-haiku-5-5

As in run_eval.py, BM25 ranks the pool and the agent reorders the top k.
Besides NDCG, three hard-negative scores are written per query:
  hn_top1       1 if the first result is a hard negative
  hn_above_pos  1 if a hard negative is ranked above every relevant dataset
  pair_acc      share of (relevant, hard negative) pairs ranked in the right order
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="transformers and torch not available")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mac"))
import zen_common as zc  # noqa: E402
from claude_cli import ClaudeCLIClient  # noqa: E402

from agentic.agent import CONDITIONS, RerankAgent  # noqa: E402
from agentic.data import load  # noqa: E402
from agentic.first_stage import VARIANTS, BM25Ranker, doc_texts  # noqa: E402
from agentic.run_eval import agent_columns, load_levels, ndcg_scores, selection_metrics, write_csv  # noqa: E402


def read_bench(folder: Path) -> tuple[dict, dict, dict, dict]:
    """Read a benchmark folder. Returns queries, grades, pools and hard-negative pairs, each keyed by query id."""
    folder = Path(folder)

    queries = {}
    for line in (folder / "queries.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            qid, text = line.split("\t", 1)
            queries[qid] = text

    grades: dict[str, dict[str, int]] = {}
    for line in (folder / "qrels.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            qid, doc, grade = line.split("\t")
            grades.setdefault(qid, {})[doc] = int(grade)

    pools = json.loads((folder / "pools.json").read_text(encoding="utf-8"))

    # each pair: (relevant dataset, its hard negative, how they differ)
    pairs: dict[str, list[tuple[str, str, str]]] = {}
    with open(folder / "hardnegs.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pairs.setdefault(row["qid"], []).append((row["pos_doc"], row["neg_doc"], row["diff_type"]))

    return queries, grades, pools, pairs


def hardneg_metrics(ranking: list[str], grades: dict[str, int], pairs: list[tuple[str, str, str]]) -> tuple[dict, list[dict]]:
    """Hard-negative scores for one ranking, plus one row per pair."""
    position = {doc: i for i, doc in enumerate(ranking)}
    hard_negatives = {neg for _, neg, _ in pairs}
    best_relevant = min(position[doc] for doc, grade in grades.items() if grade > 0 and doc in position)

    pair_rows = []
    for relevant, negative, diff_type in pairs:
        right_order = position[relevant] < position[negative]
        pair_rows.append({"pos_doc": relevant, "neg_doc": negative, "diff_type": diff_type,
                          "correct": 1.0 if right_order else 0.0})

    scores = {
        "hn_top1": float(ranking[0] in hard_negatives),
        "hn_above_pos": float(any(position[neg] < best_relevant for neg in hard_negatives)),
        "pair_acc": statistics.fmean(row["correct"] for row in pair_rows) if pair_rows else "",
    }
    return scores, pair_rows


def git_commit(folder: Path) -> str:
    """Short commit id of the benchmark checkout, so results record which version they used."""
    try:
        result = subprocess.run(["git", "-C", str(folder), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def print_summary(rows: list[dict], pair_rows: list[dict], conditions: list[str]) -> None:
    for cond in conditions:
        query_rows = [r for r in rows if r["condition"] == cond]
        pair_scores = [p["correct"] for p in pair_rows if p["condition"] == cond]
        if not query_rows:
            continue

        def mean(key: str) -> float:
            return statistics.fmean(float(r.get(key) or 0) for r in query_rows)

        print(f"  {cond:19s} n={len(query_rows)} ndcg@10={mean('ndcg@10'):.3f} hn_top1={mean('hn_top1'):.3f} "
              f"hn_above_pos={mean('hn_above_pos'):.3f} pair_acc={statistics.fmean(pair_scores):.3f} "
              f"tokens/q={mean('total_tokens'):,.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True, help="benchmark folder (queries, qrels, pools, hardnegs)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", default="static_L2,progressive,progressive_explore")
    ap.add_argument("--variant", default="sfd", choices=VARIANTS, help="text BM25 indexes")
    ap.add_argument("--descriptions", type=Path)
    ap.add_argument("--description-model")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--levels", type=Path, default=Path("results/levels.jsonl"))
    ap.add_argument("--k", type=int, default=20, help="how many BM25 results the agent reorders")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-expands", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--cache", type=Path, default=Path("results/m4_llm_cache.sqlite"))
    ap.add_argument("--out", type=Path, default=Path("results/m4_hardneg.csv"))
    args = ap.parse_args()

    conditions = args.conditions.split(",")
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}")

    queries, grades, pools, pairs = read_bench(args.bench)
    bench_commit = git_commit(args.bench)

    bench = load()
    missing = {doc for pool in pools.values() for doc in pool} - bench.datasets.keys()
    if missing:
        raise SystemExit(f"{len(missing)} pool datasets are not in ntcir_ddg_labels/datasets.csv")

    texts, desc_model = doc_texts(bench, args.variant, args.descriptions, args.description_model)
    ranker = BM25Ranker(bench, texts)
    levels = load_levels(args.levels)
    llm = zc.CachingLLMClient(ClaudeCLIClient(effort=args.effort or None), str(args.cache),
                              send_temperature=False, max_retries=2)
    agent = RerankAgent(llm, args.model, max_turns=args.max_turns, max_expands=args.max_expands,
                        max_tokens=args.max_tokens)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, pair_rows = [], []

    def add_result(info: dict, cond: str, ranking: list[str], extra: dict) -> None:
        qid = info["qid"]
        scores, per_pair = hardneg_metrics(ranking, grades[qid], pairs.get(qid, []))
        rows.append({**info, "condition": cond, "model": "" if cond == "a_bm25" else args.model,
                     **ndcg_scores(ranking, grades[qid], ranking), **scores, **extra})
        pair_rows.extend({"qid": qid, "condition": cond, **p} for p in per_pair)
        print(f"{qid} {cond:19s} ndcg@10={rows[-1]['ndcg@10']:.3f} pair_acc={rows[-1]['pair_acc']}", flush=True)

    with open(args.out.with_suffix(".transcripts.jsonl"), "w", encoding="utf-8") as transcripts:
        try:
            for qid in sorted(pools):
                query = queries[qid]
                bm25_ranking = ranker.rank(query, sorted(pools[qid]))
                top = bm25_ranking[: args.k]
                n_relevant = sum(g > 0 for g in grades[qid].values())
                info = {"method": "m4", "bench": "direction3_ntcir_strict", "bench_commit": bench_commit,
                        "label_set": "llm", "qid": qid, "query": query, "k": args.k,
                        "n_docs": len(pools[qid]), "n_relevant": n_relevant, "n_pairs": len(pairs.get(qid, [])),
                        "recall_at_k": round(sum(grades[qid].get(d, 0) > 0 for d in top) / n_relevant, 4),
                        "variant": args.variant, "description_model": desc_model or "",
                        "effort": args.effort or "default"}

                add_result(info, "a_bm25", bm25_ranking, {})

                for cond in conditions:
                    result = agent.run(query, top, levels, cond)
                    # agent's order for the top k, then the rest in BM25 order
                    ranking = result.ranking + bm25_ranking[args.k:]
                    add_result(info, cond, ranking,
                               {**selection_metrics(result.selected, grades[qid]), **agent_columns(result)})
                    transcripts.write(json.dumps({"qid": qid, "condition": cond, "model": args.model,
                                                  "candidates": top, "transcript": result.transcript},
                                                 ensure_ascii=False) + "\n")
                    transcripts.flush()
        except (zc.FatalAPIError, zc.RetriesExhausted) as e:
            print(f"stopped: {e}  (finished calls are cached; run again to continue)")
        finally:
            if rows:
                write_csv(args.out, rows)
                write_csv(args.out.with_name(args.out.stem + "_pairs.csv"), pair_rows)
                print(f"wrote {len(rows)} rows to {args.out}")
                print_summary(rows, pair_rows, ["a_bm25"] + conditions)


if __name__ == "__main__":
    main()
