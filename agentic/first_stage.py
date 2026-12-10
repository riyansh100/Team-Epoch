"""BM25 baseline: rank each query's datasets by title + description and score with NDCG.

    python -m agentic.first_stage --variant sfd --descriptions ntcir_ddg_labels/descriptions.jsonl \
        --description-model claude-haiku-5-5 --out results/m4_first_stage.csv

Variants:
  original  title + original description
  ufd, sfd  title + generated description from --descriptions

Ranking and NDCG come from evaluation/open_corpus.py, so scores match the team's other evaluations.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
import open_corpus as oc  # noqa: E402

from agentic.data import LABEL_SETS, Benchmark, load, load_generated  # noqa: E402

KS = (5, 10, 15, 20)
VARIANTS = ("original", "ufd", "sfd")


def ndcg(ranking: list[str], grades: dict[str, int], universe: list[str], k: int) -> float:
    """NDCG@k of a ranking. The ideal ranking uses every graded dataset in the universe."""
    return oc.ndcg(ranking, grades, k, set(universe))


def doc_texts(bench: Benchmark, variant: str, descriptions: Path | None,
              model: str | None = None) -> tuple[dict[str, str], str | None]:
    """Description text per dataset for the chosen variant, and the model that wrote it."""
    if variant == "original":
        return {d: ds.description for d, ds in bench.datasets.items()}, None
    if descriptions is None:
        raise SystemExit(f"--descriptions is required for variant {variant}")
    rows, model = load_generated(descriptions, model)
    texts = {d: row[variant] for d, row in rows.items() if row.get(variant)}
    missing = len(bench.datasets.keys() - texts.keys())
    if missing:
        print(f"warning: {missing} datasets have no {variant}; they are indexed by title only")
    return texts, model


class BM25Ranker:
    """BM25 over title + description. Each distinct set of datasets is indexed once and reused."""

    def __init__(self, bench: Benchmark, texts: dict[str, str]):
        self.bench, self.texts = bench, texts
        self.engine_cls = oc.make_bm25()
        self._rankers: dict[tuple[str, ...], oc.BM25Ranker] = {}

    def rank(self, query: str, universe: list[str]) -> list[str]:
        """Every dataset in the universe, best BM25 match first (ties keep id order)."""
        key = tuple(sorted(universe))
        if key not in self._rankers:
            docs = {d: {"title": self.bench.datasets[d].title, "description": self.texts.get(d, "")} for d in key}
            self._rankers[key] = oc.BM25Ranker(self.engine_cls, docs, {"title": 1, "description": 1})
        return self._rankers[key].rank(query)


def run(bench: Benchmark, variant: str, texts: dict[str, str]) -> list[dict]:
    """One row of BM25 NDCG scores per query and label set."""
    ranker = BM25Ranker(bench, texts)
    rows = []
    for label_set in LABEL_SETS:
        for qid in bench.qids(label_set):
            universe = bench.universe(label_set, qid)
            grades = bench.grades[label_set][qid]
            ranking = ranker.rank(bench.queries[qid], universe)
            row = {"method": "m4", "condition": "a_bm25", "variant": variant, "label_set": label_set,
                   "qid": qid, "query": bench.queries[qid], "n_docs": len(universe),
                   "n_relevant": sum(g > 0 for g in grades.values())}
            row.update({f"ndcg@{k}": round(ndcg(ranking, grades, universe, k), 4) for k in KS})
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> None:
    """Print mean NDCG per label set."""
    for label_set in LABEL_SETS:
        subset = [r for r in rows if r["label_set"] == label_set]
        if subset:
            means = "  ".join(f"@{k}={statistics.mean(r[f'ndcg@{k}'] for r in subset):.3f}" for k in KS)
            docs = statistics.mean(r["n_docs"] for r in subset)
            print(f"{subset[0]['variant']:9s} {label_set:5s} queries={len(subset):2d} docs/query={docs:6.1f}  {means}")


def write_rows(path: Path, rows: list[dict], variant: str) -> None:
    """Write rows to the CSV, replacing only earlier rows of the same variant."""
    kept = []
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["variant"] != variant]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(kept + rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, default="original")
    ap.add_argument("--descriptions", type=Path)
    ap.add_argument("--description-model", help="model to use when the descriptions file has several")
    ap.add_argument("--out", type=Path, default=Path("results/m4_first_stage.csv"))
    args = ap.parse_args()

    bench = load()
    for label_set in LABEL_SETS:
        print(f"{label_set}: {len(bench.qids(label_set))} queries kept, "
              f"{len(bench.dropped[label_set])} dropped (no relevant dataset)")
    texts, model = doc_texts(bench, args.variant, args.descriptions, args.description_model)
    rows = run(bench, args.variant, texts)
    for row in rows:
        row["description_model"] = model or ""
    summarize(rows)
    write_rows(args.out, rows, args.variant)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
