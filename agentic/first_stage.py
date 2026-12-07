"""BM25 baseline: rank each query's datasets by title + description and score with NDCG.

    python -m agentic.first_stage --variant original --out results/m4_first_stage.csv

Variants:
  original  title + original description
  ufd, sfd  title + generated description from --descriptions
"""

from __future__ import annotations

import argparse
import csv
import statistics
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="transformers and torch not available")
from autoddg.ranking import compute_ndcg  # noqa: E402
from autoddg.search import SimpleSearchEngine  # noqa: E402

from agentic.data import LABEL_SETS, Benchmark, load, load_generated  # noqa: E402

KS = (5, 10, 15, 20)
VARIANTS = ("original", "ufd", "sfd")


def ndcg(ranking: list[str], grades: dict[str, int], universe: list[str], k: int) -> float:
    """NDCG@k of a ranking. The ideal ranking uses every graded dataset in the universe."""
    gains = [float(grades.get(d, 0)) for d in ranking]
    ideal = sorted((float(grades.get(d, 0)) for d in universe), reverse=True)
    return compute_ndcg(gains, ideal, k)


def doc_texts(bench: Benchmark, variant: str, descriptions: Path | None) -> tuple[dict[str, str], str | None]:
    """Description text per dataset for the chosen variant, and the model that wrote it."""
    if variant == "original":
        return {d: ds.description for d, ds in bench.datasets.items()}, None
    if descriptions is None:
        raise SystemExit(f"--descriptions is required for variant {variant}")
    rows, model = load_generated(descriptions)
    texts = {d: row[variant] for d, row in rows.items() if row.get(variant)}
    missing = len(bench.datasets.keys() - texts.keys())
    if missing:
        print(f"warning: {missing} datasets have no {variant}; they are indexed by title only")
    return texts, model


class BM25Ranker:
    """BM25 over title + description. Each distinct set of datasets is indexed once and reused."""

    def __init__(self, bench: Benchmark, texts: dict[str, str]):
        self.bench, self.texts = bench, texts
        self._engines: dict[tuple[str, ...], SimpleSearchEngine] = {}

    def _engine(self, universe: list[str]) -> SimpleSearchEngine:
        # index in id order so that ties are broken the same way on every run
        key = tuple(sorted(universe))
        if key not in self._engines:
            engine = SimpleSearchEngine("BM25")
            engine.index_documents(
                {d: {"title": self.bench.datasets[d].title, "description": self.texts.get(d, "")} for d in key},
                index_fields={"title": 1, "description": 1})
            self._engines[key] = engine
        return self._engines[key]

    def rank(self, query: str, universe: list[str]) -> list[str]:
        """Every dataset in the universe, best BM25 match first."""
        _, _, ranked = self._engine(universe).search(query, size=len(universe))
        return [doc_id for doc_id, _score, _grade in ranked]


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
    ap.add_argument("--out", type=Path, default=Path("results/m4_first_stage.csv"))
    args = ap.parse_args()

    bench = load()
    for label_set in LABEL_SETS:
        print(f"{label_set}: {len(bench.qids(label_set))} queries kept, "
              f"{len(bench.dropped[label_set])} dropped (no relevant dataset)")
    texts, model = doc_texts(bench, args.variant, args.descriptions)
    rows = run(bench, args.variant, texts)
    for row in rows:
        row["description_model"] = model or ""
    summarize(rows)
    write_rows(args.out, rows, args.variant)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
