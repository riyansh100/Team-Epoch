"""Load queries, datasets and relevance grades from ntcir_ddg_labels/.

Two label sets:
  human  original grades; each query is ranked over its own judged datasets
  llm    LLM grades; each query is ranked over all datasets

Queries with no relevant dataset in a label set are skipped for that set.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

LABELS_DIR = Path(__file__).resolve().parent.parent / "ntcir_ddg_labels"
LABEL_SETS = ("human", "llm")
LABEL_FILES = {"human": "human_labels.csv", "llm": "llm_labels.csv"}


@dataclass
class Dataset:
    doc_id: str
    title: str
    description: str
    publisher: str
    n_rows: int | None
    n_cols: int | None
    columns: list[str] = field(default_factory=list)


@dataclass
class Benchmark:
    queries: dict[str, str]                       # qid -> query text
    datasets: dict[str, Dataset]                  # doc_id -> metadata
    grades: dict[str, dict[str, dict[str, int]]]  # label set -> qid -> doc_id -> grade (0, 1 or 2)
    dropped: dict[str, list[str]]                 # label set -> qids with no relevant dataset

    def qids(self, label_set: str) -> list[str]:
        return sorted(self.grades[label_set])

    def universe(self, label_set: str, qid: str) -> list[str]:
        """Datasets to rank for a query: its judged datasets (human) or all datasets (llm)."""
        if label_set == "human":
            return sorted(self.grades["human"][qid])
        return sorted(self.datasets)


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_int(value: str | None) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_dataset(row: dict) -> Dataset:
    try:
        columns = json.loads(row.get("table_header") or "[]")
    except json.JSONDecodeError:
        columns = []
    return Dataset(doc_id=row["doc_id"], title=row.get("title") or "", description=row.get("description") or "",
                   publisher=row.get("publisher") or "", n_rows=_to_int(row.get("n_rows")),
                   n_cols=_to_int(row.get("n_cols")), columns=[str(c) for c in columns])


def load(labels_dir: Path = LABELS_DIR) -> Benchmark:
    """Read the label CSVs into a Benchmark."""
    queries = {r["qid"]: r["query"] for r in _read_csv(labels_dir / "queries.csv")}
    datasets = {r["doc_id"]: _to_dataset(r) for r in _read_csv(labels_dir / "datasets.csv")}

    grades, dropped = {}, {}
    for label_set in LABEL_SETS:
        by_query: dict[str, dict[str, int]] = {}
        for r in _read_csv(labels_dir / LABEL_FILES[label_set]):
            by_query.setdefault(r["qid"], {})[r["doc_id"]] = int(r["grade"])

        unknown = {d for per_query in by_query.values() for d in per_query} - datasets.keys()
        if unknown:
            raise ValueError(f"{LABEL_FILES[label_set]}: {len(unknown)} doc ids not in datasets.csv")

        has_relevant = {q for q, per_query in by_query.items() if max(per_query.values()) > 0}
        grades[label_set] = {q: by_query[q] for q in sorted(has_relevant)}
        dropped[label_set] = sorted(set(queries) - has_relevant)
    return Benchmark(queries=queries, datasets=datasets, grades=grades, dropped=dropped)


def load_generated(path: Path, model: str | None = None) -> tuple[dict[str, dict], str]:
    """Generated descriptions by dataset id, and the model that wrote them.

    Rows with an error are skipped; a later row for the same id replaces an earlier one.
    A file with several models (like ntcir_ddg_labels/descriptions.jsonl) needs `model` to pick one.
    """
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if not row.get("error") and (model is None or row.get("model") == model):
                    rows[row.get("doc_id") or row["id"]] = row
    models = {r["model"] for r in rows.values()}
    if len(models) != 1:
        raise ValueError(f"{path}: expected descriptions from one model, found {models or 'none'}; pick one with model")
    return rows, models.pop()
