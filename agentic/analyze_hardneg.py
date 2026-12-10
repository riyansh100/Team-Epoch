"""Summarize the output of run_hardneg.py.

    python -m agentic.analyze_hardneg

Reads results/m4_hardneg.csv and results/m4_hardneg_pairs.csv. Writes:
  m4_hardneg_summary.csv  mean scores, tokens and expansion counts per condition
  m4_hardneg_by_type.csv  pair accuracy for each kind of difference (time, attributes, ...)
  m4_hardneg_paired.csv   each condition against BM25 and against static_L2, query by query

Pair accuracy is compared pair by pair. Pairs from the same query are related, so treat its
p-values as a rough guide.
"""

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "evaluation"))
import open_corpus as oc  # noqa: E402

QUERY_METRICS = ("ndcg@5", "ndcg@10", "hn_top1", "hn_above_pos")
EXPAND_COLUMNS = ("expands_L1", "expands_L2", "expands_L3")


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def expansions(row: dict) -> int:
    return sum(int(row.get(col) or 0) for col in EXPAND_COLUMNS)


def compare(name: str, base: str, metric: str, a: list[float], b: list[float]) -> dict:
    """Mean difference a - b, wins and losses, and the paired test p-value."""
    return {"condition": name, "vs": base, "metric": metric, "n": len(a),
            "mean_diff": round(statistics.fmean(a) - statistics.fmean(b), 4),
            "wins": sum(x > y for x, y in zip(a, b)), "losses": sum(x < y for x, y in zip(a, b)),
            "p": round(oc.paired_test(a, b), 4)}


def main() -> None:
    rows = read_csv(RESULTS / "m4_hardneg.csv")
    pairs = read_csv(RESULTS / "m4_hardneg_pairs.csv")
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    diff_types = sorted({p["diff_type"] for p in pairs})

    # per condition: query rows keyed by qid, pair scores keyed by (qid, relevant, negative)
    by_query = {c: {r["qid"]: r for r in rows if r["condition"] == c} for c in conditions}
    by_pair = {c: {(p["qid"], p["pos_doc"], p["neg_doc"]): float(p["correct"]) for p in pairs if p["condition"] == c}
               for c in conditions}

    summary = []
    for c in conditions:
        query_rows = list(by_query[c].values())
        row = {"condition": c, "n_queries": len(query_rows), "n_pairs": len(by_pair[c])}
        for m in QUERY_METRICS:
            row[m] = round(statistics.fmean(float(r[m]) for r in query_rows), 4)
        row["pair_acc"] = round(statistics.fmean(by_pair[c].values()), 4)
        row["tokens_per_query"] = round(statistics.fmean(int(r.get("total_tokens") or 0) for r in query_rows))
        row["queries_with_expansion"] = sum(expansions(r) > 0 for r in query_rows)
        row["expansion_requests"] = sum(expansions(r) for r in query_rows)
        row["fallbacks"] = sum(r.get("fallback") == "True" for r in query_rows)
        summary.append(row)

    by_type = []
    for c in conditions:
        row = {"condition": c}
        for t in diff_types:
            scores = [float(p["correct"]) for p in pairs if p["condition"] == c and p["diff_type"] == t]
            row[f"{t} (n={len(scores)})"] = round(statistics.fmean(scores), 4) if scores else ""
        by_type.append(row)

    paired = []
    for base in ("a_bm25", "static_L2"):
        if base not in by_query:
            continue
        for c in conditions:
            if c == base:
                continue
            qids = sorted(by_query[c].keys() & by_query[base].keys())
            for m in ("ndcg@10", "hn_top1", "hn_above_pos"):
                a = [float(by_query[c][q][m]) for q in qids]
                b = [float(by_query[base][q][m]) for q in qids]
                paired.append(compare(c, base, m, a, b))
            keys = sorted(by_pair[c].keys() & by_pair[base].keys())
            paired.append(compare(c, base, "pair_acc (per pair)",
                                  [by_pair[c][k] for k in keys], [by_pair[base][k] for k in keys]))

    write_csv(RESULTS / "m4_hardneg_summary.csv", summary)
    write_csv(RESULTS / "m4_hardneg_by_type.csv", by_type)
    write_csv(RESULTS / "m4_hardneg_paired.csv", paired)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
