"""Summarize a run_eval CSV: means with 95% bootstrap intervals and paired tests between conditions.

    python -m agentic.analyze results/m4_results.csv --out results/m4_summary.csv

summary rows: label set, condition, number of queries, mean and 95% interval of each metric, mean tokens.
paired rows:  condition vs baseline on the same queries: mean difference, wins/losses and the p-value of
              the paired randomization test from evaluation/open_corpus.py.
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
import open_corpus as oc  # noqa: E402

METRICS = ("ndcg@5", "ndcg@10")
BASELINES = ("a_bm25", "static_L2")


def bootstrap_interval(values: list[float], draws: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling queries with replacement."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for m in METRICS:
            r[m] = float(r[m])
        r["total_tokens"] = int(r.get("total_tokens") or 0)
    return rows


def by_query(rows: list[dict], label_set: str, condition: str) -> dict[str, dict]:
    return {r["qid"]: r for r in rows if r["label_set"] == label_set and r["condition"] == condition}


def summary(rows: list[dict]) -> list[dict]:
    out = []
    for label_set in dict.fromkeys(r["label_set"] for r in rows):
        for cond in dict.fromkeys(r["condition"] for r in rows):
            per_query = by_query(rows, label_set, cond)
            if not per_query:
                continue
            row = {"label_set": label_set, "condition": cond, "n_queries": len(per_query)}
            for m in METRICS:
                values = [r[m] for r in per_query.values()]
                low, high = bootstrap_interval(values)
                row.update({m: round(statistics.fmean(values), 4), f"{m}_low": round(low, 4),
                            f"{m}_high": round(high, 4)})
            row["tokens_per_query"] = round(statistics.fmean(r["total_tokens"] for r in per_query.values()))
            out.append(row)
    return out


def paired(rows: list[dict]) -> list[dict]:
    out = []
    for label_set in dict.fromkeys(r["label_set"] for r in rows):
        conditions = list(dict.fromkeys(r["condition"] for r in rows))
        for base in BASELINES:
            base_rows = by_query(rows, label_set, base)
            for cond in conditions:
                cond_rows = by_query(rows, label_set, cond)
                qids = sorted(base_rows.keys() & cond_rows.keys())
                if cond == base or not qids:
                    continue
                for m in METRICS:
                    a = [cond_rows[q][m] for q in qids]
                    b = [base_rows[q][m] for q in qids]
                    out.append({"label_set": label_set, "condition": cond, "vs": base, "metric": m,
                                "n_queries": len(qids), "mean_diff": round(statistics.fmean(a) - statistics.fmean(b), 4),
                                "wins": sum(x > y for x, y in zip(a, b)), "losses": sum(x < y for x, y in zip(a, b)),
                                "p": round(oc.paired_test(a, b), 4)})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/m4_summary.csv"))
    args = ap.parse_args()

    rows = read_rows(args.results)
    summary_rows, paired_rows = summary(rows), paired(rows)
    write_csv(args.out, summary_rows)
    write_csv(args.out.with_name(args.out.stem + "_paired.csv"), paired_rows)
    for r in summary_rows:
        print(f"{r['label_set']:5s} {r['condition']:19s} n={r['n_queries']:2d} "
              f"ndcg@10={r['ndcg@10']:.3f} [{r['ndcg@10_low']:.3f}, {r['ndcg@10_high']:.3f}] "
              f"tokens/q={r['tokens_per_query']:,}")
    for r in paired_rows:
        if r["metric"] == "ndcg@10":
            print(f"{r['label_set']:5s} {r['condition']:19s} vs {r['vs']:9s} diff={r['mean_diff']:+.3f} "
                  f"wins/losses={r['wins']}/{r['losses']} p={r['p']}")


if __name__ == "__main__":
    main()
