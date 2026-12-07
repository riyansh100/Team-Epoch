"""Summarise what generating the UFD/SFD cost per table, from the generation logs, for the cost-vs-quality chart.

The logs (one JSON line per table with per-step usage and latency) are written by mac/generate_descriptions.py and
are not in the repo. Only the summary is: generation_cost.json.

    python notebooks/method2_data/export_generation_cost.py \
        --log claude-haiku-5-5=/path/to/haiku55/descriptions.jsonl \
        --log claude-sonnet-5-5=/path/to/sonnet55/descriptions.jsonl

Latency is the sum of each AutoDDG step's LLM call time for the successful attempt (semantic profile, topic, UFD,
SFD); cost is the API-equivalent price Claude Code reported (we ran on a subscription, so nothing was billed).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def summarise(path: Path, ids: set[str]) -> dict:
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r["id"] in ids and not r.get("error"):
            rows[r["id"]] = r  # last successful attempt, as in descriptions.jsonl
    steps = lambda r, k: [s.get(k, 0) or 0 for s in r["usage"].values()]  # noqa: E731
    lat = [sum(steps(r, "latency_s")) for r in rows.values()]
    calls = [sum(steps(r, "calls")) for r in rows.values()]
    cost = [sum(steps(r, "cost_usd")) for r in rows.values()]
    return {"tables": len(rows), "median_seconds": round(st.median(lat), 1), "mean_seconds": round(st.mean(lat), 1),
            "total_hours": round(sum(lat) / 3600, 2), "mean_calls": round(st.mean(calls), 1),
            "api_equivalent_usd_total": round(sum(cost), 2),
            "api_equivalent_usd_per_table": round(sum(cost) / len(rows), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", action="append", required=True, help="MODEL=path/to/descriptions.jsonl")
    args = ap.parse_args()
    ids = set(pd.read_csv(ROOT / "ntcir_ddg_labels" / "datasets.csv").doc_id)
    out = {m: summarise(Path(p).expanduser(), ids) for m, p in (x.split("=", 1) for x in args.log)}
    (HERE / "generation_cost.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
