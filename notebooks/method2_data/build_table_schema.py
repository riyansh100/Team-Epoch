"""Export each dataset's column names and a few example values, for 03_modern_retrieval.ipynb.

The notebook needs to know what is *inside* each table (to build the LLM-free "schema text" and the per-column
vectors), but tables.jsonl (notebook 01's output, ~100 MB with 100-row samples) is not in the repo. This script keeps
only what the notebook uses: every column name plus up to 3 distinct example values per column, cut to 40 characters.

It reads the same row per dataset that generation used (the last row for each id in tables.jsonl; see
mac/generate_descriptions.py), so the columns match what AutoDDG saw.

    python notebooks/method2_data/build_table_schema.py --tables /path/to/intermediate/tables.jsonl

On Colab, tables.jsonl is in the Drive folder written by notebook 01.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAX_EXAMPLES, MAX_CHARS = 3, 40


def examples(col: pd.Series) -> list[str]:
    out = []
    for v in col:
        v = " ".join(str(v).split())
        if v and v.lower() not in {"nan", "none", "null"} and v not in out:
            out.append(v if len(v) <= MAX_CHARS else v[:MAX_CHARS - 1] + "…")
        if len(out) == MAX_EXAMPLES:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "table_schema.jsonl")
    args = ap.parse_args()

    ids = set(pd.read_csv(ROOT / "ntcir_ddg_labels" / "datasets.csv").doc_id)
    by_id = {}
    with open(args.tables) as f:
        for line in f:
            t = json.loads(line)
            by_id[t["id"]] = t  # last row wins, as in mac/generate_descriptions.py
    missing = sorted(i for i in ids if i not in by_id or by_id[i].get("error") or not by_id[i].get("sample_csv"))
    assert not missing, f"{len(missing)} datasets have no usable table: {missing[:3]}"

    with open(args.out, "w") as out:
        for doc_id in sorted(ids):
            t = by_id[doc_id]
            sample = pd.read_csv(io.StringIO(t["sample_csv"]), dtype=str, keep_default_na=False)
            cols = [{"name": str(c), "examples": examples(sample[c])} for c in sample.columns]
            out.write(json.dumps({"doc_id": doc_id, "n_rows": t["n_rows"], "n_cols": len(cols), "columns": cols},
                                 ensure_ascii=False) + "\n")
    print(f"wrote {len(ids)} tables to {args.out.name} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
