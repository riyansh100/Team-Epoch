"""Rebuild every Direction 3 result table from the committed labels, with no LLM calls and no raw data.

  python reproduce.py            # writes repro/ and checks it against the committed results
  python reproduce.py --out DIR  # somewhere else

Steps per benchmark: build_pools.py (strict hard-negative labels -> pools, seed 0) and eval_hardneg.py
(BM25 over Original / Original+cols / UFD / SFD). Inputs:
  NTCIR    ../ntcir_ddg_labels (Rex's release, incl. descriptions.jsonl) + out/candidates_strict.csv
  ACORDAR  acordar/acordar_labels_136 + acordar/out136/candidates_strict_v2.csv
           + acordar/out136/descriptions/descriptions.jsonl
The script exits non-zero if a rebuilt pool or summary.csv differs from the committed one.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
NTCIR = HERE.parent / "ntcir_ddg_labels"
ACORDAR = HERE / "acordar" / "acordar_labels_136"
A136 = HERE / "acordar" / "out136"

# (name, labels, candidates, committed benchmark dir, [(committed results dir, eval extra args)])
RUNS = [
    ("ntcir", NTCIR, HERE / "out/candidates_strict.csv", HERE / "out/benchmark_strict", [
        (HERE / "out/results_strict", []),
        (HERE / "out/results_ddg_haiku", ["--descriptions", NTCIR / "descriptions.jsonl", "--desc-model", "claude-haiku-5-5"]),
        (HERE / "out/results_ddg_sonnet", ["--descriptions", NTCIR / "descriptions.jsonl", "--desc-model", "claude-sonnet-5-5"]),
    ]),
    ("acordar", ACORDAR, A136 / "candidates_strict_v2.csv", A136 / "benchmark_strict_v2", [
        (A136 / "results_strict_v2", []),
        (A136 / "results_ddg", ["--descriptions", A136 / "descriptions/descriptions.jsonl"]),
    ]),
]


def run(script, *args):
    cmd = [sys.executable, str(HERE / script), *map(str, args)]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def same_table(a, b):
    x, y = pd.read_csv(a), pd.read_csv(b)
    key = list(x.columns[:2])
    x, y = x.sort_values(key).reset_index(drop=True), y.sort_values(key).reset_index(drop=True)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False
    num = x.select_dtypes("number").columns
    return x.drop(columns=num).equals(y.drop(columns=num)) and ((x[num] - y[num]).abs().fillna(0) < 1e-3).all().all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "repro"))
    args = ap.parse_args()
    out = Path(args.out)
    bad = []
    for name, labels, cand, bench_ref, evals in RUNS:
        bench = out / name / "benchmark"
        run("build_pools.py", "--labels", labels, "--candidates", cand, "--out", bench)
        for f in ("pools.json", "qrels.tsv", "hardnegs.csv"):
            if (bench / f).read_text(encoding="utf-8").split() != (bench_ref / f).read_text(encoding="utf-8").split():
                bad.append(bench / f)
        for res_ref, extra in evals:
            res = out / name / res_ref.name
            run("eval_hardneg.py", "--labels", labels, "--bench", bench, "--out", res, *extra)
            for f in ("summary.csv", "pair_acc_by_type.csv"):
                if not same_table(res / f, res_ref / f):
                    bad.append(res / f)
    print()
    if bad:
        print("DIFFERS from the committed version:\n  " + "\n  ".join(map(str, bad)))
        sys.exit(1)
    print(f"All pools and result tables match the committed ones. Output in {out}")


if __name__ == "__main__":
    main()
