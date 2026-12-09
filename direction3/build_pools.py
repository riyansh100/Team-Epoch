"""Step 3: turn verified candidates into an evaluation benchmark in notebook 02's format.

Pool per query = all relevant datasets + verified hard negatives + N random grade-0 datasets.
Writes <out>/queries.tsv, qrels.tsv, pools.json (same layout as benchmark/ in notebook 01/02)
and hardnegs.csv (qid, pos_doc, neg_doc, diff_type) for the pairwise metric.

Before verification you can run with --accept-unverified to get a first pool from the raw candidates.
Usage:
  python build_pools.py --labels ../Team-Epoch/ntcir_ddg_labels --candidates out/candidates.csv --out out/benchmark_hardneg
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from common import load_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", default="out/benchmark_hardneg")
    ap.add_argument("--labels-source", choices=["llm", "human"], default="llm")
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--max-hard", type=int, default=10, help="hard negatives kept per query (highest sim first)")
    ap.add_argument("--accept-unverified", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    queries, datasets, llm, human = load_labels(args.labels)
    labels = llm if args.labels_source == "llm" else human
    cand = pd.read_csv(args.candidates, dtype=str).fillna("")
    if not args.accept_unverified:
        cand = cand[cand.is_hard_negative.str.lower().isin(["1", "yes", "true", "y"])]
    cand["sim_to_pos"] = cand.sim_to_pos.astype(float)

    grade = {(r.qid, r.doc_id): int(r.grade) for r in labels.itertuples()}
    all_ids = sorted(datasets.doc_id)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pools, qrels_lines, q_lines, hn_rows = {}, [], [], []
    for q in queries.itertuples():
        pos = [d for d in all_ids if grade.get((q.qid, d), 0) > 0]
        hard = cand[cand.qid == q.qid].sort_values("sim_to_pos", ascending=False).head(args.max_hard)
        if not pos or hard.empty:
            continue
        hard_ids = hard.neg_doc.tolist()
        rest = [d for d in all_ids if d not in pos and d not in hard_ids and grade.get((q.qid, d), 0) == 0]
        rand_ids = rng.sample(rest, min(args.n_random, len(rest)))
        pool = sorted(set(pos) | set(hard_ids) | set(rand_ids))
        pools[q.qid] = pool
        q_lines.append(f"{q.qid}\t{q.query}")
        qrels_lines += [f"{q.qid}\t{d}\t{grade.get((q.qid, d), 0)}" for d in pool]
        for r in hard.itertuples():
            hn_rows.append({"qid": q.qid, "pos_doc": r.pos_doc, "neg_doc": r.neg_doc,
                            "diff_type": r.diff_type or r.diff_hint})
    (out / "queries.tsv").write_text("\n".join(q_lines) + "\n", encoding="utf-8")
    (out / "qrels.tsv").write_text("\n".join(qrels_lines) + "\n", encoding="utf-8")
    (out / "pools.json").write_text(json.dumps(pools, indent=1), encoding="utf-8")
    pd.DataFrame(hn_rows).to_csv(out / "hardnegs.csv", index=False)
    sizes = [len(p) for p in pools.values()]
    print(f"{len(pools)} queries, pool size {min(sizes)}-{max(sizes)} (mean {sum(sizes)/len(sizes):.1f}), "
          f"{len(hn_rows)} hard-negative pairs -> {out}")


if __name__ == "__main__":
    main()
