"""Step 4: score description variants on the hard-negative benchmark.

Variants:
  Original      - title + original Data.gov description
  Original+cols - title + description + column names (cheap "structured metadata" control)
  UFD / SFD     - from descriptions.jsonl (Rex's baseline: {"id","ufd","sfd","model"} per line)
  <name>        - any extra jsonl given with --extra name=path:field (e.g. Riyansh's multi-level output)

Retriever: BM25 (rank_bm25, whole pool ranked). Plug in dense/rerank from Direction 2 by adding a function to
RETRIEVERS that returns one score per pool document.

Metrics, averaged over queries:
  ndcg@5, ndcg@10       gain 2^rel-1, same as autoddg.ranking.compute_ndcg
  hn_top1               share of queries whose top-ranked dataset is a hard negative
  hn_above_pos          share of queries where some hard negative outranks the best relevant dataset
  pair_acc              share of (relevant, its hard negative) pairs ranked in the right order (ties count 0.5)
and pair_acc broken down by diff_type.

Usage:
  python eval_hardneg.py --labels ../Team-Epoch/ntcir_ddg_labels --bench out/benchmark_hardneg \
      [--descriptions descriptions.jsonl] [--extra multilevel=ml.jsonl:summary] --out out/results
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from common import doc_text, load_labels


def read_bench(bench):
    b = Path(bench)
    queries = dict(l.split("\t", 1) for l in b.joinpath("queries.tsv").read_text(encoding="utf-8").splitlines() if l.strip())
    qrels = {}
    for l in b.joinpath("qrels.tsv").read_text(encoding="utf-8").splitlines():
        if l.strip():
            q, d, r = l.split("\t")
            qrels.setdefault(q, {})[d] = int(r)
    pools = json.loads(b.joinpath("pools.json").read_text(encoding="utf-8"))
    hn = pd.read_csv(b / "hardnegs.csv")
    return queries, qrels, pools, hn


def read_jsonl(path, field, model=None):
    """{dataset id: text}. Accepts "id" (generate_descriptions.py output) or "doc_id" (ntcir_ddg_labels/
    descriptions.jsonl); with model=..., keeps only that model's rows (the NTCIR file holds Haiku and Sonnet)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error") or not r.get(field) or (model and r.get("model") != model):
            continue
        v = r[field]
        out[r.get("id") or r["doc_id"]] = v if isinstance(v, str) else json.dumps(v)
    return out


def ndcg(ranked_rels, k):
    dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ranked_rels[:k]))
    ideal = sorted(ranked_rels, reverse=True)
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal[:k]))
    return dcg / idcg if idcg else 0.0


def bm25_scores(query, texts):
    return BM25Okapi([t.lower().split() for t in texts]).get_scores(query.lower().split())


RETRIEVERS = {"BM25": bm25_scores}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--descriptions", help="descriptions.jsonl with ufd/sfd")
    ap.add_argument("--desc-model", help="only use --descriptions rows of this model, e.g. claude-haiku-5-5")
    ap.add_argument("--extra", action="append", default=[], help="name=path.jsonl:field")
    ap.add_argument("--missing", choices=["original", "empty"], default="original",
                    help="text used when a generated description is missing")
    ap.add_argument("--out", default="out/results")
    args = ap.parse_args()

    _, datasets, _, _ = load_labels(args.labels)
    meta = {r["doc_id"]: r for r in datasets.to_dict("records")}
    queries, qrels, pools, hn = read_bench(args.bench)

    variants = {
        "Original": lambda d: doc_text(meta[d], with_header=False),
        "Original+cols": lambda d: doc_text(meta[d], with_header=True),
    }
    gen_sources = {}
    if args.descriptions:
        gen_sources["UFD"] = read_jsonl(args.descriptions, "ufd", args.desc_model)
        gen_sources["SFD"] = read_jsonl(args.descriptions, "sfd", args.desc_model)
    for spec in args.extra:
        name, rest = spec.split("=", 1)
        path, field = rest.rsplit(":", 1)
        gen_sources[name] = read_jsonl(path, field)
    for name, src in gen_sources.items():
        def f(d, src=src):
            title = str(meta[d].get("title") or "")
            if d in src:
                return title + " " + src[d]
            return doc_text(meta[d], with_header=False) if args.missing == "original" else title
        variants[name] = f
        print(f"{name}: {len(src)} descriptions")

    rows, pair_rows = [], []
    for ret_name, ret in RETRIEVERS.items():
        for var_name, text_of in variants.items():
            for qid, pool in pools.items():
                pool = sorted(pool)  # deterministic tie order, unrelated to relevance
                scores = ret(queries[qid], [text_of(d) for d in pool])
                s = dict(zip(pool, scores))
                order = [pool[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
                rels = [qrels[qid][d] for d in order]
                qhn = hn[hn.qid == qid]
                hard = set(qhn.neg_doc)
                best_pos = max(s[d] for d in pool if qrels[qid][d] > 0)
                rows.append({"retriever": ret_name, "variant": var_name, "qid": qid,
                             "ndcg@5": ndcg(rels, 5), "ndcg@10": ndcg(rels, 10),
                             "hn_top1": float(order[0] in hard),
                             "hn_above_pos": float(any(s[d] > best_pos for d in hard))})
                for r in qhn.itertuples():
                    a, b = s[r.pos_doc], s[r.neg_doc]
                    pair_rows.append({"retriever": ret_name, "variant": var_name, "qid": qid,
                                      "diff_type": r.diff_type, "correct": 1.0 if a > b else 0.5 if a == b else 0.0})
    per_q = pd.DataFrame(rows)
    pairs = pd.DataFrame(pair_rows)
    summary = per_q.groupby(["retriever", "variant"])[["ndcg@5", "ndcg@10", "hn_top1", "hn_above_pos"]].mean()
    summary["pair_acc"] = pairs.groupby(["retriever", "variant"]).correct.mean()
    by_type = pairs.pivot_table(index=["retriever", "variant"], columns="diff_type", values="correct", aggfunc="mean")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_q.to_csv(out / "per_query.csv", index=False)
    summary.round(4).to_csv(out / "summary.csv")
    by_type.round(4).to_csv(out / "pair_acc_by_type.csv")
    print(summary.round(3).to_string())
    print("\npair_acc by diff_type\n" + by_type.round(3).to_string())


if __name__ == "__main__":
    main()
