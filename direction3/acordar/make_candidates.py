"""ACORDAR step 1: candidate hard negatives in the same CSV layout as mine_hardnegs.py.

Candidates are the datasets ACORDAR assessors graded 0 for the query. They were pooled by real retrievers
(BM25, FSDM, DPR, ColBERT...), so they look topical; label_diff.py then decides which are true hard negatives.
Each candidate is paired with its most similar relevant dataset (TF-IDF over title+description+predicates).
Unjudged datasets are never used as candidates.

Usage:
  python make_candidates.py --labels acordar_labels --out out_acordar/candidates.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import doc_text, guess_diff, load_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="out_acordar/candidates.csv")
    args = ap.parse_args()

    queries, datasets, _, human = load_labels(args.labels)
    datasets = datasets.reset_index(drop=True)
    ids = datasets.doc_id.tolist()
    idx = {d: i for i, d in enumerate(ids)}
    texts = [doc_text(r) for r in datasets.to_dict("records")]
    emb = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts)
    bm25 = BM25Okapi([t.lower().split() for t in texts])

    rows = []
    for q in queries.itertuples():
        lab = human[human.qid == q.qid]
        pos = lab[lab.grade > 0].doc_id.tolist()
        neg = lab[lab.grade == 0].doc_id.tolist()
        if not pos or not neg:
            continue
        sim = (emb[[idx[d] for d in neg]] @ emb[[idx[p] for p in pos]].T).toarray()
        scores = bm25.get_scores(q.query.lower().split())
        for i, d in enumerate(neg):
            j = int(np.argmax(sim[i]))
            p = pos[j]
            rows.append({"qid": q.qid, "query": q.query, "neg_doc": d, "neg_title": datasets.title[idx[d]],
                         "pos_doc": p, "pos_title": datasets.title[idx[p]], "sim_to_pos": round(float(sim[i, j]), 4),
                         "bm25_query": round(float(scores[idx[d]]), 3), "sources": "acordar0",
                         "diff_hint": guess_diff(texts[idx[p]], texts[idx[d]]),
                         "diff_type": "", "is_hard_negative": "", "verified_by": ""})
    out = pd.DataFrame(rows).sort_values(["qid", "sim_to_pos"], ascending=[True, False])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{out.qid.nunique()} queries, {len(out)} candidates -> {args.out}")
    print(out.diff_hint.value_counts().to_string())


if __name__ == "__main__":
    main()
