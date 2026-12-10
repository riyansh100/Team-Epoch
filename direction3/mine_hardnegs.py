"""Step 1: mine hard-negative candidates for every query that has at least one relevant dataset."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from common import doc_text, guess_diff, load_labels


def embed_docs(texts, model_name):
    if model_name == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        m = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1).fit_transform(texts)
        m = m.toarray()
    else:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model_name).encode(texts, batch_size=32, show_progress_bar=True)
    m = np.asarray(m, dtype=np.float32)
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="path to ntcir_ddg_labels/")
    ap.add_argument("--out", default="out/candidates.csv")
    ap.add_argument("--labels-source", choices=["llm", "human"], default="llm")
    ap.add_argument("--embed", default="tfidf", help="'tfidf' or a sentence-transformers model name")
    ap.add_argument("--k-neighbor", type=int, default=5, help="neighbours kept per relevant dataset")
    ap.add_argument("--k-lexical", type=int, default=10, help="top BM25 grade-0 docs kept per query")
    args = ap.parse_args()

    queries, datasets, llm, human = load_labels(args.labels)
    labels = llm if args.labels_source == "llm" else human
    datasets = datasets.reset_index(drop=True)
    ids = datasets.doc_id.tolist()
    idx = {d: i for i, d in enumerate(ids)}
    texts = [doc_text(r) for r in datasets.to_dict("records")]
    emb = embed_docs(texts, args.embed)
    sim = emb @ emb.T
    bm25 = BM25Okapi([t.lower().split() for t in texts])

    grade = {(r.qid, r.doc_id): int(r.grade) for r in labels.itertuples()}
    ntcir0 = {(r.qid, r.doc_id) for r in human.itertuples() if r.grade == 0}

    rows = []
    for q in queries.itertuples():
        pos = [d for d in ids if grade.get((q.qid, d), 0) > 0]
        if not pos:
            continue
        neg_ok = lambda d: grade.get((q.qid, d), 0) == 0
        cand = {}
        for p in pos:
            order = np.argsort(-sim[idx[p]])
            kept = 0
            for j in order:
                d = ids[j]
                if d == p or not neg_ok(d):
                    continue
                c = cand.setdefault(d, {"sources": set(), "nearest_pos": p, "sim_to_pos": -1.0})
                c["sources"].add("neighbor")
                if sim[idx[p], j] > c["sim_to_pos"]:
                    c.update(nearest_pos=p, sim_to_pos=float(sim[idx[p], j]))
                kept += 1
                if kept >= args.k_neighbor:
                    break
        scores = bm25.get_scores(q.query.lower().split())
        for j in np.argsort(-scores)[: args.k_lexical * 3]:
            d = ids[j]
            if neg_ok(d) and sum("lexical" in c["sources"] for c in cand.values()) < args.k_lexical:
                cand.setdefault(d, {"sources": set(), "nearest_pos": None, "sim_to_pos": -1.0})["sources"].add("lexical")
        for d in ids:
            if (q.qid, d) in ntcir0 and neg_ok(d):
                cand.setdefault(d, {"sources": set(), "nearest_pos": None, "sim_to_pos": -1.0})["sources"].add("ntcir0")
        for d, c in cand.items():
            if c["nearest_pos"] is None:
                best = max(pos, key=lambda p: sim[idx[p], idx[d]])
                c.update(nearest_pos=best, sim_to_pos=float(sim[idx[best], idx[d]]))
            p = c["nearest_pos"]
            rows.append({
                "qid": q.qid, "query": q.query, "neg_doc": d, "neg_title": datasets.title[idx[d]],
                "pos_doc": p, "pos_title": datasets.title[idx[p]], "sim_to_pos": round(c["sim_to_pos"], 4),
                "bm25_query": round(float(scores[idx[d]]), 3), "sources": "|".join(sorted(c["sources"])),
                "diff_hint": guess_diff(texts[idx[p]], texts[idx[d]]),
                "diff_type": "", "is_hard_negative": "", "verified_by": "",
            })
    out = pd.DataFrame(rows).sort_values(["qid", "sim_to_pos"], ascending=[True, False])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{out.qid.nunique()} queries, {len(out)} candidates -> {args.out}")
    print(out.sources.value_counts().to_string())
    print(out.diff_hint.value_counts().to_string())


if __name__ == "__main__":
    main()
