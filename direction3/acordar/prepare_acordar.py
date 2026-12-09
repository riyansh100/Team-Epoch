"""ACORDAR step 0: pick a query subset and write it in the same layout as ntcir_ddg_labels/.

Input: the Data/ folder of https://github.com/nju-websoft/ACORDAR-2 (all_queries.txt, synthetic_queries.txt,
qrels.txt, datasets.json). Output dir gets queries.csv, datasets.csv, llm_labels.csv, human_labels.csv, so
common.load_labels(), build_pools.py and eval_hardneg.py read it unchanged.

ACORDAR qrels are human graded (0/1/2), so llm_labels.csv is a copy of human_labels.csv.
The corpus is every dataset judged for the chosen queries (about 1,500). IDs get prefixes (A<qid>, d<id>) so
pandas keeps them as strings everywhere.

datasets.csv starts metadata-only (table_header = []); rdf_profile.py later fills table_header with RDF
predicates/classes from the Zenodo N-Triples dump.

Usage:
  git clone --depth 1 https://github.com/nju-websoft/ACORDAR-2
  python prepare_acordar.py --acordar ACORDAR-2/Data --out acordar_labels
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd


def is_english(text):
    t = str(text)
    return bool(t) and sum(c.isascii() for c in t) / len(t) > 0.97 and bool(re.search(r"\b(the|of|and|data)\b", t.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acordar", required=True, help="ACORDAR-2/Data")
    ap.add_argument("--out", default="acordar_labels")
    ap.add_argument("--n-queries", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pos", type=int, default=2)
    ap.add_argument("--max-pos", type=int, default=20)
    ap.add_argument("--min-zero", type=int, default=15)
    ap.add_argument("--min-english", type=float, default=0.6, help="share of judged datasets with English metadata")
    ap.add_argument("--include-trec", action="store_true", help="also sample TREC-derived queries (default: synthetic only)")
    args = ap.parse_args()

    d = Path(args.acordar)
    rd = lambda f: pd.read_csv(d / f, sep="\t", header=None, quoting=3)
    q = rd("all_queries.txt").set_axis(["qid", "query"], axis=1)
    syn = set(rd("synthetic_queries.txt")[0])
    qrels = rd("qrels.txt").set_axis(["qid", "it", "doc", "rel"], axis=1)
    # datasets.json has raw newlines inside strings, hence strict=False
    meta = {int(m["dataset_id"]): m for m in json.loads((d / "datasets.json").read_text(encoding="utf-8"), strict=False)["datasets"]}

    qrels["eng"] = qrels.doc.map(lambda x: is_english(f"{meta[x].get('title', '')} {meta[x].get('description', '')}"))
    g = qrels.groupby("qid").agg(pos=("rel", lambda s: (s > 0).sum()), hi=("rel", lambda s: (s == 2).sum()),
                                 zero=("rel", lambda s: (s == 0).sum()), eng=("eng", "mean")).join(q.set_index("qid"))
    ok = (g.pos.between(args.min_pos, args.max_pos) & (g.hi >= 1) & (g.zero >= args.min_zero) & (g.eng >= args.min_english))
    if not args.include_trec:
        ok &= g.index.isin(syn)
    eligible = g[ok]
    chosen = eligible.sample(min(args.n_queries, len(eligible)), random_state=args.seed).sort_index()
    sub = qrels[qrels.qid.isin(chosen.index)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"qid": "A" + chosen.index.astype(str), "query": chosen["query"].values}).to_csv(out / "queries.csv", index=False)
    labels = pd.DataFrame({"qid": "A" + sub.qid.astype(str), "doc_id": "d" + sub.doc.astype(str), "grade": sub.rel})
    labels.to_csv(out / "human_labels.csv", index=False)
    labels.to_csv(out / "llm_labels.csv", index=False)
    rows = []
    for x in sorted(sub.doc.unique()):
        m = meta[x]
        rows.append({"doc_id": f"d{x}", "title": " ".join(str(m.get("title") or "").split()),
                     "description": " ".join(str(m.get("description") or "").split()),
                     "publisher": m.get("author") or "", "tags": (m.get("tags") or "").strip(";"),
                     "table_header": "[]", "classes": "[]", "data_sample": ""})
    pd.DataFrame(rows).to_csv(out / "datasets.csv", index=False)
    print(f"{len(eligible)} eligible queries, kept {len(chosen)}; {len(rows)} datasets; "
          f"{len(labels)} qrels (grade counts {labels.grade.value_counts().sort_index().to_dict()}) -> {out}")


if __name__ == "__main__":
    main()
