"""Evaluate method 1 (multi-level, query-adaptive descriptions) against Original / UFD / SFD with BM25.

Reuses evaluation/open_corpus.py (Rex's evaluator): same benchmark loading, AutoDDG BM25, NDCG/recall, the pool and
open settings, and the paired randomization test, so the numbers are directly comparable with results/eval_haiku55.

    python method1/evaluate.py --source ../data/ntcir_ddg \
        --baseline ntcir_ddg_labels/descriptions.jsonl --baseline-model claude-haiku-5-5 \
        --multilevel ../data/ntcir_ddg/method1/multilevel.jsonl --out method1/results

Variants (the dataset text indexed next to its title):
  Original, UFD, SFD   baseline descriptions (one model from the unified file)
  ML-L0                summary sentence only
  ML-L1                summary + keywords
  ML-Core              summary + keywords + measures + topics
  ML-Full              core + every facet (temporal, spatial, breakdown): the static multi-level description
  ML-Adaptive          core + only the facets the query asks for (method1/multilevel.py: query_facets); a query year
                       inside the dataset's year range adds a "covers <year>" term
  Original+ML-Adaptive the original Data.gov description followed by ML-Adaptive (mirrors Rex's Original+SFD)
  SFD+Facets           SFD + the facets the query asks for (does structured metadata help on top of AutoDDG?)

Also writes tokens.csv: average description length per variant (words, and ~tokens at 4 characters per token), the
context cost an agent or a reranker would pay per dataset.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "evaluation")]

from open_corpus import (BM25Ranker, Source, load_benchmark, make_bm25, merge_qrels, paired, scores_for,  # noqa: E402
                         summarize, write_csv)

from method1.multilevel import FACETS, level_text, query_facets, query_years, render  # noqa: E402

STATIC = {"ML-L0": "L0", "ML-L1": "L1", "ML-Core": "core", "ML-Full": "full"}
ALL_VARIANTS = ["Original", "UFD", "SFD", "ML-L0", "ML-L1", "ML-Core", "ML-Full", "ML-Adaptive", "Original+ML-Adaptive",
                "SFD+Facets"]
INDEX_CONFIGS = {"title+description": {"title": 1, "description": 1}, "description only": {"description": 1}}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def load_baseline(path: Path, model: str) -> dict[str, dict]:
    """Rex's unified file (doc_id, model, ufd, sfd) or a generator file (id, model, ufd, sfd)."""
    out = {}
    for r in read_jsonl(path):
        if r.get("model") == model and r.get("ufd") and not r.get("error"):
            out[r.get("doc_id") or r["id"]] = r
    if not out:
        sys.exit(f"no rows for model {model} in {path}")
    return out


def load_multilevel(path: Path) -> tuple[dict[str, dict], set[str]]:
    out, models = {}, set()
    for r in read_jsonl(path):
        if r.get("ml") and not r.get("error"):
            out[r["id"]] = r["ml"]
            models.add(r.get("model"))
    return out, models


def load_llm_labels(path: Path) -> dict[str, dict[str, int]]:
    import csv

    q: dict[str, dict[str, int]] = collections.defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            q[r["qid"]][r["doc_id"]] = int(r["grade"])
    return dict(q)


class Texts:
    """Description text for (variant, doc, query)."""

    def __init__(self, docs, base, ml):
        self.docs, self.base, self.ml = docs, base, ml

    def key(self, variant: str, query: str):
        """Texts depend on the query only through (facets, years); queries with the same key share an index."""
        if variant in ("ML-Adaptive", "SFD+Facets", "Original+ML-Adaptive"):
            return frozenset(query_facets(query)), tuple(query_years(query))
        return None

    def get(self, variant: str, d: str, query: str) -> str:
        if variant == "Original":
            return self.docs[d].get("description") or ""
        if variant in ("UFD", "SFD"):
            row = self.base.get(d)
            return (row["ufd"] if variant == "UFD" else row["sfd"]) if row else ""
        ml = self.ml.get(d)
        if variant in STATIC:
            return level_text(ml, STATIC[variant]) if ml else ""
        if variant == "ML-Adaptive":
            return render(ml, query_facets(query), query_years(query)) if ml else ""
        if variant == "Original+ML-Adaptive":
            orig = self.docs[d].get("description") or ""
            return (orig + " " + render(ml, query_facets(query), query_years(query))).strip() if ml else orig
        if variant == "SFD+Facets":
            sfd = (self.base.get(d) or {}).get("sfd") or ""
            if not ml:
                return sfd
            facets_only = render(ml, query_facets(query), query_years(query))[len(level_text(ml, "core")):]
            return (sfd + " " + facets_only.lstrip(". ")).strip()
        raise ValueError(variant)


def evaluate(queries, qrel_sets, pools, docs, texts: Texts, variants, index_configs, engine_cls):
    corpus = sorted({d for p in pools.values() for d in p})
    corpus_set = set(corpus)
    pool_qrels = [q for q in qrel_sets if q != "human+llm"]
    rows, lengths = [], collections.defaultdict(list)
    for variant in variants:
        for iname, fields in index_configs.items():
            open_rankers: dict = {}
            for qid in sorted(queries):
                query = queries[qid]
                key = texts.key(variant, query)
                doc_text = {d: {"title": docs[d].get("title") or "", "description": texts.get(variant, d, query)}
                            for d in corpus}
                if iname == "title+description":
                    lengths[variant] += [doc_text[d]["description"] for d in corpus]
                if key not in open_rankers:
                    open_rankers[key] = BM25Ranker(engine_cls, doc_text, fields)
                pool = sorted(pools[qid])
                pool_rank = BM25Ranker(engine_cls, {d: doc_text[d] for d in pool}, fields).rank(query)
                open_rank = open_rankers[key].rank(query)
                base = {"variant": variant, "index": iname, "qid": qid, "query": query,
                        "facets": "+".join(sorted(query_facets(query))) or "-"}
                for qname, qr in qrel_sets.items():
                    g = qr.get(qid, {})
                    if qname in pool_qrels:
                        rows.append({**base, "setting": "pool", "qrels": qname, "n_docs": len(pool),
                                     "n_relevant": sum(v > 0 for d, v in g.items() if d in pool),
                                     **scores_for(pool_rank, g, set(pool))})
                    rows.append({**base, "setting": "open", "qrels": qname, "n_docs": len(corpus),
                                 "n_relevant": sum(v > 0 for d, v in g.items() if d in corpus_set),
                                 **scores_for(open_rank, g, corpus_set)})
            print(f"  {variant:<12} {iname:<18} done", flush=True)
    tokens = []
    for variant, ts in lengths.items():
        words = [len(re.findall(r"\w+", t)) for t in ts]
        tokens.append({"variant": variant, "avg_words": sum(words) / len(words),
                       "avg_tokens_approx": sum(len(t) for t in ts) / len(ts) / 4,
                       "empty_share": sum(not t for t in ts) / len(ts)})
    return rows, tokens


def facet_table(rows, setting="open", qrels="llm", index="title+description", metric="ndcg@20"):
    """Mean metric per variant for the queries that ask for each facet (and for queries that ask for none)."""
    groups = collections.defaultdict(list)
    for r in rows:
        if (r["setting"], r["qrels"], r["index"]) != (setting, qrels, index) or r["n_relevant"] == 0:
            continue
        fs = r["facets"].split("+") if r["facets"] != "-" else ["(none)"]
        for f in fs:
            groups[(f, r["variant"])].append(r[metric])
    out = []
    for f in list(FACETS) + ["(none)"]:
        vs = {v: groups[(f, v)] for (ff, v) in groups if ff == f}
        if not vs:
            continue
        row = {"facet": f, "n_queries": len(next(iter(vs.values())))}
        row.update({v: sum(x) / len(x) for v, x in vs.items()})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="unpacked ntcir_ddg folder (or the zip) with benchmark/")
    ap.add_argument("--baseline", type=Path, default=REPO / "ntcir_ddg_labels" / "descriptions.jsonl")
    ap.add_argument("--baseline-model", default="claude-haiku-5-5")
    ap.add_argument("--multilevel", type=Path, help="method1/generate.py output")
    ap.add_argument("--llm-labels", type=Path, default=REPO / "ntcir_ddg_labels" / "llm_labels.csv")
    ap.add_argument("--variants", nargs="+", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    ap.add_argument("--index", nargs="+", default=["title+description"], choices=list(INDEX_CONFIGS))
    ap.add_argument("--pool-set", default="auto", choices=["auto", "planned", "acquired"])
    ap.add_argument("--out", type=Path, default=REPO / "method1" / "results")
    args = ap.parse_args()

    pool_set, queries, human, pools, docs = load_benchmark(Source(args.source), args.pool_set)
    corpus = {d for p in pools.values() for d in p}
    base = load_baseline(args.baseline, args.baseline_model)
    ml, ml_models = (load_multilevel(args.multilevel) if args.multilevel else ({}, set()))
    print(f"benchmark {pool_set}: {len(queries)} queries, {len(corpus)} datasets")
    print(f"baseline {args.baseline_model}: {len(corpus & set(base))}/{len(corpus)} datasets")
    variants = [v for v in args.variants if "ML" not in v and v != "SFD+Facets" or ml]
    if ml:
        print(f"multi-level {sorted(ml_models)}: {len(corpus & set(ml))}/{len(corpus)} datasets")
        if ml_models != {args.baseline_model}:
            print(f"WARNING: multi-level model {sorted(ml_models)} differs from the baseline model {args.baseline_model}")
    llm = load_llm_labels(args.llm_labels)
    llm_in = {q: {d: g for d, g in ds.items() if d in corpus} for q, ds in llm.items() if q in queries}
    qrel_sets = {"human": human, "human+llm": merge_qrels(human, llm_in), "llm": llm_in}

    rows, tokens = evaluate(queries, qrel_sets, pools, docs, Texts(docs, base, ml), variants,
                            {k: INDEX_CONFIGS[k] for k in args.index}, make_bm25())
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_query.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "paired_vs_original.csv", paired(rows, "Original"))
    if "SFD" in variants:
        write_csv(args.out / "paired_vs_sfd.csv", paired(rows, "SFD"))
    if "ML-Full" in variants:
        write_csv(args.out / "paired_vs_ml_full.csv", paired(rows, "ML-Full"))
    write_csv(args.out / "tokens.csv", tokens)
    write_csv(args.out / "by_facet.csv", facet_table(rows))

    cols = ["ndcg@5", "ndcg@10", "ndcg@20", "recall@100"]
    tok = {t["variant"]: t["avg_tokens_approx"] for t in tokens}
    for setting, qname in (("open", "llm"), ("pool", "human")):
        print(f"\n{setting} / {qname} labels ({next(r['n_queries'] for r in summary if r['setting'] == setting and r['qrels'] == qname)} queries)")
        print(f"{'variant':<22}{'index':<19}" + "".join(f"{c:>11}" for c in cols) + f"{'~tokens':>9}")
        for r in summary:
            if (r["setting"], r["qrels"]) == (setting, qname):
                print(f"{r['variant']:<22}{r['index']:<19}" + "".join(f"{r[c]:>11.3f}" for c in cols)
                      + f"{tok.get(r['variant'], 0):>9.0f}")
    print(f"\nsaved summary, per_query, paired_vs_original, paired_vs_sfd, tokens, by_facet in {args.out}")


if __name__ == "__main__":
    main()
