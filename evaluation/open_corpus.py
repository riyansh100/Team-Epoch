"""Score retrieval per query pool (the paper's setting) and over the whole corpus, with human or human+LLM labels.

    python evaluation/open_corpus.py --source results/ntcir_ddg_intermediate.zip \
        --descriptions results/descriptions.jsonl --llm-labels results/labels_final/llm_qrels.tsv --out results/eval

Settings (`setting` column):
  pool  each query ranks only its own NTCIR candidate pool (~19 datasets), as notebook 02 and the paper do.
  open  each query ranks every document in the benchmark (the union of all pools: 437 datasets for the chosen config,
        fewer with --pool-set acquired). Documents without a label count as not relevant.

Labels (`qrels` column):
  human      NTCIR qrels only (the paper's labels).
  human+llm  NTCIR where it judged the pair, the LLM label otherwise. Open setting only: every pool document has a
             human label, so in the pool setting this equals `human`. It mixes two standards (lenient NTCIR inside
             the pools, the stricter LLM outside them).
  llm        the LLM label for every pair: one consistent standard, in both settings.
`judged@10` is the share of the top 10 that has a label; a low value under `human` means the score mostly reflects
unjudged documents. Averages and paired tests use only the queries with at least one relevant document under that
label set (as trec_eval does); summary.csv gives `n_queries` used and `n_without_relevant` left out.

Ranking uses AutoDDG's own SimpleSearchEngine (BM25), documents indexed in sorted id order like notebook 02, and NDCG
uses the same gain (2^rel - 1). Outputs in --out: summary.csv, per_query.csv and paired.csv (each variant against
Original: mean difference, wins/losses and a paired randomization-test p-value per metric).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import warnings
import zipfile
from pathlib import Path

KS_NDCG = (5, 10, 20)
KS_RECALL = (10, 100)
VARIANTS = ("Original", "UFD", "SFD", "Original+SFD")
INDEX_CONFIGS = {"title+description": {"title": 1, "description": 1}, "description only": {"description": 1}}


# ---------------------------------------------------------------------------------------------------- data loading
class Source:
    """Notebook-01 zip or an unpacked folder containing benchmark/."""

    def __init__(self, path: Path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None

    def exists(self, rel: str) -> bool:
        if self.zip:
            return rel in self.zip.namelist()
        return (self.path / rel).exists()

    def text(self, rel: str) -> str:
        if self.zip:
            return self.zip.read(rel).decode("utf-8")
        return (self.path / rel).read_text(encoding="utf-8")


def parse_qrels(text: str) -> dict[str, dict[str, int]]:
    """qid -> doc -> grade from `qid<TAB>doc<TAB>grade` lines; a header line is skipped if present."""
    q: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for line in text.splitlines():
        p = line.rstrip("\n").split("\t")
        if len(p) < 3 or not p[2].strip().lstrip("-").isdigit():
            continue
        q[p[0]][p[1]] = int(p[2])
    return dict(q)


def load_benchmark(src: Source, pool_set: str = "auto"):
    if pool_set == "auto":
        pool_set = "acquired" if src.exists("benchmark/pools_acquired.json") else "planned"
    sfx = "_acquired" if pool_set == "acquired" else ""
    queries = {}
    for line in src.text(f"benchmark/queries{sfx}.tsv").splitlines():
        p = line.split("\t", 1)
        if len(p) == 2 and p[0] != "qid":
            queries[p[0]] = p[1].strip()
    qrels = parse_qrels(src.text(f"benchmark/qrels{sfx}.tsv"))
    pools = json.loads(src.text(f"benchmark/pools{sfx}.json"))
    docs = {}
    for line in src.text("benchmark/docs.jsonl").splitlines():
        if line.strip():
            d = json.loads(line)
            docs[d["id"]] = d
    return pool_set, queries, qrels, pools, docs


def load_descriptions(path: Path | None) -> tuple[dict, list[str]]:
    """Last row per id without an error wins (as in notebook 02); returns (rows by id, models used)."""
    gen = {}
    if path and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error") or not row.get("ufd"):
                continue
            gen[row["id"]] = row
    models = sorted({r.get("model", "?") for r in gen.values()})
    if len(models) > 1:
        sys.exit(f"descriptions mix models {models}; all experiments must use one pinned model")
    return gen, models


def merge_qrels(human: dict, llm: dict) -> dict:
    """Human grade where the human judged the pair, the LLM grade otherwise."""
    out = {q: dict(d) for q, d in llm.items()}
    for q, d in human.items():
        out.setdefault(q, {}).update(d)
    return out


# --------------------------------------------------------------------------------------------------------- metrics
def dcg(gains: list[float], k: int) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg(ranking: list[str], grades: dict[str, int], k: int, corpus: set[str]) -> float:
    """NDCG@k; the ideal ranking uses every graded document that is in the corpus."""
    ideal = sorted((g for d, g in grades.items() if d in corpus), reverse=True)
    idcg = dcg(ideal, k)
    return dcg([grades.get(d, 0) for d in ranking], k) / idcg if idcg > 0 else 0.0


def recall(ranking: list[str], grades: dict[str, int], k: int, corpus: set[str]) -> float:
    rel = {d for d, g in grades.items() if g > 0 and d in corpus}
    return len(rel & set(ranking[:k])) / len(rel) if rel else 0.0


def judged(ranking: list[str], grades: dict[str, int], k: int) -> float:
    top = ranking[:k]
    return sum(d in grades for d in top) / len(top) if top else 0.0


def scores_for(ranking, grades, corpus) -> dict[str, float]:
    row = {f"ndcg@{k}": ndcg(ranking, grades, k, corpus) for k in KS_NDCG}
    row.update({f"recall@{k}": recall(ranking, grades, k, corpus) for k in KS_RECALL})
    row["judged@10"] = judged(ranking, grades, 10)
    return row


def paired_test(a: list[float], b: list[float], draws: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomization (sign-flip) test of mean(a - b) = 0."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return float("nan")
    obs = abs(sum(diffs)) / n
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    hits = 0
    for _ in range(draws):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        hits += abs(s) / n >= obs - 1e-12
    return (hits + 1) / (draws + 1)


# --------------------------------------------------------------------------------------------------------- ranking
def make_bm25():
    """AutoDDG's SimpleSearchEngine class (BM25), with the NLTK data it needs."""
    warnings.filterwarnings("ignore", message="transformers and torch not available")
    try:
        from autoddg.search import SimpleSearchEngine
    except ImportError:
        sys.exit("autoddg is not installed: `pip install -r requirements-mac.txt` (see mac/README.md)")
    import nltk

    for res in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(res, quiet=True)
    return SimpleSearchEngine


class BM25Ranker:
    """Indexes a document set once and ranks it for any query (stable order on ties = indexing order)."""

    def __init__(self, engine_cls, texts: dict[str, dict[str, str]], index_fields: dict[str, int]):
        self.engine = engine_cls("BM25")
        self.engine.index_documents({d: {**texts[d], "qrel": "0"} for d in sorted(texts)}, index_fields=index_fields)
        self.n = len(texts)

    def rank(self, query: str) -> list[str]:
        _, _, ranked = self.engine.search(query, size=self.n)
        return [d for d, _, _ in ranked]


def text_for(variant: str, doc: dict, gen_row: dict | None, missing: str) -> str:
    orig = doc.get("description") or ""
    if variant == "Original":
        return orig
    if gen_row is None:
        return orig if missing == "original" else ""
    if variant == "UFD":
        return gen_row["ufd"]
    if variant == "SFD":
        return gen_row["sfd"]
    if variant == "Original+SFD":
        return f"{orig} {gen_row['sfd']}".strip()
    raise ValueError(variant)


# ------------------------------------------------------------------------------------------------------------ main
def evaluate(queries, human, llm, pools, docs, gen, engine_cls, variants, index_configs, missing="empty",
             random_shuffles=50):
    corpus = sorted({d for p in pools.values() for d in p})
    corpus_set = set(corpus)
    qrel_sets = {"human": human}
    if llm is not None:
        llm_in = {q: {d: g for d, g in ds.items() if d in corpus_set} for q, ds in llm.items() if q in queries}
        qrel_sets["human+llm"] = merge_qrels(human, llm_in)
        qrel_sets["llm"] = llm_in
    pool_qrels = [q for q in qrel_sets if q != "human+llm"]  # human+llm == human inside the pools
    rows = []
    for variant in variants:
        texts = {d: {"title": docs[d].get("title") or "", "description": text_for(variant, docs[d], gen.get(d), missing)}
                 for d in corpus}
        for iname, fields in index_configs.items():
            open_ranker = BM25Ranker(engine_cls, texts, fields)
            for qid in sorted(queries):
                pool = sorted(pools[qid])
                pool_rank = BM25Ranker(engine_cls, {d: texts[d] for d in pool}, fields).rank(queries[qid])
                base = {"variant": variant, "index": iname, "qid": qid, "query": queries[qid]}
                for qname in pool_qrels:
                    g = qrel_sets[qname].get(qid, {})
                    rows.append({**base, "setting": "pool", "qrels": qname, "n_docs": len(pool),
                                 "n_relevant": sum(v > 0 for d, v in g.items() if d in pool),
                                 **scores_for(pool_rank, g, set(pool))})
                open_rank = open_ranker.rank(queries[qid])
                for qname, qr in qrel_sets.items():
                    g = qr.get(qid, {})
                    rows.append({**base, "setting": "open", "qrels": qname, "n_docs": len(corpus),
                                 "n_relevant": sum(v > 0 for d, v in g.items() if d in corpus_set),
                                 **scores_for(open_rank, g, corpus_set)})
    # random rankings: the floor each setting starts from (the same shuffles are scored against every label set)
    for qid in sorted(queries):
        for setting, ds in (("pool", sorted(pools[qid])), ("open", corpus)):
            rng = random.Random(f"{qid}/{setting}")
            perms = []
            for _ in range(random_shuffles):
                perm = list(ds)
                rng.shuffle(perm)
                perms.append(perm)
            for qname, qr in qrel_sets.items():
                if setting == "pool" and qname not in pool_qrels:
                    continue
                g, cs = qr.get(qid, {}), set(ds)
                acc = collections.defaultdict(float)
                for perm in perms:
                    for m, v in scores_for(perm, g, cs).items():
                        acc[m] += v / random_shuffles
                rows.append({"variant": "random ranking", "index": "-", "qid": qid, "query": queries[qid],
                             "setting": setting, "qrels": qname, "n_docs": len(ds),
                             "n_relevant": sum(v > 0 for d, v in g.items() if d in cs), **acc})
    return rows


def metric_names():
    return [f"ndcg@{k}" for k in KS_NDCG] + [f"recall@{k}" for k in KS_RECALL] + ["judged@10"]


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["setting"], r["qrels"], r["variant"], r["index"])].append(r)
    out = []
    for (setting, qname, variant, iname), all_rs in groups.items():
        rs = [r for r in all_rs if r["n_relevant"] > 0] or all_rs  # queries without a relevant doc are left out
        row = {"setting": setting, "qrels": qname, "variant": variant, "index": iname, "n_queries": len(rs),
               "n_without_relevant": sum(r["n_relevant"] == 0 for r in all_rs),
               "avg_docs": sum(r["n_docs"] for r in rs) / len(rs),
               "avg_relevant": sum(r["n_relevant"] for r in rs) / len(rs)}
        row.update({m: sum(r[m] for r in rs) / len(rs) for m in metric_names()})
        out.append(row)
    return out


def paired(rows, baseline="Original"):
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["setting"], r["qrels"], r["index"], r["variant"])][r["qid"]] = r
    out = []
    for (setting, qname, iname, variant), per_q in sorted(by.items()):
        base = by.get((setting, qname, iname, baseline))
        if variant in (baseline, "random ranking") or not base:
            continue
        qids = sorted(q for q in set(per_q) & set(base) if per_q[q]["n_relevant"] > 0)
        if not qids:
            continue
        for m in metric_names()[:-1]:
            a = [per_q[q][m] for q in qids]
            b = [base[q][m] for q in qids]
            out.append({"setting": setting, "qrels": qname, "index": iname, "variant": variant, "vs": baseline,
                        "metric": m, "mean_diff": sum(a) / len(a) - sum(b) / len(b),
                        "wins": sum(x > y for x, y in zip(a, b)), "losses": sum(x < y for x, y in zip(a, b)),
                        "p": paired_test(a, b)})
    return out


def write_csv(path: Path, rows: list[dict]):
    import csv

    if not rows:
        return
    keys = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="notebook-01 zip or unpacked folder with benchmark/")
    ap.add_argument("--descriptions", type=Path, help="descriptions.jsonl from mac/generate_descriptions.py")
    ap.add_argument("--llm-labels", type=Path, help="llm_qrels.tsv from labeling/run_labels.py")
    ap.add_argument("--out", type=Path, default=Path("results/eval"))
    ap.add_argument("--pool-set", default="planned", choices=["auto", "planned", "acquired"],
                    help="planned = all judged CSV candidates (default); acquired = only tables read successfully")
    ap.add_argument("--missing", default="empty", choices=["empty", "original"],
                    help="text for a document without a generated description (UFD/SFD variants)")
    ap.add_argument("--index", nargs="+", default=list(INDEX_CONFIGS), choices=list(INDEX_CONFIGS))
    args = ap.parse_args()

    pool_set, queries, human, pools, docs = load_benchmark(Source(args.source), args.pool_set)
    gen, models = load_descriptions(args.descriptions)
    llm = parse_qrels(args.llm_labels.read_text(encoding="utf-8")) if args.llm_labels else None
    variants = [v for v in VARIANTS if v == "Original" or gen]
    corpus = {d for p in pools.values() for d in p}
    print(f"benchmark: {pool_set}, {len(queries)} queries, corpus {len(corpus)} docs")
    if gen:
        print(f"descriptions: {len(gen)} rows, model {models[0]}, cover {len(corpus & set(gen))}/{len(corpus)} docs")
    if llm is not None:
        covered = {d for ds in llm.values() for d in ds} & corpus
        print(f"LLM labels: {sum(len(v) for v in llm.values())} pairs covering {len(covered)}/{len(corpus)} docs"
              + ("" if len(covered) == len(corpus) else " (unlabelled docs count as not relevant)"))

    rows = evaluate(queries, human, llm, pools, docs, gen, make_bm25(), variants,
                    {k: INDEX_CONFIGS[k] for k in args.index}, args.missing)
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_query.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "paired.csv", paired(rows))

    cols = ["ndcg@5", "ndcg@10", "ndcg@20", "recall@100", "judged@10"]
    print(f"\n{'setting':<6} {'qrels':<10} {'variant':<15} {'index':<18}{'queries':>8}"
          + "".join(f"{c:>11}" for c in cols))
    for r in sorted(summary, key=lambda r: (r["setting"] != "pool", r["qrels"], r["index"], r["variant"])):
        print(f"{r['setting']:<6} {r['qrels']:<10} {r['variant']:<15} {r['index']:<18}{r['n_queries']:>8}"
              + "".join(f"{r[c]:>11.3f}" for c in cols))
    print(f"\nsaved summary.csv, per_query.csv and paired.csv in {args.out}")


if __name__ == "__main__":
    main()
