"""Run every Method 2 model over all 37 queries x 437 datasets and save the scores 03_modern_retrieval.ipynb replays.

Needs a GPU-capable PyTorch (CUDA or Apple MPS; CPU works but is slow) and downloads ~7.6 GB of open model weights.
The notebook calls `compute_all` itself when RECOMPUTE = True; from the shell:

    python notebooks/method2_data/compute_scores.py            # writes scores.npz and scores_meta.json here
    python notebooks/method2_data/compute_scores.py rerank     # only the rerankers (needs the embedding scores)

What is saved (all float32 [37 queries x 437 datasets] unless noted; rows follow `qids`, columns `doc_ids`):
  dense|<embedder>|<text>      cosine(query, document) for 3 embedders x 5 texts
  hyde|<text>, guess|<text>    Qwen3-Embedding with the query vector replaced by query + HyDE / guessed-schema vector
  columns|max                  Qwen3-Embedding, best-matching single column of each table
  columns|guess                mean over the guessed columns of their best match among the table's real columns
  rerank|<reranker>|<text>     reranker score, NaN where the pair was not reranked (outside top 30 and pool)
  tokens|<embedder>|<text>     int32 [437], the text's length in that model's tokens (before any cut)
  emb|<embedder>|<text>        float16 [437 x dim] document vectors (Original for all; Original+SFD for Qwen)
  qemb|<embedder>              float16 [37 x dim] query vectors
"""
from __future__ import annotations

import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import modern_retrieval as mr  # noqa: E402

QWEN = "Qwen3-Embedding-0.6B"
RERANK_TEXTS = ["Original", "Original+SFD", "Original+schema"]
GENERATOR = "claude-haiku-5-5"


def load_inputs(root: Path = ROOT):
    D = root / "ntcir_ddg_labels"
    queries = pd.read_csv(D / "queries.csv")
    docs = pd.read_csv(D / "datasets.csv", keep_default_na=False).set_index("doc_id")
    desc = pd.read_json(D / "descriptions.jsonl", lines=True)
    gen = desc[desc.model == GENERATOR].set_index("doc_id")
    schema = {r["doc_id"]: r["columns"] for r in pd.read_json(HERE / "table_schema.jsonl", lines=True).to_dict("records")}
    human = pd.read_csv(D / "human_labels.csv")
    pools = {q: sorted(g.doc_id) for q, g in human.groupby("qid")}
    exp = pd.read_json(HERE / "query_expansions.jsonl", lines=True)
    expansions = {k: dict(zip(g.qid, g.response)) for k, g in exp.groupby("kind")}
    Q = dict(zip(queries.qid, queries["query"]))
    return Q, docs, gen, schema, pools, expansions


def _free():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def compute_all(out_dir: Path = HERE, device: str | None = None, log=print, stages=("embed", "rerank")):
    """stages: run the embedding models, the rerankers, or both. With only "rerank", the embedding scores are read
    from an existing scores.npz in out_dir (the rerankers' first stage needs them)."""
    import torch
    import transformers
    import sentence_transformers
    device = device or mr.pick_device()
    Q, docs, gen, schema, pools, expansions = load_inputs()
    qids, doc_ids = sorted(Q), sorted(docs.index)
    texts = mr.build_texts(docs, gen, schema)
    strings = {v: [mr.as_string(texts[v][d]) for d in doc_ids] for v in mr.TEXTS}
    out: dict[str, np.ndarray] = {"qids": np.array(qids), "doc_ids": np.array(doc_ids)}
    gpu = (torch.cuda.get_device_name(0) if device == "cuda" else "Apple GPU (MPS)" if device == "mps" else "CPU only")
    meta = {"device": device, "gpu": gpu, "precision": {"embedders": "float16" if device in ("cuda", "mps") else "float32",
                                            "rerankers": "float16" if device == "cuda" else "float32"}, "machine": platform.machine(), "processor": platform.processor() or platform.machine(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__, "generator": GENERATOR,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedders": {k: {"hf": v["hf"], "revision": v["revision"]} for k, v in mr.EMBEDDERS.items()},
            "rerankers": {k: {"hf": v["hf"], "revision": v["revision"]} for k, v in mr.RERANKERS.items()},
            "timing": {}}

    if "embed" not in stages:
        out.update({k: v for k, v in np.load(out_dir / "scores.npz").items() if not k.startswith("rerank|")})
        meta["timing"] = {k: v for k, v in json.loads((out_dir / "scores_meta.json").read_text())["timing"].items()
                          if not k.startswith("rerank|")}

    # ---- dense retrieval: 3 embedders x 5 texts
    qvecs, dvecs = {}, {}
    for name in (mr.EMBEDDERS if "embed" in stages else []):
        t0 = time.time()
        model = mr.load_embedder(name, device)
        log(f"{name}: loaded in {time.time() - t0:.0f}s")
        with mr.Timer() as tq:
            qv = mr.embed(model, [Q[q] for q in qids], mr.query_prompt(name))
        qvecs[name] = qv
        out[f"qemb|{name}"] = qv.astype(np.float16)
        for v in mr.TEXTS:
            tok = model.tokenizer(strings[v], add_special_tokens=True, truncation=False)["input_ids"]
            out[f"tokens|{name}|{v}"] = np.array([len(t) for t in tok], dtype=np.int32)
            with mr.Timer() as td:
                dv = mr.embed(model, strings[v])
            dvecs[(name, v)] = dv
            out[f"dense|{name}|{v}"] = qv @ dv.T
            meta["timing"][f"dense|{name}|{v}"] = {"docs": len(doc_ids), "doc_seconds": round(td.seconds, 2),
                                                   "query_ms": round(1000 * tq.seconds / len(qids), 1)}
            log(f"  {v:16} {td.seconds:6.1f}s for {len(doc_ids)} documents")
        out[f"emb|{name}|Original"] = dvecs[(name, "Original")].astype(np.float16)

        if name == QWEN:  # Phase 3 extras need the same model
            out[f"emb|{name}|Original+SFD"] = dvecs[(name, "Original+SFD")].astype(np.float16)
            for kind, key in (("hyde", "hyde"), ("schema", "guess")):
                with mr.Timer() as te:
                    ev = mr.embed(model, [expansions[kind][q] for q in qids])
                qx = mr.normalise(qv + ev)
                for v in mr.TEXTS:
                    out[f"{key}|{v}"] = qx @ dvecs[(name, v)].T
                meta["timing"][f"{key}|query"] = {"query_ms": round(1000 * (te.seconds + tq.seconds) / len(qids), 1)}
            cols = [mr.column_strings(schema[d]) for d in doc_ids]
            flat = [c for cs in cols for c in cs]
            with mr.Timer() as tc:
                cv = mr.embed(model, flat, batch_size=32)
            meta["timing"]["columns|index"] = {"columns": len(flat), "doc_seconds": round(tc.seconds, 2)}
            guesses = [mr.guessed_columns(expansions["schema"][q]) for q in qids]
            gv = mr.embed(model, [g for gs in guesses for g in gs], batch_size=32)
            cmax, cguess, start, gstart = (np.zeros((len(qids), len(doc_ids)), np.float32),
                                           np.zeros((len(qids), len(doc_ids)), np.float32), 0, [0])
            for gs in guesses:
                gstart.append(gstart[-1] + len(gs))
            for j, cs in enumerate(cols):
                block = cv[start:start + len(cs)]
                start += len(cs)
                cmax[:, j] = (qv @ block.T).max(axis=1)
                sims = gv @ block.T  # every guessed column vs this table's columns
                for i in range(len(qids)):
                    cguess[i, j] = sims[gstart[i]:gstart[i + 1]].max(axis=1).mean()
            out["columns|max"], out["columns|guess"] = cmax, cguess
            log(f"  columns: {len(flat)} column vectors in {tc.seconds:.1f}s")
        del model
        _free()
    if "embed" in stages:  # checkpoint: a failure in the reranking stage keeps the embedding scores
        np.savez_compressed(out_dir / "scores.npz", **out)
        (out_dir / "scores_meta.json").write_text(json.dumps(meta, indent=1))

    # ---- first stage for reranking: RRF of BM25 and Qwen3-Embedding on the same text; candidates = top 30 + pool
    candidates = {}
    for v in RERANK_TEXTS:
        bm25 = mr.bm25_rank(texts[v], Q)
        S = out[f"dense|{QWEN}|{v}"]
        for i, q in enumerate(qids):
            first = mr.rrf(bm25[q], mr.rank_by_score(S[i], doc_ids))
            candidates[(v, q)] = sorted(set(first[:mr.RERANK_DEPTH]) | set(pools[q]))

    # ---- rerankers
    col = {d: j for j, d in enumerate(doc_ids)}
    for name in (mr.RERANKERS if "rerank" in stages else []):
        t0 = time.time()
        rr = mr.load_reranker(name, device)
        log(f"{name}: loaded in {time.time() - t0:.0f}s")
        for v in RERANK_TEXTS:
            pairs, where = [], []
            for i, q in enumerate(qids):
                for d in candidates[(v, q)]:
                    pairs.append((Q[q], strings[v][col[d]]))
                    where.append((i, col[d]))
            with mr.Timer() as tr:
                s = rr.score(pairs)
            M = np.full((len(qids), len(doc_ids)), np.nan, np.float32)
            for (i, j), x in zip(where, s):
                M[i, j] = x
            out[f"rerank|{name}|{v}"] = M
            meta["timing"][f"rerank|{name}|{v}"] = {"pairs": len(pairs), "seconds": round(tr.seconds, 2)}
            log(f"  {v:16} {tr.seconds:6.1f}s for {len(pairs)} pairs")
        del rr
        _free()

    np.savez_compressed(out_dir / "scores.npz", **out)
    (out_dir / "scores_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"saved {len(out)} arrays to {out_dir / 'scores.npz'}")
    return out, meta


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    import nltk
    for r in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(r, quiet=True)
    t = time.time()
    stages = tuple(a for a in sys.argv[1:] if a in ("embed", "rerank")) or ("embed", "rerank")
    compute_all(log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True), stages=stages)
    print(f"done in {(time.time() - t) / 60:.1f} min")
