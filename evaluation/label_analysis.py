"""Where the SFD gain comes from: rank shifts by label agreement, and scores under consensus labels.

    python evaluation/label_analysis.py --source results/ntcir_ddg_intermediate.zip \
        --descriptions ~/ntcir_ddg/descriptions/haiku55/descriptions.jsonl \
        --llm-labels results/labels_final/llm_qrels.tsv --out results/eval_haiku55

Pool setting only (every pool pair has both an NTCIR and an LLM label), BM25 over title + description.
* rank_shift.csv: mean normalised rank (0 = top, 1 = bottom) of pool documents, grouped by which label sources call
  them relevant, for each description variant.
* consensus.csv: NDCG with consensus labels (relevant only if NTCIR and the LLM both say so; grade = the lower of the
  two), each variant against Original with wins/losses and a paired randomization-test p-value.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import open_corpus as oc  # noqa: E402

VARIANTS = ("Original", "UFD", "SFD", "Original+SFD")
FIELDS = {"title": 1, "description": 1}
GROUPS = {(True, True): "both relevant", (True, False): "NTCIR-only relevant", (False, True): "LLM-only relevant",
          (False, False): "neither"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--descriptions", type=Path, required=True)
    ap.add_argument("--llm-labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    _, queries, human, pools, docs = oc.load_benchmark(oc.Source(args.source), "planned")
    gen, models = oc.load_descriptions(args.descriptions)
    llm = oc.parse_qrels(args.llm_labels.read_text(encoding="utf-8"))
    cons = {q: {d: min(g, llm.get(q, {}).get(d, 0)) for d, g in human[q].items()} for q in human}
    eng = oc.make_bm25()

    ranks = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for qid, pool in pools.items():
            texts = {d: {"title": docs[d].get("title") or "", "description": oc.text_for(v, docs[d], gen.get(d), "empty")}
                     for d in pool}
            ranks[v][qid] = oc.BM25Ranker(eng, texts, FIELDS).rank(queries[qid])

    shift = {}
    for v in VARIANTS:
        for qid, rank in ranks[v].items():
            for i, d in enumerate(rank):
                key = GROUPS[(human.get(qid, {}).get(d, 0) > 0, llm.get(qid, {}).get(d, 0) > 0)]
                shift.setdefault((key, v), []).append(i / (len(rank) - 1))
    shift_rows = [{"group": g, "pairs": len(shift[(g, "Original")]),
                   **{v: round(st.mean(shift[(g, v)]), 3) for v in VARIANTS}}
                  for g in GROUPS.values() if (g, "Original") in shift]

    qids = [q for q in pools if any(g > 0 for g in cons.get(q, {}).values())]
    scores = {(v, k): [oc.ndcg(ranks[v][q], cons[q], k, set(pools[q])) for q in qids]
              for v in VARIANTS for k in (5, 10, 20)}
    cons_rows = []
    for v in VARIANTS:
        for k in (5, 10, 20):
            a, b = scores[(v, k)], scores[("Original", k)]
            d = [x - y for x, y in zip(a, b)]
            cons_rows.append({"variant": v, "metric": f"ndcg@{k}", "queries": len(qids), "mean": round(st.mean(a), 4),
                              "diff_vs_original": round(st.mean(d), 4), "wins": sum(x > 1e-9 for x in d),
                              "losses": sum(x < -1e-9 for x in d),
                              "p": "" if v == "Original" else round(oc.paired_test(a, b), 4)})

    args.out.mkdir(parents=True, exist_ok=True)
    oc.write_csv(args.out / "rank_shift.csv", shift_rows)
    oc.write_csv(args.out / "consensus.csv", cons_rows)
    print(f"descriptions from {models}; {len(qids)} queries have a consensus-relevant document")
    print("mean rank position (0 = top), pool setting:")
    for r in shift_rows:
        print(f"  {r['group']:20} {r['pairs']:4} pairs  " + "  ".join(f"{v} {r[v]:.2f}" for v in VARIANTS))
    print("consensus labels:")
    for r in cons_rows:
        if r["metric"] != "ndcg@5":
            print(f"  {r['variant']:13} {r['metric']}  {r['mean']:.3f}  diff {r['diff_vs_original']:+.3f}  "
                  f"W/L {r['wins']}/{r['losses']}  p={r['p']}")
    print(f"saved rank_shift.csv and consensus.csv in {args.out}")


if __name__ == "__main__":
    main()
