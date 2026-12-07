"""Paired Sonnet-vs-Haiku test per setting, labels, variant (title+description, NDCG@10/20).
Only queries with at least one relevant document, as in summary.csv. Run from the repo root."""
import csv, sys
from pathlib import Path
sys.path.insert(0, "evaluation")
import open_corpus as oc
def load(p):
    return {(r["setting"], r["qrels"], r["variant"], r["index"], r["qid"]): r for r in csv.DictReader(open(p))}
s, h = load("results/eval_sonnet55/per_query.csv"), load("results/eval_haiku55/per_query.csv")
rows = []
for setting in ("pool", "open"):
    for qrels in ("human", "llm", "human+llm"):
        for v in ("UFD", "SFD", "Original+SFD"):
            keys = sorted(k for k in s if k[:4] == (setting, qrels, v, "title+description") and k in h and int(s[k]["n_relevant"]) > 0)
            if not keys: continue
            for m in ("ndcg@10", "ndcg@20"):
                a = [float(s[k][m]) for k in keys]; b = [float(h[k][m]) for k in keys]
                d = [x - y for x, y in zip(a, b)]
                rows.append({"setting": setting, "qrels": qrels, "variant": v, "metric": m, "queries": len(keys),
                             "haiku": round(sum(b)/len(b), 4), "sonnet": round(sum(a)/len(a), 4),
                             "diff": round(sum(d)/len(d), 4), "sonnet_wins": sum(x > 1e-9 for x in d),
                             "haiku_wins": sum(x < -1e-9 for x in d), "p": round(oc.paired_test(a, b), 4)})
oc.write_csv(Path("results/eval_sonnet55/sonnet_vs_haiku.csv"), rows)
for r in rows:
    if r["metric"] == "ndcg@20":
        print(f"{r['setting']:5} {r['qrels']:9} {r['variant']:13} H {r['haiku']:.3f} S {r['sonnet']:.3f} "
              f"diff {r['diff']:+.3f} W/L {r['sonnet_wins']}/{r['haiku_wins']} p={r['p']}")
