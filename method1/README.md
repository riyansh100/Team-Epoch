# Method 1: multi-level, query-adaptive dataset descriptions

Owner: Riyansh Sachdev. Proposal direction 1 (RQ2): do structured, multi-level descriptions beat AutoDDG's fixed
UFD/SFD, and does picking only the metadata a query asks for keep accuracy while using less context?

## What it does

One LLM call per table (Claude Haiku 5.5, the same model and `claude -p` backend as the team's UFD/SFD baseline) turns
the AutoDDG evidence (title, original description, content profile, sample rows) into a layered description:

| Layer | Content | Avg. size |
|---|---|---|
| L0 summary | one sentence | ~47 tokens |
| L1 keywords | 15–25 search terms, synonyms, expanded abbreviations | +100 |
| Core | L1 + what the data measures + topics | ~204 |
| Facet: temporal | year range, time unit ("monthly, by month") | |
| Facet: spatial | coverage, geographic level ("by state"), places | |
| Facet: breakdown | what one row is, what it can be split by | |
| Full | core + all three facets | ~322 |

Years and time units come from the data profile wherever the profiler found them (`facts.py`, no LLM; 220 of 437
tables). The model's own guess is used only where the rules found nothing (165 tables), so the temporal layer is
grounded in the data rather than in the title.

**Query-adaptive selection** (`multilevel.py: query_facets`): simple, transparent rules read what a query asks for
(a year, "monthly", "trend" → temporal; "us", "by state", "new york" → spatial; "by", "vs", "age" → breakdown) and the
dataset's text becomes core + only those facets. When the query names a year inside a dataset's year range, a
"covers <year>" term is added. Of the 37 queries, 12 ask about time, 17 about place, 16 for a breakdown, 6 for none.

## Results (BM25, NDCG; `results/`)

Two evaluation settings, as in `evaluation/open_corpus.py`:

* **Pool / human labels**: each query ranks only its ~19 NTCIR candidates, scored with NTCIR's human labels (the AutoDDG
  paper's setting). Random order already scores 0.70 here, so differences are small.
* **Open / LLM labels**: each query ranks all 437 datasets, scored with the Opus 5.5 labels (27 queries with at least one
  relevant dataset). Harder and more discriminating; random order scores 0.03.

| Variant | Pool NDCG@20 | Open NDCG@20 | Open NDCG@10 | Open recall@100 | Tokens / dataset |
|---|---|---|---|---|---|
| Original (Data.gov) | 0.712 | 0.341 | 0.290 | 0.721 | 247 |
| UFD (AutoDDG, Haiku) | 0.726 | 0.457 | 0.403 | 0.763 | 215 |
| SFD (AutoDDG, Haiku) | 0.747 | **0.626** | **0.593** | 0.840 | 1,733 |
| ML-L0 summary | 0.704 | 0.320 | 0.276 | 0.642 | 47 |
| ML-L1 summary + keywords | 0.755 | 0.478 | 0.420 | 0.819 | 147 |
| ML-Core | 0.765 | 0.489 | 0.455 | 0.844 | 204 |
| ML-Full (all layers) | **0.769** | 0.510 | 0.466 | **0.871** | 322 |
| **ML-Adaptive** (core + facets the query asks for) | 0.763 | 0.517 | 0.486 | 0.856 | **252** |
| Original + ML-Adaptive | 0.750 | 0.537 | 0.474 | 0.856 | 499 |
| SFD + adaptive facets | 0.756 | **0.637** | **0.611** | 0.843 | 1,781 |

Paired randomization tests (`paired_vs_*.csv`, NDCG@20):

1. **Paper setting: multi-level matches or beats SFD at ~1/5–1/7 of its length.** ML-Full 0.769, ML-Core 0.765 and
   ML-Adaptive 0.763 vs SFD 0.747 (differences vs SFD not significant, p ≈ 0.4); all are significantly above the
   original descriptions (p ≤ 0.01).
2. **Whole corpus: SFD keeps the lead.** ML-Adaptive 0.517 vs SFD 0.626 (p = 0.03). SFD's ~860 words of vocabulary
   expansion help most on vague queries that ask for no facet (by_facet.csv: SFD 0.64 vs ML-Adaptive 0.38 on those 4
   queries). At similar length, ML-Adaptive beats UFD (0.517 vs 0.457) and the original text (+0.18, p = 0.0002).
3. **Adaptive selection cuts context without losing accuracy.** ML-Adaptive uses 22% fewer tokens than ML-Full with
   equal or better ranking (open NDCG@10 +0.020, 9 wins / 2 losses, p = 0.08; NDCG@20 +0.006; pool −0.006, n.s.).
4. **Time-aware queries benefit most.** On the 10 queries that ask about time, ML-Adaptive (0.578) is level with SFD
   (0.569) at 1/7 of the tokens; on place queries it is close (0.586 vs 0.592).
5. **Structured facets add to SFD.** SFD + adaptive facets is the best variant overall in the open setting (0.637 vs
   0.626 NDCG@20, 0.611 vs 0.593 NDCG@10), though the gain is not significant on 27 queries.
6. **Keywords carry most of the signal.** The summary alone (L0) is too thin for BM25 (0.320); adding keywords (L1)
   gives the largest single jump (+0.16 open).

Takeaway: for a fixed context budget (e.g. an agent or reranker reading many candidates), the multi-level format is far
more token-efficient than SFD, and the layers let a system choose how much to read. These layers are what method 4
(agentic progressive disclosure) can reveal step by step: `results/multilevel_descriptions.jsonl`.

Limits: BM25 only (dense/rerank is method 2); 27–37 queries, so many differences are not significant; query facets are
rule-based; generation cost ≈ 2.1M tokens for 437 tables (one call each, vs AutoDDG's 4+ calls per table).

## Run it

Data: unzip `ntcir_ddg_intermediate.zip` (from Rex) to `../data/ntcir_ddg/`. Environment: see `mac/README.md`. The
Claude CLI must be logged in (`claude auth login`); the script also finds the copy bundled with the Claude desktop app.

```bash
python method1/generate.py --tables ../data/ntcir_ddg/intermediate/tables.jsonl --out ../data/ntcir_ddg/method1/multilevel.jsonl --limit 5
```

```bash
python method1/generate.py --tables ../data/ntcir_ddg/intermediate/tables.jsonl --out ../data/ntcir_ddg/method1/multilevel.jsonl --concurrency 3 --yes
```

```bash
python method1/evaluate.py --source ../data/ntcir_ddg --multilevel ../data/ntcir_ddg/method1/multilevel.jsonl --out method1/results
```

Generation resumes where it stopped and caches every answer; `--dry-run` prints the plan and the first prompt. Tests
(offline): `python -m pytest -q tests/test_method1.py`.

## Files

| File | What |
|---|---|
| `facts.py` | rule-based time/place facts from the profile |
| `multilevel.py` | prompt, JSON parsing, layers → text, query facets |
| `generate.py` | one Haiku call per table, cached and resumable |
| `evaluate.py` | all variants, pool + open settings, paired tests, token counts, per-facet scores |
| `results/summary.csv` | every metric for every variant, setting and label set |
| `results/per_query.csv` | per-query scores (with the facets each query asked for) |
| `results/paired_vs_original.csv`, `paired_vs_sfd.csv`, `paired_vs_ml_full.csv` | mean difference, wins/losses, p |
| `results/by_facet.csv` | NDCG@20 for queries asking about time / place / breakdown / none |
| `results/tokens.csv` | average description length per variant |
| `results/multilevel_descriptions.jsonl` | the 437 multi-level descriptions (`doc_id`, `model`, all layers) |
