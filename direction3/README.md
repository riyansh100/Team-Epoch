# Direction 3: hard-negative evaluation

Do generated dataset descriptions (Original / UFD / SFD, later multi-level ones) still rank the right dataset first
when the pool contains **hard negatives**: datasets on the same topic that fail the query on exactly one point it
asks for (time, geography, attributes or granularity)?

Full write-up (English): https://claude.ai/artifact/V5JY9hjs5wbGSVW8QYCa6r

## Reproduce every result table (one command, no LLM calls, no raw data)

From this folder, with the repo checked out on this branch:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` rebuilds the pools from the committed strict labels (`build_pools.py`, seed 0) and re-scores them
(`eval_hardneg.py`, BM25), for both benchmarks, into `repro/`, then checks every pool and `summary.csv` /
`pair_acc_by_type.csv` against the committed ones. It exits non-zero if anything differs. Takes about a minute.

## Results (BM25, strict labels, 2026-12-08)

Metrics: NDCG@5/10; `hn_top1` = share of queries whose top result is a hard negative; `hn_above_pos` = share of
queries where some hard negative outranks the best relevant dataset; `pair_acc` = share of (relevant, its hard
negative) pairs ranked in the right order (ties 0.5).

**ACORDAR 2.0** (53 queries, 116 pairs: geography 47, attributes 45, time 20, granularity 4). UFD/SFD made by Rex's
`mac/generate_descriptions.py` (claude-haiku-5-5, effort low) from RDF pseudo-tables.

| Variant | NDCG@5 | NDCG@10 | hn_top1 | pair_acc | attributes | geography | granularity | time |
|---|---|---|---|---|---|---|---|---|
| Original | 0.743 | 0.782 | 0.075 | 0.677 | 0.644 | 0.649 | 0.875 | 0.775 |
| Original+cols | 0.775 | 0.795 | 0.019 | 0.698 | 0.611 | 0.713 | 0.875 | 0.825 |
| UFD | 0.731 | 0.761 | 0.113 | 0.681 | 0.711 | 0.670 | 0.625 | 0.650 |
| SFD | 0.768 | 0.817 | 0.094 | 0.690 | 0.667 | 0.745 | 0.750 | 0.600 |

**NTCIR Data Search** (18 queries, 45 pairs: attributes 34, time 8, granularity 3). UFD/SFD from
`../ntcir_ddg_labels/descriptions.jsonl`, scored separately per model.

| Variant | NDCG@10 | hn_top1 | pair_acc | attributes | time | granularity |
|---|---|---|---|---|---|---|
| Original | 0.584 | 0.167 | 0.600 | 0.529 | 0.75 | 1.0 |
| Original+cols | 0.607 | 0.167 | 0.600 | 0.559 | 0.75 | 0.667 |
| UFD (Haiku 5.5) | 0.655 | 0.167 | 0.478 | 0.515 | 0.25 | 0.667 |
| SFD (Haiku 5.5) | 0.768 | 0.056 | 0.778 | 0.735 | 1.0 | 0.667 |
| UFD (Sonnet 5.5) | 0.646 | 0.056 | 0.622 | 0.588 | 0.75 | 0.667 |
| SFD (Sonnet 5.5) | 0.759 | 0.056 | 0.656 | 0.603 | 0.75 | 1.0 |

The pair counts per type are small (granularity 3–4 pairs), so treat per-type numbers as indicative only.

## Layout

| Path | What |
|---|---|
| `common.py` | label loading, text building, year / place heuristics |
| `mine_hardnegs.py` | step 1 (NTCIR): candidate hard negatives per query (TF-IDF neighbours of relevant datasets, top BM25 grade-0 docs) with a heuristic diff hint |
| `label_diff.py` | step 2: LLM labels the diff type and whether the candidate is a hard negative (`--strict`: the difference must be something the query asks for) |
| `build_pools.py` | step 3: pool = relevant + hard negatives (≤10) + 10 random negatives, in notebook 02's `benchmark/` format plus `hardnegs.csv` |
| `eval_hardneg.py` | step 4: score description variants; `--descriptions` (UFD/SFD), `--desc-model` to pick one model, `--extra name=file.jsonl:field` for other variants; add retrievers in `RETRIEVERS` |
| `reproduce.py` | rebuild and check all committed pools and result tables |
| `acordar/prepare_acordar.py` | ACORDAR step 0: sample queries and write labels in the `ntcir_ddg_labels/` format |
| `acordar/rdf_profile.py` | ACORDAR step 0b: predicates / classes / sample triples from the raw dump, used as "columns" |
| `acordar/make_candidates.py` | ACORDAR step 1: human grade-0 datasets as candidates, paired with the closest relevant dataset |
| `acordar/build_tables.py` | ACORDAR step 5: RDF to pseudo-tables (`tables.jsonl`) for `mac/generate_descriptions.py` |
| `acordar/score_strict_check.py` | agreement of `--strict` labels with the 95-row review |

Committed data:

| Path | What |
|---|---|
| `out/candidates_strict.csv` | NTCIR: 869 candidates with strict labels (45 hard negatives) |
| `out/benchmark_strict/`, `out/results_strict/`, `out/results_ddg_haiku/`, `out/results_ddg_sonnet/` | NTCIR pools and results |
| `acordar/acordar_labels_136/` | ACORDAR subset (136 queries, 3,841 datasets) in `ntcir_ddg_labels/` format; `human_labels.csv` = ACORDAR's human 0/1/2 judgments (copied into `llm_labels.csv` so the scripts work unchanged); `datasets.csv` includes the RDF-derived columns |
| `acordar/out136/candidates_strict_v2.csv` | ACORDAR: 3,749 candidates with strict labels; 116 hard negatives after removing duplicate-title pairs and 16 geography rows rejected on review |
| `acordar/out136/benchmark_strict_v2/`, `results_strict_v2/`, `results_ddg/` | ACORDAR pools and results |
| `acordar/out136/descriptions/descriptions.jsonl` | ACORDAR UFD/SFD (1,029 of 1,031 pooled datasets; d53862 was refused) |
| `acordar/out/strict_check_95_labeled.csv`, `acordar/out/review_sample_claude.xlsx` | the 95-row check of `--strict` against a row-by-row review |

About the labels: hard-negative labels come from claude-haiku-5-5 with `--strict`, then a review pass done by
Claude (marked `verified_by = Claude` where filled), **not** by a human annotator. On the 95-row check the strict
labels agreed with the review 84% of the time; every strict "yes" was confirmed, but they are conservative
(12 yes vs 27 in the review). Relevance grades themselves are human for ACORDAR and Rex's Opus 5.5 labels for NTCIR.

## Re-running the whole pipeline (LLM steps and raw data)

Only needed to change the labels. `label_diff.py --backend claude` and `mac/generate_descriptions.py` call headless
Claude Code (`claude -p`) and count against a Claude plan.

NTCIR (labels from `../ntcir_ddg_labels`):

```bash
L=../ntcir_ddg_labels
python mine_hardnegs.py --labels $L --out out/candidates.csv
python label_diff.py --labels $L --candidates out/candidates.csv --out out/candidates_strict.csv \
    --backend claude --model claude-haiku-5-5 --strict
python build_pools.py --labels $L --candidates out/candidates_strict.csv --out out/benchmark_strict
python eval_hardneg.py --labels $L --bench out/benchmark_strict --out out/results_ddg_haiku \
    --descriptions $L/descriptions.jsonl --desc-model claude-haiku-5-5
```

ACORDAR 2.0 needs two downloads:

1. Labels and metadata: `git clone --depth 1 https://github.com/nju-websoft/ACORDAR-2`
2. The RDF dump (3.8 GB, not in git): https://zenodo.org/records/6683710/files/acordar-files.zip
   MD5 `048f2a01e5763a132c048ccaaad6ccc4`. Put it in `../acordar_raw/` (ignored by git). The scripts read it in
   place; no need to unzip.

```bash
A=acordar/acordar_labels_136; Z=../acordar_raw/acordar-files.zip
python acordar/prepare_acordar.py --acordar ACORDAR-2/Data --out $A --n-queries 1000   # 136 = all eligible synthetic queries
python acordar/rdf_profile.py --zip $Z --labels $A
python acordar/make_candidates.py --labels $A --out acordar/out136/candidates.csv
python label_diff.py --labels $A --candidates acordar/out136/candidates.csv --out acordar/out136/candidates_strict.csv \
    --backend claude --model claude-haiku-5-5 --strict --corpus "ACORDAR (RDF open data)"
# then drop duplicate-title pairs and review rows by hand -> candidates_strict_v2.csv
python build_pools.py --labels $A --candidates acordar/out136/candidates_strict_v2.csv --out acordar/out136/benchmark_strict_v2
python acordar/build_tables.py --zip $Z --labels $A --pools acordar/out136/benchmark_strict_v2/pools.json \
    --out acordar/out136/tables.jsonl
# UFD/SFD with Rex's generator (see ../mac/README.md), output to acordar/out136/descriptions/
python eval_hardneg.py --labels $A --bench acordar/out136/benchmark_strict_v2 --out acordar/out136/results_ddg \
    --descriptions acordar/out136/descriptions/descriptions.jsonl
```

The ACORDAR scripts also need `pip install rdflib`. On Windows, set `CLAUDE_BIN` to the Claude Code executable
(e.g. `claude.cmd`) if `claude` is not found; see the Windows fixes in `mac/claude_cli.py` and `mac/zen_common.py`.
