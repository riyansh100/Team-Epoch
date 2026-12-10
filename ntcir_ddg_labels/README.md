# NTCIR-DDG data

**37 queries · 437 datasets · 2 description models**

See the [main README](../README.md) for file links, the difference between human and LLM labels, and a short loading example.

| File | Rows | Contents |
|---|---:|---|
| `queries.csv` | 37 | Original NTCIR queries. |
| `datasets.csv` | 437 | Original metadata and descriptions; `url` links to Data.gov, `table_url` to the CSV. |
| `human_labels.csv` | 695 | Original NTCIR human relevance grades. Missing pairs are unjudged. |
| `llm_labels.csv` | 16,169 | Claude Opus 5.5 relevance grades for every query–dataset pair, with reasons. |
| `descriptions.jsonl` | 874 | `doc_id`, `title`, `model`, `ufd`, `sfd`; 437 rows each for Haiku 5.5 and Sonnet 5.5. |

Grades: **0 = not relevant, 1 = partially relevant, 2 = highly relevant**. UFD is a user-focused description; SFD is a search-focused description (the AutoDDG paper's terms). Generated text is preserved from the latest successful complete attempt for each dataset and model.

`extra/` contains optional DSEBench human labels, the labelling prompt, and its licence. The prompts behind
`descriptions.jsonl` and `llm_labels.csv`, with one real exchange each, are shown in
[`notebooks/04_descriptions_and_labels.ipynb`](../notebooks/04_descriptions_and_labels.ipynb).

`datasets.csv` columns: `doc_id`, `title`, `description`, `publisher`, `url` (Data.gov page), `license`,
`attribution`, `table_url` (the CSV file we used), `n_rows`, `n_cols`, `table_header` (the table's column names, as a
JSON list: `json.loads(row.table_header)`).

## Where it comes from and what we changed

**The original data.** NTCIR-15 Data Search is a dataset-search benchmark: short queries (e.g. `births by month`) over
46,615 Data.gov datasets. Human assessors graded only a small pool of datasets per query. The AutoDDG paper built
"NTCIR-DDG" from it but did not release that benchmark.

**What we changed:**

1. **Rebuilt the benchmark.** We kept queries with at least 5 relevant and 10 graded datasets that have a CSV table:
   37 queries and 437 datasets. Each query's pool has 10–42 datasets (about 19 on average). Those 695 pairs are
   `human_labels.csv`. The queries themselves are always the original NTCIR queries.
2. **Labelled every pair with an LLM.** Claude Opus 5.5 graded all 37 × 437 pairs from each dataset's title,
   description, columns and sample rows; it never saw any generated description. That is `llm_labels.csv`, so
   retrieval can be scored over all 437 datasets, not only each query's pool.
3. **Generated descriptions.** Claude Haiku 5.5 and Sonnet 5.5 wrote a UFD and an SFD for every dataset with the
   unmodified AutoDDG library. That is `descriptions.jsonl`. These models wrote descriptions only, never labels.

**How good are the LLM labels?** They agree with NTCIR on 61% of pairs and with DSEBench's human grades on 76%; the two
human sources agree with each other on only 62%. The LLM is **stricter** than NTCIR: it often gives 0 where NTCIR gave
1, and 10 queries have no relevant dataset under the LLM labels.

## Which labels to use

- **To compare with the AutoDDG paper:** for each query, rank only the datasets in `human_labels.csv` and score with
  those grades.
- **To evaluate over all 437 datasets:** rank all of them and score with `llm_labels.csv`. Do not score the open
  setting with human labels alone: every dataset outside a query's pool is unjudged, and counting it as 0 penalises
  any retriever that finds relevant datasets the 2020 pool missed.
- **Skip queries that have no relevant dataset** under the labels you use, or they pull every average down.

```python
import pandas as pd

human = pd.read_csv("ntcir_ddg_labels/human_labels.csv")
llm = pd.read_csv("ntcir_ddg_labels/llm_labels.csv")

# grades as {qid: {doc_id: grade}}, keeping only queries with at least one relevant dataset
human_grades = {q: dict(zip(g.doc_id, g.grade)) for q, g in human.groupby("qid") if g.grade.max() > 0}
llm_grades = {q: dict(zip(g.doc_id, g.grade)) for q, g in llm.groupby("qid") if g.grade.max() > 0}
```

To refresh the unified descriptions after generation, run from the repository root:

```bash
python3 mac/export_descriptions.py /path/to/haiku55/descriptions.jsonl /path/to/sonnet55/descriptions.jsonl
```

## Credits and licences

- NTCIR queries and grades: CC BY 4.0, from <https://huggingface.co/datasets/mpkato/ntcir_data_search>. Cite Kato et
  al., *Overview of the NTCIR-15 Data Search Task*, NTCIR-15, 2020.
- DSEBench grades (`extra/`): Apache 2.0, from <https://zenodo.org/records/17805089>. We kept only our queries and
  datasets and took the majority of each pair's votes.
- Dataset metadata: each dataset's own licence, in the `license` and `attribution` columns.
- LLM labels: Team Epoch, made with Claude Opus 5.5 on 2026-11-22; CC BY 4.0. Regenerate this folder with
  `labeling/export_release.py`.
- AutoDDG: Zhang et al., *AutoDDG: Automated Dataset Description Generation using Large Language Models*, SIGMOD 2026,
  doi:10.1145/3786626.
- Generated UFD/SFD descriptions: Team Epoch, made with Claude Haiku 5.5 and Claude Sonnet 5.5; model recorded on each row.
