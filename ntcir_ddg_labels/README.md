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

`extra/` contains optional DSEBench human labels, the labelling prompt, and its licence.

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
