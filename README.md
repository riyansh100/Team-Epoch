# Team-Epoch

**Project No. 2 — Dataset Description Generation**

## Start here: run the walkthrough notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/riyansh100/Team-Epoch/blob/ntcir-ddg-pipeline/notebooks/00_walkthrough.ipynb)

**[`notebooks/00_walkthrough.ipynb`](notebooks/00_walkthrough.ipynb) explains what we are doing, from zero, and re-runs it.** It covers the task (text query → dataset search), the NTCIR data, how the human and LLM relevance labels were made and how they compare, what AutoDDG does and exactly which AutoDDG functions we call, a real AutoDDG run on three tables, the full retrieval evaluation (AutoDDG's own BM25 and NDCG) and the results. It runs on a free Colab CPU in a few minutes, with no API key and no GPU.

- **Colab:** click the badge, then *Runtime → Run all*. The first cell clones this repo (branch `ntcir-ddg-pipeline`) and AutoDDG at the pinned commit `f286ac6`, and installs AutoDDG.
- **Locally:** from a clone of this branch, `pip install -r requirements-mac.txt matplotlib jupyter`, then open the notebook.

**Detail notebooks**, linked from the walkthrough section they expand. All run with *Run all* on a free Colab CPU:

- [`notebooks/01_build_ntcir_ddg.ipynb`](notebooks/01_build_ntcir_ddg.ipynb) ([Colab](https://colab.research.google.com/github/riyansh100/Team-Epoch/blob/ntcir-ddg-pipeline/notebooks/01_build_ntcir_ddg.ipynb)): how NTCIR-DDG was built, from the raw NTCIR collection to one profiled record per table. By default it runs the query and dataset selection in a few minutes and skips the heavy part (streaming a 478 GB archive and profiling every table: hours and several GB of disk; we ran it as 4 parallel shards). Its statistics then read the finished tables. Ask us for a link to our `ntcir_ddg_intermediate.zip` if you want the full records.
- [`notebooks/02_eval_retrieval.ipynb`](notebooks/02_eval_retrieval.ipynb) ([Colab](https://colab.research.google.com/github/riyansh100/Team-Epoch/blob/ntcir-ddg-pipeline/notebooks/02_eval_retrieval.ipynb)): the paper's BM25 setting in detail: which fields are indexed, NDCG@5–20 curves, and the change for every query.
- [`notebooks/04_descriptions_and_labels.ipynb`](notebooks/04_descriptions_and_labels.ipynb) ([Colab](https://colab.research.google.com/github/riyansh100/Team-Epoch/blob/ntcir-ddg-pipeline/notebooks/04_descriptions_and_labels.ipynb)): the exact prompts behind `descriptions.jsonl` (AutoDDG's four calls) and `llm_labels.csv` (our labelling prompt), one real exchange each, and which files to use for an improvement.

## Then: Method 2, modern retrieval

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/riyansh100/Team-Epoch/blob/ntcir-ddg-pipeline/notebooks/03_modern_retrieval.ipynb)

**[`notebooks/03_modern_retrieval.ipynb`](notebooks/03_modern_retrieval.ipynb) asks whether AutoDDG's descriptions still help when the search engine is modern.** It compares BM25 with open embedding models (gte-large, bge-m3, Qwen3-Embedding), hybrid search (BM25 + embeddings, fused with RRF), rerankers (bge-reranker-v2-m3, Qwen3-Reranker) and table-aware tricks (one vector per column, LLM-guessed schemas, HyDE query expansion), with what each costs in time. It shows each step on real examples: the exact text a model reads, its vector, the similarity, the reranker's input. Long texts open in a scrollable viewer, and a [text gallery](notebooks/method2_data/text_gallery.md) shows them on one GitHub page.

- **Colab (GPU runtime for the first run):** click the badge, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The first run downloads five open models (~7.6 GB) and scores every query against every dataset, saving the scores in `notebooks/method2_data/scores.npz`. Commit that file (with `scores_meta.json`) and later runs only load it, so they also work on a CPU runtime. All results and the summary at the end are computed from the run.
- **Locally:** use a separate environment from `requirements-mac.txt` (AutoDDG pins an old `huggingface-hub`): `pip install torch transformers sentence-transformers matplotlib scikit-learn jupyter`, then open the notebook; its first cell installs AutoDDG. Running the models needs a GPU (CUDA or Apple MPS).

Ready-to-use data is in [`ntcir_ddg_labels/`](ntcir_ddg_labels/): **37 queries, 437 datasets**, original human relevance labels, LLM relevance labels, and generated descriptions from **Claude Haiku 5.5 and Sonnet 5.5**. No generation or API key is needed to use these files.

## Files to use

| File | What it contains |
|---|---|
| [queries.csv](ntcir_ddg_labels/queries.csv) | 37 original NTCIR search queries (`qid`, `query`). |
| [datasets.csv](ntcir_ddg_labels/datasets.csv) | 437 datasets: `doc_id`, title, original `description`, Data.gov `url`, and CSV `table_url`. |
| [human_labels.csv](ntcir_ddg_labels/human_labels.csv) | **Original NTCIR human labels** for 695 query–dataset pairs. |
| [llm_labels.csv](ntcir_ddg_labels/llm_labels.csv) | **Claude Opus 5.5 labels** for all 16,169 query–dataset pairs, with a short `reason`. |
| [descriptions.jsonl](ntcir_ddg_labels/descriptions.jsonl) | **874 rows**: one row per dataset per model, with both generated UFD and SFD. Both models cover all 437 datasets. |

## Original labels vs. LLM labels

Labels score how relevant a dataset is to a query: **0 = not relevant, 1 = partially relevant, 2 = highly relevant**.

The original human labels cover a small candidate pool for each query. A missing human label means **unjudged**, not grade 0. The LLM labels cover every query–dataset pair and can disagree with the human labels; they are separate judgments, not replacements. Use human labels for evaluation within the original pools, or LLM labels for evaluation across all 437 datasets.

The label model (Opus 5.5) judged the original metadata and table content, without seeing the generated UFD/SFD. Haiku 5.5 and Sonnet 5.5 generated **descriptions**, not these relevance labels.

## Generated UFD / SFD

- **UFD (user-focused description):** a readable summary of the dataset.
- **SFD (search-focused description):** an expanded description for retrieval.

Each line of `descriptions.jsonl` is a JSON object with five fields: `doc_id`, `title`, `model`, `ufd`, `sfd`. Model values are `claude-haiku-5-5` and `claude-sonnet-5-5`. Join to datasets using `doc_id`, and to labels using `doc_id` (plus `qid` to identify the query). The original descriptions remain in `datasets.csv`.

From the repository root:

```python
import pandas as pd

datasets = pd.read_csv("ntcir_ddg_labels/datasets.csv")
human = pd.read_csv("ntcir_ddg_labels/human_labels.csv")
llm = pd.read_csv("ntcir_ddg_labels/llm_labels.csv")
descriptions = pd.read_json("ntcir_ddg_labels/descriptions.jsonl", lines=True)

# Choose one model before joining or evaluating.
sonnet = descriptions[descriptions["model"] == "claude-sonnet-5-5"]
data = datasets.merge(sonnet.drop(columns="title"), on="doc_id", validate="one_to_one")
print(data[["title", "description", "ufd", "sfd"]].head())
```

## More details (optional)

[Data credits and licences](ntcir_ddg_labels/README.md) · [Build the benchmark](notebooks/01_build_ntcir_ddg.ipynb) · [Generate descriptions](mac/README.md) · [Retrieval evaluation](notebooks/02_eval_retrieval.ipynb)

The existing evaluation scripts expect a single model's generation file with an `id` field. For those scripts, filter the unified file to one model and rename `doc_id` to `id` before saving it as JSONL.

## Group Members

1. **Riyansh Sachdev** — `rs10248` — [rs10248@nyu.edu](mailto:rs10248@nyu.edu)
2. **Prateek Saxena** — `ps5838` — [ps5838@nyu.edu](mailto:ps5838@nyu.edu)
3. **Yu-Fei Shih** — `ys7237` — [ys7237@nyu.edu](mailto:ys7237@nyu.edu)
4. **Zachary Wang** — `zw5361` — [zw5361@nyu.edu](mailto:zw5361@nyu.edu)
