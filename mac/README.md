# Generating UFD / SFD descriptions

These scripts ran AutoDDG's four LLM calls (semantic profile, topic, UFD, SFD) on all 437 tables and produced
[`ntcir_ddg_labels/descriptions.jsonl`](../ntcir_ddg_labels/descriptions.jsonl). The prompts are AutoDDG's, unchanged;
[`notebooks/04_descriptions_and_labels.ipynb`](../notebooks/04_descriptions_and_labels.ipynb) shows them for one table.
You only need this folder to **regenerate** descriptions (another model or prompt); everything else in the repo reads
the finished file.

| File | Role |
|---|---|
| `generate_descriptions.py` | loops over `tables.jsonl` (notebook 01's output), caches every call, resumes after a stop |
| `zen_common.py` | one table through AutoDDG (`describe_table`), the cache and retries |
| `claude_cli.py` | AutoDDG LLM client that calls headless Claude Code (`claude -p`) on a Claude subscription |
| `export_descriptions.py` | merges per-model outputs into `ntcir_ddg_labels/descriptions.jsonl` |

## Setup (Python 3.10–3.12)

Python 3.13 does not work (AutoDDG's `fastembed` pin needs an `mmh3` wheel that 3.13 lacks).

```bash
uv venv -p 3.12 .venv-mac && source .venv-mac/bin/activate && uv pip install -r requirements-mac.txt
```

`requirements-mac.txt` installs AutoDDG at the pinned commit `f286ac6`. You also need `tables.jsonl` from notebook 01
(inside `ntcir_ddg_intermediate.zip`; ask us for the link) and, for the Claude backend, a logged-in `claude` CLI.

## Run (what we did)

```bash
python mac/generate_descriptions.py --backend claude-cli --model claude-haiku-5-5 --effort low \
    --tables ~/ntcir_ddg/intermediate/tables.jsonl --out ~/ntcir_ddg/descriptions/haiku55/descriptions.jsonl --limit 5
```

Drop `--limit 5` for all tables; repeat with `--model claude-sonnet-5-5` and another `--out`. Then:

```bash
python3 mac/export_descriptions.py ~/ntcir_ddg/descriptions/haiku55/descriptions.jsonl ~/ntcir_ddg/descriptions/sonnet55/descriptions.jsonl
```

- **Resume:** run the same command again; finished tables are skipped and every LLM answer is cached in SQLite.
- **One model per file:** every row records its model, and the script refuses to mix models in one `--out`.
- **Usage limits:** when the Claude plan's limit is reached the run stops cleanly; rerun after it resets.
- **Other providers:** `--backend zen` (the default) talks to any OpenAI-compatible API (`--base-url`,
  `--api-key-env`), e.g. the paper's `gpt-4o-mini`.

## Tests (no API calls)

`tests/test_pipeline.py` runs the generator against a mock OpenAI-compatible server (`tests/mock_openai_server.py`)
that injects 429s, 500s and empty answers, and checks caching, resume, backoff and the output format:

```bash
uv pip install -r tests/requirements-test.txt && python -m pytest -q tests
```
