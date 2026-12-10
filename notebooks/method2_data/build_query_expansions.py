"""Query-side expansion for 03_modern_retrieval.ipynb: ask an LLM to imagine the dataset a query is looking for.

Two expansions per query, both from the query text alone (the LLM never sees any dataset, label or description):

* hyde:   a Data.gov-style description of a dataset that would answer the query (HyDE, Gao et al. 2022);
* schema: a guessed table title and columns with example values (the "hallucinated schema" idea of CRUSH4SQL,
          Kothyari et al. 2023), to be matched against real tables' columns.

Made with Claude Haiku 5.5, the same model that wrote the Haiku UFD/SFD, through `claude -p` on a Claude subscription
(mac/claude_cli.py). Every prompt and answer is saved, so the notebook only replays them and needs no LLM.

    python notebooks/method2_data/build_query_expansions.py
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "mac"))
from claude_cli import ClaudeCLIClient  # noqa: E402

MODEL = "claude-haiku-5-5"
SYSTEM = "You write metadata for US government open datasets."
INTRO = "A person searched a catalogue of US government open datasets (Data.gov) with this query:\n\n{query}\n\n"
PROMPTS = {
    "hyde": INTRO + ("Write the description of one dataset that would answer the query, as it would appear on "
                     "Data.gov: 60-90 words, plain text, no title, no bullet points, no preamble. "
                     "Write only the description."),
    "schema": INTRO + ("Imagine one CSV table that would answer the query. Give its title and 6-12 column names, each "
                       "with one example value. Use exactly this format and nothing else:\n"
                       "Title: <title>\n"
                       "Columns: <column name> (<example value>); <column name> (<example value>); ..."),
}


def main():
    out = HERE / "query_expansions.jsonl"
    queries = pd.read_csv(ROOT / "ntcir_ddg_labels" / "queries.csv")
    client = ClaudeCLIClient(effort="low")
    jobs = [(q.qid, q.query, kind) for q in queries.itertuples() for kind in PROMPTS]

    def run(job):
        qid, query, kind = job
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPTS[kind].format(query=query)}]
        t0 = time.time()
        r = client.complete(MODEL, messages)
        return {"qid": qid, "query": query, "kind": kind, "model": r.model, "effort": "low",
                "messages": messages, "response": r.choices[0].message.content.strip(),
                "latency_s": round(time.time() - t0, 2)}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run, jobs))
    with open(out, "w") as f:
        for r in sorted(rows, key=lambda r: (r["qid"], r["kind"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} expansions to {out.name}")


if __name__ == "__main__":
    main()
