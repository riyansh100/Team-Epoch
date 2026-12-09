"""Step 2: ask an LLM how each candidate differs from its relevant dataset, then verify by hand.

Fills diff_type (time | geography | attributes | granularity | topic | none) and a first-pass is_hard_negative
(yes = same topic as the relevant dataset but fails the query on one of those aspects; no = simply off-topic, or
actually relevant, which means the label is wrong). Write results to a new CSV; then open it in a spreadsheet,
check at least ~100-150 rows and put your initials in verified_by.

Backends:
  --backend claude   headless Claude Code (`claude -p`), counts against a Claude plan, same as labeling/run_labels.py
  --backend dry      no LLM; prints the first prompt so you can check it

Usage:
  python label_diff.py --labels ../Team-Epoch/ntcir_ddg_labels --candidates out/candidates.csv \
      --out out/candidates_labeled.csv --backend claude --model claude-haiku-5-5
"""
import argparse
import json
import shutil
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import load_labels

PROMPT = """You compare two {corpus} datasets for a dataset-search query.

Query: {query}

Dataset A (judged RELEVANT to the query):
{a}

Dataset B (judged NOT relevant to the query):
{b}

Answer in JSON only: {{"diff_type": one of "time","geography","attributes","granularity","topic","none",
"is_hard_negative": "yes" or "no", "reason": "<= 20 words"}}.
diff_type is the main reason B fails the query while A satisfies it. "topic" means B is about something else.
"none" means B actually satisfies the query too. is_hard_negative is "yes" only if B is on the same topic as A
and fails because of time, geography, attributes or granularity."""

STRICT_RULE = """
Strict rule: B counts as a hard negative ONLY if the aspect where B differs is something the QUERY itself asks for.
- If the query names no year or period, a different year or version is NOT a reason: use "none" (B serves the query as well as A).
- If the query names no place, a different place is NOT a reason: use "none".
- If A itself barely matches the query and B matches it about equally well, use "none".
- Use "topic" if B is about a different subject than the query.
Say "yes" only when B clearly fails a requirement stated in the query (a named time, place, field/measure, or level of detail)
that A satisfies better."""


def card(row, max_cols=40):
    cols = json.loads(row["table_header"]) if isinstance(row.get("table_header"), str) else []
    desc = str(row.get("description") or "")[:800]
    pub = row.get("publisher") if isinstance(row.get("publisher"), str) else ""
    return (f"Title: {row['title']}\nPublisher: {pub}\nDescription: {desc}\n"
            f"Columns: {', '.join(cols[:max_cols])}{' ...' if len(cols) > max_cols else ''}"
            + (f"\nSample data: {str(row['data_sample'])[:600]}" if isinstance(row.get("data_sample"), str) and row["data_sample"] else ""))


def ask_claude(prompt, model):
    # prompt goes via stdin: multi-line argv breaks claude.cmd on Windows
    r = subprocess.run([shutil.which("claude") or "claude", "-p", "--model", model, "--output-format", "json"],
                       input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=300)
    text = json.loads(r.stdout)["result"]
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["claude", "dry"], default="dry")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--corpus", default="Data.gov", help='corpus name in the prompt, e.g. "ACORDAR (RDF open data)"')
    ap.add_argument("--strict", action="store_true", help="add the rule: the difference must be something the query asks for")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    _, datasets, _, _ = load_labels(args.labels)
    meta = {r["doc_id"]: r for r in datasets.to_dict("records")}
    cand = pd.read_csv(args.candidates, dtype=str, encoding="utf-8").fillna("")
    if args.backend != "dry" and Path(args.out).exists():  # resume from a previous partial run
        cand = pd.read_csv(args.out, dtype=str, encoding="utf-8").fillna("")
        print(f"resuming from {args.out}")
    prompt_tpl = PROMPT + STRICT_RULE if args.strict else PROMPT
    if args.limit:
        cand = cand.head(args.limit)
    if args.backend == "dry":
        r = cand.iloc[0]
        print(prompt_tpl.format(corpus=args.corpus, query=r.query, a=card(meta[r.pos_doc]), b=card(meta[r.neg_doc])))
        return
    for c in ["diff_type", "is_hard_negative", "llm_reason"]:
        if c not in cand:
            cand[c] = ""
    todo = [i for i, r in cand.iterrows() if not r.diff_type]  # resumable: skips rows already labeled

    def work(i):
        r = cand.loc[i]
        prompt = prompt_tpl.format(corpus=args.corpus, query=r.query, a=card(meta[r.pos_doc]), b=card(meta[r.neg_doc]))
        try:
            return i, ask_claude(prompt, args.model)
        except Exception as e:  # failed rows stay empty and can be re-run
            print(f"row {i}: {e}")
            return i, None

    with ThreadPoolExecutor(args.workers) as ex:
        for n, (i, ans) in enumerate(ex.map(work, todo), 1):
            if ans:
                cand.loc[i, ["diff_type", "is_hard_negative", "llm_reason"]] = [
                    ans.get("diff_type", ""), ans.get("is_hard_negative", ""), ans.get("reason", "")]
            if n % 20 == 0:
                cand.to_csv(args.out, index=False)  # checkpoint
                print(f"{n}/{len(todo)}", flush=True)
    cand.to_csv(args.out, index=False)
    print(cand.is_hard_negative.value_counts().to_string())
    print(cand.diff_type.value_counts().to_string())


if __name__ == "__main__":
    main()
