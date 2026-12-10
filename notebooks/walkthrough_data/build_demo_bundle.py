"""Build the small demo bundle that notebooks/00_walkthrough.ipynb replays on Colab (Mac only; needs the local files).

    python notebooks/walkthrough_data/build_demo_bundle.py \
        --tables ~/ntcir_ddg/intermediate/tables.jsonl \
        --cache ~/ntcir_ddg/descriptions/haiku55/llm_cache.sqlite \
        --descriptions ~/ntcir_ddg/descriptions/haiku55/descriptions.jsonl \
        --batches results/labels_final/batches

For each demo table it runs AutoDDG's four steps (semantic profile, topic, UFD, SFD) exactly as
mac/zen_common.describe_table did, but against the recorded Haiku 5.5 cache only: any call that is not in the cache
raises, so nothing new is generated. Every (prompt, answer) pair AutoDDG asked for is saved, so the notebook can run
the same AutoDDG code with a replay client and get the same UFD/SFD without an API key.

Outputs (next to this script):
  demo_tables.jsonl      the AutoDDG inputs for each table (sample rows, profiles), plus the card the LLM labeller saw
  demo_llm_replay.jsonl  one row per LLM call: model, messages, recorded answer
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mac"))
import pandas as pd  # noqa: E402
import zen_common as zc  # noqa: E402

DEMO_IDS = [
    "da687cca-3a5e-402c-8657-1c70fefe7322",  # DBEDT Average Annual Regular Gasoline Price Hawaii Vs U.S.
    "375547ae-48e6-4b07-8f5a-f7968addc0ca",  # Motor Vehicle Occupant Death Rate, by Age and Gender, 2012
    "ac38f50b-5f98-4f14-9ae9-963e758ad308",  # VSRR - State and National Provisional Counts for Live Births
]
MODEL = "claude-haiku-5-5"
KEEP = ("id", "title", "original_description", "publisher", "url", "license", "n_rows", "n_cols", "columns",
        "sample_csv", "basic_profile", "structural_profile")


def replay_key(model: str, messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps({"model": model, "messages": messages}, sort_keys=True,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


class CacheOnly:
    """Stands in for the OpenAI client: reaching it means the call was not recorded."""

    class chat:  # noqa: N801
        class completions:  # noqa: N801
            @staticmethod
            def create(**_):
                raise zc.FatalAPIError("not_cached", "call not in the recorded cache", 9)


class Recorder(zc.CachingLLMClient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = []

    def chat_completions_create(self, model, messages, temperature=0.0, **kwargs):
        resp = super().chat_completions_create(model, messages, temperature, **kwargs)
        self.calls.append({"key": replay_key(model, messages), "model": model, "messages": messages,
                           "response": {"choices": resp["choices"], "usage": resp.get("usage")}})
        return resp


def labeller_card(batches: Path, doc_id: str) -> str:
    for p in sorted(batches.glob("batch_*.json")):
        b = json.loads(p.read_text())
        for handle, d in b["datasets"].items():
            if d == doc_id:
                user = b["user"]
                start = user.index(f"### {handle}\n")
                end = user.find("\n### D", start + 5)
                return user[start:end if end > 0 else None].strip()
    raise KeyError(doc_id)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--descriptions", type=Path, required=True)
    ap.add_argument("--batches", type=Path, required=True)
    args = ap.parse_args()
    out = Path(__file__).resolve().parent

    tables = {}
    with args.tables.open() as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in DEMO_IDS:
                tables[r["id"]] = r
    saved = {}
    for line in args.descriptions.open():
        r = json.loads(line)
        if r["id"] in DEMO_IDS and not r.get("error"):
            saved[r["id"]] = r

    llm = Recorder(CacheOnly(), str(args.cache), send_temperature=False, verbose=False)
    pipe = zc.build_autoddg(llm, MODEL)
    demo_rows, calls = [], []
    for doc_id in DEMO_IDS:
        t = tables[doc_id]
        res = zc.describe_table(pipe, llm, t)
        assert res["ufd"] == saved[doc_id]["ufd"] and res["sfd"] == saved[doc_id]["sfd"], doc_id
        assert res["group_size_used"] == 0 and res["sample_cells_truncated"] == 0, doc_id
        # the notebook makes exactly these four calls, in this order
        assert len(llm.calls) == 4, (doc_id, len(llm.calls))
        for step, c in zip(("semantic", "topic", "ufd", "sfd"), llm.calls):
            calls.append({"doc_id": doc_id, "step": step, **c})
        llm.calls = []
        row = {k: t.get(k) for k in KEEP}
        row["labeller_card"] = labeller_card(args.batches, doc_id)
        row["recorded"] = {k: saved[doc_id][k] for k in ("topic", "ufd", "sfd", "semantic_profile")}
        demo_rows.append(row)
        print(f"{doc_id}  {t['title'][:60]}  sample {len(t['sample_csv'])} chars  ok")

    with (out / "demo_tables.jsonl").open("w") as f:
        for r in demo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "demo_llm_replay.jsonl").open("w") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {len(demo_rows)} tables and {len(calls)} recorded calls to {out}")
    _ = pd, io  # imported for zen_common's flow


if __name__ == "__main__":
    main()
