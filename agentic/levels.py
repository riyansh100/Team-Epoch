"""Build the four detail levels shown to the agent for each dataset.

    L0  title + first sentence of the description
    L1  publisher, size, column names (+ topic when generated descriptions are given)
    L2  full description (the generated one when given, else the original)
    L3  full dataset card: the L2 description plus columns (+ profile and sample rows when --source is given)

Each row records which inputs were used, so results show what the agent saw.

    python -m agentic.levels --out results/levels.jsonl [--source ntcir_ddg_intermediate.zip]
        [--descriptions ntcir_ddg_labels/descriptions.jsonl --description-model claude-haiku-5-5]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "labeling"))
from build_batches import DESC_CHARS, Source, card, clip  # noqa: E402
from build_batches import load as load_source  # noqa: E402

from agentic.data import Dataset, load, load_generated  # noqa: E402

LEVELS = ("L0", "L1", "L2", "L3")
L0_SUMMARY_CHARS = 160
L1_COLUMNS = 30


def first_sentence(text: str) -> str:
    """First sentence of the text, clipped to L0_SUMMARY_CHARS."""
    text = " ".join((text or "").split())
    end = re.search(r"(?<=[.!?])\s", text)
    return clip(text[: end.start()] if end else text, L0_SUMMARY_CHARS)


def _or_unknown(n: int | None) -> str:
    return "?" if n is None else str(n)


def level_1(ds: Dataset, topic: str | None) -> str:
    lines = [f"Publisher: {clip(ds.publisher, 100) or '(unknown)'}",
             f"Size: {_or_unknown(ds.n_rows)} rows x {_or_unknown(ds.n_cols)} columns"]
    if topic:
        lines.append(f"Topic: {topic}")
    if ds.columns:
        extra = len(ds.columns) - L1_COLUMNS
        more = f", ... (+{extra} more)" if extra > 0 else ""
        lines.append("Columns: " + ", ".join(clip(c, 40) for c in ds.columns[:L1_COLUMNS]) + more)
    return "\n".join(lines)


def build(ds: Dataset, table: dict | None, generated: dict | None) -> dict:
    """Levels for one dataset. table: profiled table or None. generated: generated description row or None."""
    generated = generated or {}
    ufd, topic = generated.get("ufd"), generated.get("topic")
    # some descriptions are very long; clip to the same length the L3 card uses
    description = ufd or clip(ds.description, DESC_CHARS)
    has_profile = table is not None
    table = table or {"columns": ds.columns, "n_rows": ds.n_rows, "n_cols": ds.n_cols}
    return {
        "doc_id": ds.doc_id,
        "L0": f"{clip(ds.title, 150)} — {first_sentence(ufd or ds.description) or '(no description)'}",
        "L1": level_1(ds, topic),
        "L2": description or "(no description)",
        "L3": card("Dataset", {"title": ds.title, "publisher": ds.publisher, "description": ufd or ds.description}, table),
        "sources": {"L1_topic": bool(topic), "L2": f"ufd:{generated.get('model', '?')}" if ufd else "original",
                    "L3_profile": has_profile},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, help="zip or folder with profiled tables")
    ap.add_argument("--descriptions", type=Path, help="generated descriptions (jsonl)")
    ap.add_argument("--description-model", help="model to use when the descriptions file has several")
    ap.add_argument("--out", type=Path, default=Path("results/levels.jsonl"))
    args = ap.parse_args()

    bench = load()
    tables = load_source(Source(args.source))[2] if args.source else {}
    generated = load_generated(args.descriptions, args.description_model)[0] if args.descriptions else {}
    rows = [build(ds, tables.get(d), generated.get(d)) for d, ds in sorted(bench.datasets.items())]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    print(f"wrote {len(rows)} datasets to {args.out}  (profiles: {len(tables)}, descriptions: {len(generated)})")
    for level in LEVELS:
        chars = [len(r[level]) for r in rows]
        print(f"{level}: chars median={statistics.median(chars):.0f} mean={statistics.mean(chars):.0f} max={max(chars)}")


if __name__ == "__main__":
    main()
