"""Shared helpers for Direction 3 (hard-negative evaluation)."""
import json
import re
from pathlib import Path

import pandas as pd

US_STATES = (
    "alabama alaska arizona arkansas california colorado connecticut delaware florida georgia hawaii idaho illinois "
    "indiana iowa kansas kentucky louisiana maine maryland massachusetts michigan minnesota mississippi missouri "
    "montana nebraska nevada ohio oklahoma oregon pennsylvania tennessee texas utah vermont virginia washington "
    "wisconsin wyoming").split() + ["new york", "new jersey", "new mexico", "new hampshire", "north carolina",
                                    "south carolina", "north dakota", "south dakota", "rhode island", "west virginia"]
CITIES = ["baltimore", "chicago", "seattle", "boston", "los angeles", "san francisco", "austin", "denver",
          "new orleans", "philadelphia", "detroit", "nyc", "new york city", "montgomery county", "cook county"]
YEAR_RE = re.compile(r"\b(18[5-9]\d|19\d\d|20[0-3]\d)\b")


def load_labels(label_dir):
    d = Path(label_dir)
    queries = pd.read_csv(d / "queries.csv")
    datasets = pd.read_csv(d / "datasets.csv")
    llm = pd.read_csv(d / "llm_labels.csv")
    human = pd.read_csv(d / "human_labels.csv")
    return queries, datasets, llm, human


def doc_text(row, with_header=True):
    parts = [str(row.get("title") or ""), str(row.get("description") or "")]
    if with_header and isinstance(row.get("table_header"), str):
        try:
            parts.append(" ".join(json.loads(row["table_header"])))
        except json.JSONDecodeError:
            pass
    return " ".join(parts)


def coverage(text):
    """Cheap heuristic: years and places mentioned in a dataset's metadata."""
    t = text.lower()
    years = sorted(set(YEAR_RE.findall(t)))
    places = sorted({p for p in US_STATES + CITIES if re.search(r"\b" + re.escape(p) + r"\b", t)})
    return years, places


def guess_diff(pos_text, neg_text):
    """Heuristic difference type between a relevant dataset and a candidate negative.
    Only a hint for the LLM / human pass; never the final label."""
    py, pp = coverage(pos_text)
    ny, np_ = coverage(neg_text)
    hints = []
    if py and ny and not set(py) & set(ny):
        hints.append("time")
    if pp and np_ and not set(pp) & set(np_):
        hints.append("geography")
    return "|".join(hints) or "unknown"
