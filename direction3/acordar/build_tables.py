"""ACORDAR step 5: turn each pooled RDF dataset into a small pseudo-table, in the tables.jsonl format that
Team-Epoch/mac/generate_descriptions.py (AutoDDG UFD/SFD) reads.

Pseudo-table: one row per RDF subject, one column per predicate (readable name, e.g. "postal code"), cell = the
object (literal text, or the readable local name of a URI). We keep the --cols most frequent predicates plus
rdf:type (as column "type"), and the --rows subjects that fill the most of those columns. This is the RDF analogue
of the CSV sample AutoDDG gets for NTCIR tables.

Only datasets that appear in the benchmark pools are converted (that is all eval_hardneg.py needs).

Usage:
  python acordar/build_tables.py --zip ../acordar_raw/acordar-files.zip --labels acordar/acordar_labels_136 \
      --pools acordar/out136/benchmark_strict_v2/pools.json --out acordar/out136/tables.jsonl
"""
import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rdflib import Literal, URIRef
from rdflib.plugins.parsers.ntriples import W3CNTriplesParser

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def readable(uri):
    s = str(uri).rstrip("/#")
    s = re.split(r"[#/]", s)[-1] or s
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s).replace("_", " ").replace("-", " ")
    return " ".join(s.split()).lower()[:60]


class Sink:
    def __init__(self):
        self.rows = defaultdict(dict)  # subject -> {column: value}
        self.pred_count = Counter()
        self.n = 0

    def triple(self, s, p, o):
        self.n += 1
        col = "type" if str(p) == RDF_TYPE else readable(p)
        val = " ".join(str(o).split())[:300] if isinstance(o, Literal) else readable(o)
        self.pred_count[col] += 1
        self.rows[str(s)].setdefault(col, val)  # first value per subject/predicate


def read_dataset(z, name, max_lines):
    sink = Sink()
    parser = W3CNTriplesParser(sink=sink)
    with z.open(name) as f:
        for n, raw in enumerate(f):
            if n >= max_lines:
                break
            line = raw.decode("utf-8", "replace").strip()
            if line and not line.startswith("#"):
                try:
                    parser.parsestring(line)
                except Exception:
                    pass
    return sink


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lines", type=int, default=200_000)
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--rows", type=int, default=10)
    args = ap.parse_args()

    ds = pd.read_csv(Path(args.labels) / "datasets.csv", dtype=str, keep_default_na=False).set_index("doc_id")
    wanted = sorted({d for pool in json.loads(Path(args.pools).read_text()).values() for d in pool})
    z = zipfile.ZipFile(args.zip)
    members = {f"d{int(m.group(1))}": i.filename for i in z.infolist()
               if (m := re.search(r"(\d+)\.nt$", i.filename))}
    out = open(args.out, "w", encoding="utf-8")
    ok = 0
    for k, d in enumerate(wanted, 1):
        meta = ds.loc[d]
        rec = {"id": d, "title": meta.title, "original_description": meta.description}
        if d not in members:
            rec["error"] = "not in zip"
        else:
            s = read_dataset(z, members[d], args.max_lines)
            cols = [c for c, _ in s.pred_count.most_common(args.cols + 1) if c != "type"][: args.cols]
            if s.pred_count.get("type"):
                cols = ["type"] + cols
            if not cols:
                rec["error"] = "no triples"
            else:
                subj = sorted(s.rows, key=lambda x: -sum(c in s.rows[x] for c in cols))[: args.rows]
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\n")
                w.writerow(cols)
                for x in subj:
                    w.writerow([s.rows[x].get(c, "") for c in cols])
                filled = {c: sum(c in r for r in s.rows.values()) for c in cols}
                rec["sample_csv"] = buf.getvalue()
                rec["basic_profile"] = (f"RDF dataset converted to a table: {len(s.rows)} subjects (rows) and "
                                        f"{len(s.pred_count)} distinct predicates read from {s.n} triples"
                                        f"{' (first ' + str(args.max_lines) + ' lines only)' if s.n >= args.max_lines else ''}. "
                                        f"Showing the {len(cols)} most frequent predicates as columns.")
                rec["structural_profile"] = "\n".join(
                    f"**{c}**: present for {filled[c]} of {len(s.rows)} subjects" for c in cols)
                ok += 1
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if k % 100 == 0:
            print(f"{k}/{len(wanted)}", flush=True)
    out.close()
    print(f"{ok}/{len(wanted)} pooled datasets converted -> {args.out}")


if __name__ == "__main__":
    main()
