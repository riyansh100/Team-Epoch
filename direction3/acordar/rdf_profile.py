"""ACORDAR step 0b: turn each dataset's RDF data into "columns" text, from the Zenodo N-Triples dump.

Download https://zenodo.org/records/6683710/files/acordar-files.zip (3.8 GB, md5 048f2a01e5763a132c048ccaaad6ccc4).
The zip is read in place (no full extraction). For every dataset in acordar_labels/datasets.csv this reads up to
--max-lines triples (N-Triples is one triple per line; we use rdflib's N-Triples parser line by line, so huge
files are never loaded whole) and writes back:
  table_header  JSON list: most frequent predicates, as readable names (e.g. "postal code"), then classes
  classes       JSON list: most frequent rdf:type classes
  data_sample   a few readable triples "subject | predicate | object" (used only in the LLM card)
Then "Original+cols" in eval_hardneg.py means metadata + predicates/classes, like column names for NTCIR.

Usage:
  python rdf_profile.py --zip acordar-files.zip --list            # look at the zip layout first
  python rdf_profile.py --zip acordar-files.zip --labels acordar_labels
"""
import argparse
import gzip
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from rdflib import Literal, URIRef
from rdflib.plugins.parsers.ntriples import W3CNTriplesParser

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SKIP_PRED = {RDF_TYPE, "http://www.w3.org/2002/07/owl#sameAs"}


def readable(uri):
    s = str(uri).rstrip("/#")
    s = re.split(r"[#/]", s)[-1] or s
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s).replace("_", " ").replace("-", " ")
    return " ".join(s.split()).lower()[:60]


class Sink:
    def __init__(self):
        self.preds, self.classes, self.sample = Counter(), Counter(), []

    def triple(self, s, p, o):
        p = str(p)
        if p == RDF_TYPE and isinstance(o, URIRef):
            self.classes[readable(o)] += 1
        elif p not in SKIP_PRED:
            self.preds[readable(p)] += 1
            if isinstance(o, Literal) and len(self.sample) < 8 and 3 < len(str(o)) < 120:
                self.sample.append(f"{readable(s)} | {readable(p)} | {str(o)}")


def profile(stream, max_lines):
    sink = Sink()
    parser = W3CNTriplesParser(sink=sink)
    for n, raw in enumerate(stream):
        if n >= max_lines:
            break
        line = raw.decode("utf-8", "replace").strip()
        if not line or line.startswith("#"):
            continue
        try:
            parser.parsestring(line)
        except Exception:
            continue  # skip malformed lines; real-world dumps have some
    return sink


def dataset_id(name, wanted):
    """Map a zip member to a dataset id: first number in the path (basename first) that is in the subset."""
    parts = [Path(name).name] + list(reversed(Path(name).parts[:-1]))
    for part in parts:
        for num in re.findall(r"\d+", part):
            if f"d{int(num)}" in wanted:
                return f"d{int(num)}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--labels", default="acordar_labels")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-lines", type=int, default=200_000)
    ap.add_argument("--top-preds", type=int, default=40)
    ap.add_argument("--top-classes", type=int, default=15)
    args = ap.parse_args()

    z = zipfile.ZipFile(args.zip)
    names = [i for i in z.infolist() if not i.is_dir()]
    if args.list:
        print(f"{len(names)} files; first 20:")
        for i in names[:20]:
            print(f"  {i.file_size:>12,}  {i.filename}")
        return
    path = Path(args.labels) / "datasets.csv"
    ds = pd.read_csv(path, dtype=str, encoding="utf-8").fillna("")
    wanted = set(ds.doc_id)
    members = {}
    for i in names:
        d = dataset_id(i.filename, wanted)
        if d:
            members.setdefault(d, []).append(i)
    print(f"{len(members)}/{len(wanted)} datasets found in the zip")
    prof = {}
    for k, (d, infos) in enumerate(sorted(members.items()), 1):
        total = Sink()
        for info in infos:
            with z.open(info) as f:
                stream = gzip.GzipFile(fileobj=f) if info.filename.endswith(".gz") else io.BufferedReader(f)
                s = profile(stream, args.max_lines)
            total.preds.update(s.preds)
            total.classes.update(s.classes)
            total.sample += s.sample[: 8 - len(total.sample)]
        prof[d] = total
        if k % 100 == 0:
            print(f"{k}/{len(members)}", flush=True)
    for i, r in ds.iterrows():
        s = prof.get(r.doc_id)
        if not s:
            continue
        classes = [c for c, _ in s.classes.most_common(args.top_classes)]
        preds = [p for p, _ in s.preds.most_common(args.top_preds)]
        ds.loc[i, "table_header"] = json.dumps(preds + [c for c in classes if c not in preds], ensure_ascii=False)
        ds.loc[i, "classes"] = json.dumps(classes, ensure_ascii=False)
        ds.loc[i, "data_sample"] = " || ".join(s.sample)
    ds.to_csv(path, index=False, encoding="utf-8")
    filled = (ds.table_header != "[]").sum()
    print(f"table_header filled for {filled}/{len(ds)} datasets -> {path}")


if __name__ == "__main__":
    main()
