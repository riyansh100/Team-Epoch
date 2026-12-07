"""Combine generation logs into the team's compact descriptions.jsonl (no dependencies).

Run from the repository root:
    python3 mac/export_descriptions.py /path/to/haiku55/descriptions.jsonl /path/to/sonnet55/descriptions.jsonl
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, default=Path('ntcir_ddg_labels/descriptions.jsonl'))
    args = parser.parse_args()
    with open('ntcir_ddg_labels/datasets.csv', encoding='utf-8', newline='') as f:
        datasets = {r['doc_id']: r for r in csv.DictReader(f)}

    # Logs include failed attempts and retries; keep the latest complete success.
    descriptions = {}
    for source in args.sources:
        with source.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('error') or not all(isinstance(row.get(k), str) and row[k].strip()
                                               for k in ('ufd', 'sfd')):
                    continue
                doc_id, model = row['id'], row['model']
                if doc_id not in datasets:
                    raise ValueError(f'Unknown dataset: {doc_id}')
                descriptions[doc_id, model] = {
                    'doc_id': doc_id, 'title': datasets[doc_id]['title'],
                    'model': model, 'ufd': row['ufd'], 'sfd': row['sfd'],
                }

    expected = {'claude-haiku-5-5', 'claude-sonnet-5-5'}
    if {model for _, model in descriptions} != expected:
        raise ValueError('Provide both Haiku 5.5 and Sonnet 5.5 generation logs.')
    for model in sorted(expected):
        missing = datasets.keys() - {doc_id for doc_id, m in descriptions if m == model}
        if missing:
            raise ValueError(f'{model}: missing complete UFD/SFD for {len(missing)} datasets')
    with args.out.open('w', encoding='utf-8') as f:
        for key in sorted(descriptions):
            f.write(json.dumps(descriptions[key], ensure_ascii=False) + '\n')
    print(f'Wrote {len(descriptions)} rows to {args.out}')


if __name__ == '__main__':
    main()
