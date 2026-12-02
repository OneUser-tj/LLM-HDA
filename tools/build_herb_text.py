#coding:utf8
"""Compose one text description per herb from herb_summary_raw.tsv.

Output rows follow H_C.txt first-appearance order (model herb index order),
matching herb_attribute_multihot.txt / fetch_herb_properties.py.

Each text concatenates the available HERB summary fields with labels; NA/empty
fields are skipped. CamelCase boundaries inside crawled Function/Indication
strings (e.g. "fleshHemoptysis") are split with a space — HERB's data has
concatenated sentences with lost separators.
"""
import os
import re

DATASET = 'src/dataset-evidence'
HC = os.path.join(DATASET, 'H_C.txt')
TSV = os.path.join(DATASET, 'herb_summary_raw.tsv')
OUT = os.path.join(DATASET, 'herb_texts.tsv')

FIELD_LABELS = [
    ('Property', 'Property'),
    ('Meridian', 'Meridian'),
    ('Use part', 'Medicinal part'),
    ('Function', 'Functions'),
    ('Indication', 'Indications'),
    ('Toxicity', 'Toxicity'),
]


def clean(s):
    if s is None:
        return ''
    s = s.strip()
    if s == '' or s.upper() == 'NA':
        return ''
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)  # lost separators: "fleshHemoptysis"
    return re.sub(r'\s+', ' ', s)


def main():
    seen, herbs = set(), []
    for line in open(HC, encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            herbs.append(hid)

    rows = {}
    with open(TSV, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        idx = {name: header.index(name) for name in
               ['Herb pinyin name', 'Herb Chinese name', 'Herb English name'] + [k for k, _ in FIELD_LABELS]}
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) < len(header):
                cols += [''] * (len(header) - len(cols))
            hid = cols[0].strip()
            name_parts = [clean(cols[idx[k]]) for k in
                          ['Herb Chinese name', 'Herb pinyin name', 'Herb English name']]
            name = ' '.join(p for p in name_parts if p)
            segs = ['%s: %s.' % (label, clean(cols[idx[key]]))
                    for key, label in FIELD_LABELS if clean(cols[idx[key]])]
            text = (name + ': ' if name else '') + ' '.join(segs)
            rows[hid] = text

    n_empty = 0
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        f.write('Herb ID\ttext\n')
        for hid in herbs:
            text = rows.get(hid, '')
            if not text:
                n_empty += 1
            f.write('%s\t%s\n' % (hid, text))

    lens = [len(rows.get(h, '')) for h in herbs]
    print('herbs: %d, empty text: %d' % (len(herbs), n_empty))
    print('text length chars: mean %d, min %d, max %d'
          % (sum(lens) / len(lens), min(lens), max(lens)))
    print('-> %s' % OUT)


if __name__ == '__main__':
    main()
