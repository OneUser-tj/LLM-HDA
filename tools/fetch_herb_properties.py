#coding:utf8
"""Fetch TCM property summaries for all herbs in H_D.txt from HERB 2.0.

Calls detail_api once per herb (serial, polite) and extracts the `summary`
row (Property / Meridian / Toxicity / names / cross-DB ids).

Herb order follows H_C.txt first-appearance order — this matches the herb
index order used by src/rating.py (HC[0].unique()), so row i of the output
corresponds to model herb index i.
"""
import json
import sys
import time
import urllib.request

API = 'http://47.92.70.12/chedi/api/'
HC = 'src/dataset-evidence/H_C.txt'
OUT = 'src/dataset-evidence/herb_summary_raw.tsv'

FIELDS = ['Herb ID', 'Herb pinyin name', 'Herb Chinese name', 'Herb alias name',
          'Herb English name', 'Herb Latin name', 'Property', 'Meridian',
          'Use part', 'Function', 'Indication', 'Toxicity',
          'TCMID', 'TCMSP', 'TCM-ID']


def fetch(herb_id, retries=3):
    body = json.dumps({'func_name': 'detail_api', 'key_id': herb_id,
                       'label': 'Herb', 'v': herb_id}).encode('utf-8')
    for attempt in range(retries):
        try:
            req = urllib.request.Request(API, data=body,
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            print('retry %d %s: %s' % (attempt + 1, herb_id, e))
            time.sleep(2 * (attempt + 1))
    return None


def cell_text(cell):
    if cell is None:
        return ''
    if isinstance(cell, dict):
        return str(cell.get('title', ''))
    return str(cell)


def main():
    seen = set()
    herbs = []
    for line in open(HC, encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            herbs.append(hid)
    print('total herbs: %d' % len(herbs))
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        f.write('\t'.join(FIELDS) + '\n')
        for n, hid in enumerate(herbs):
            d = fetch(hid)
            row = dict.fromkeys(FIELDS, '')
            if d and isinstance(d.get('summary'), list) and len(d['summary']) >= 2:
                header, values = d['summary'][0], d['summary'][1]
                for h, v in zip(header, values):
                    if h in row:
                        row[h] = cell_text(v).replace('\t', ' ').replace('\n', ' ')
            f.write('\t'.join(row[k] for k in FIELDS) + '\n')
            f.flush()
            if (n + 1) % 25 == 0:
                print('fetched %d/%d' % (n + 1, len(herbs)))
            time.sleep(0.4)
    print('done -> %s' % OUT)


if __name__ == '__main__':
    main()
