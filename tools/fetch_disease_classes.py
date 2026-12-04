#coding:utf8
"""Fetch disease classification fields for all diseases in P_D.txt from HERB 2.0.

Calls detail_api(label=Disease) once per disease (serial, polite, resumable)
and extracts the summary row's curated taxonomy fields:
  Disease name / alias, MeSH disease class, HPO disease class,
  DO disease class, UMLS disease type.

Disease order follows P_D.txt column-1 first-appearance order — this matches
the disease index order used by src/rating.py (PD[1].unique()), so row i of
the output corresponds to model disease index i.
"""
import json
import os
import time
import urllib.request

API = 'http://47.92.70.12/chedi/api/'
PD = 'src/dataset-evidence/P_D.txt'
OUT = 'src/dataset-evidence/disease_classes_raw.tsv'

FIELDS = ['Disease ID', 'Disease name', 'Disease alias', 'MeSH disease class',
          'HPO disease class', 'DO disease class', 'UMLS disease type']


def fetch(disease_id, retries=3):
    body = json.dumps({'func_name': 'detail_api', 'key_id': disease_id,
                       'label': 'Disease', 'v': disease_id}).encode('utf-8')
    for attempt in range(retries):
        try:
            req = urllib.request.Request(API, data=body,
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            print('retry %d %s: %s' % (attempt + 1, disease_id, e))
            time.sleep(2 * (attempt + 1))
    return None


def cell_text(cell):
    if cell is None:
        return ''
    if isinstance(cell, dict):
        return str(cell.get('title', ''))
    return str(cell)


def main():
    seen, diseases = set(), []
    for line in open(PD, encoding='utf-8'):
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        did = parts[1].strip()
        if did.startswith('HBDIS') and did not in seen:
            seen.add(did)
            diseases.append(did)
    print('total diseases: %d' % len(diseases))

    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            f.readline()
            for line in f:
                done.add(line.split('\t')[0].strip())
    mode = 'a' if done else 'w'
    print('already fetched: %d, mode: %s' % (len(done), mode))

    import threading
    import concurrent.futures as cf
    lock = threading.Lock()
    todo = [d for d in diseases if d not in done]
    print('to fetch: %d' % len(todo))

    with open(OUT, mode, encoding='utf-8', newline='') as f:
        if mode == 'w':
            f.write('\t'.join(FIELDS) + '\n')
        counter = [0]

        def work(did):
            d = fetch(did)
            row = dict.fromkeys(FIELDS, '')
            row['Disease ID'] = did
            if d and isinstance(d.get('summary'), list) and len(d['summary']) >= 2:
                header, values = d['summary'][0], d['summary'][1]
                for h, v in zip(header, values):
                    if h in row:
                        row[h] = cell_text(v).replace('\t', ' ').replace('\n', ' ')
            with lock:
                f.write('\t'.join(row[k] for k in FIELDS) + '\n')
                f.flush()
                counter[0] += 1
                if counter[0] % 100 == 0:
                    print('progress %d/%d' % (counter[0], len(todo)))
            time.sleep(0.1)

        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(work, todo))
    print('done -> %s' % OUT)


if __name__ == '__main__':
    main()
