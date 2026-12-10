#coding:utf8
"""Fetch gene symbol / Entrez id for all targets in C_P.txt from HERB 2.0.

Target order follows C_P.txt column-2 first appearance (= model protein
index). Output feeds build_ppi.py for STRING ID mapping.

Resumable via target_ids_cache.json.
"""
import concurrent.futures as cf
import json
import os
import threading
import time
import urllib.request

API = 'http://47.92.70.12/chedi/api/'
CP = 'src/dataset-evidence/C_P.txt'
OUT = 'src/dataset-evidence/target_ids_raw.tsv'
CACHE = 'src/dataset-evidence/target_ids_cache.json'


def fetch(tid, retries=3):
    body = json.dumps({'func_name': 'detail_api', 'key_id': tid,
                       'label': 'Target', 'v': tid}).encode('utf-8')
    for attempt in range(retries):
        try:
            req = urllib.request.Request(API, data=body,
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            print('retry %d %s: %s' % (attempt + 1, tid, e))
            time.sleep(2 * (attempt + 1))
    return None


def cell_text(cell):
    if cell is None:
        return ''
    if isinstance(cell, dict):
        return str(cell.get('title', '')).strip()
    return str(cell).strip()


def main():
    seen, targets = set(), []
    for line in open(CP, encoding='utf-8'):
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        tid = parts[1].strip()
        if tid.startswith('HBTAR') and tid not in seen:
            seen.add(tid)
            targets.append(tid)
    print('targets: %d' % len(targets))

    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(open(CACHE, encoding='utf-8'))
    todo = [t for t in targets if t not in cache]
    print('cached: %d, to call: %d' % (len(cache), len(todo)))

    lock = threading.Lock()
    done = [0]

    def work(tid):
        d = fetch(tid)
        row = {'symbol': '', 'entrez': '', 'name': '', 'ensembl': ''}
        if d and isinstance(d.get('summary'), list) and len(d['summary']) >= 2:
            header, values = d['summary'][0], d['summary'][1]
            for h, v in zip(header, values):
                if h == 'Gene Symbol':
                    row['symbol'] = cell_text(v).upper()
                elif h == 'Entrez Gene':
                    row['entrez'] = cell_text(v)
                elif h == 'Protein Name':
                    row['name'] = cell_text(v).replace('\t', ' ')
                elif h == 'Ensembl':
                    row['ensembl'] = cell_text(v)
        with lock:
            done[0] += 1
            if done[0] % 500 == 0:
                print('called %d/%d' % (done[0], len(todo)))
            cache[tid] = row
            if len(cache) % 500 == 0:
                json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
        return tid

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, todo))
    json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False)

    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        f.write('target_id\tgene_symbol\tentrez_id\tprotein_name\tensembl\n')
        for tid in targets:
            r = cache.get(tid, {})
            f.write('%s\t%s\t%s\t%s\t%s\n' % (tid, r.get('symbol', ''), r.get('entrez', ''),
                                              r.get('name', ''), r.get('ensembl', '')))
    n_sym = sum(1 for t in targets if cache.get(t, {}).get('symbol'))
    n_ens = sum(1 for t in targets if cache.get(t, {}).get('ensembl'))
    print('with symbol: %d/%d, with ensembl: %d/%d' % (n_sym, len(targets), n_ens, len(targets)))
    print('-> %s' % OUT)


if __name__ == '__main__':
    main()
