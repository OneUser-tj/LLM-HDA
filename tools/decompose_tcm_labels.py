#coding:utf8
"""Restricted syndrome-element decomposition of TCM labels (closed vocab).

Frozen ontology (defined BEFORE cross-validation; no H-D pairs, no treatment
principles, no herb-disease text used anywhere):

- J (pathogenesis) labels: LLM picks elements ONLY from the closed list,
  with evidence substrings. No reasoning, no additions.
- Z (zangfu) labels: mapped directly to their organ element.
- B (TCM disease name) labels: not decomposable -> empty rows.

Outputs (all aligned to disease_attr_incidence_vocab.txt row order == the
column order of disease_attr_incidence.txt):
  element_vocab.txt              (element_id, name)
  tcm_label_to_element.csv       (raw_label_id, raw_label, element_id, evidence)
  disease_label_element.txt      [1185 x K] 0/1 (for -rand: row-permuted copy)

Env: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL. Cache: element_decomp_cache.json
"""
import concurrent.futures as cf
import csv
import json
import os
import threading
import urllib.request

DATASET = 'src/dataset-evidence'
CACHE = os.path.join(DATASET, 'element_decomp_cache.json')
VOCAB = os.path.join(DATASET, 'disease_attr_incidence_vocab.txt')
OUT_VOCAB = os.path.join(DATASET, 'element_vocab.txt')
OUT_CSV = os.path.join(DATASET, 'tcm_label_to_element.csv')
OUT_MAT = os.path.join(DATASET, 'disease_label_element.txt')
OUT_MAT_RAND = os.path.join(DATASET, 'disease_label_element_rand.txt')

BASE_URL = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
KEY = os.environ.get('LLM_API_KEY', '')

# ---- closed syndrome-element vocabulary (frozen) ----
ELEMENTS = [
    # location (病位)
    'exterior', 'interior', 'lung', 'spleen', 'liver', 'heart', 'kidney',
    'stomach', 'intestine', 'gallbladder', 'bladder', 'meridian', 'sanjiao',
    'chest', 'sinew-bone', 'skin', 'brain',
    # nature (病性)
    'wind', 'cold', 'summer-heat', 'dampness', 'dryness', 'heat', 'fire',
    'phlegm', 'fluid-retention', 'stasis', 'toxin', 'food-stagnation',
    'parasite', 'constraint',
    # qi/blood/fluid + deficiency/excess (气血津液虚实)
    'qi-deficiency', 'blood-deficiency', 'yin-deficiency', 'yang-deficiency',
    'fluid-deficiency', 'qi-stagnation', 'qi-counterflow', 'blood-stasis',
    'blood-heat', 'deficiency', 'excess',
]

# element hierarchy: child -> parent (is-a only, no treatment relations)
ELEM_CHILD_PARENT = {
    'qi-deficiency': 'deficiency', 'blood-deficiency': 'deficiency',
    'yin-deficiency': 'deficiency', 'yang-deficiency': 'deficiency',
    'blood-stasis': 'stasis',
}

PROMPT = """Decompose this traditional Chinese medicine pathogenesis term into its syndrome elements.
Term: "{term}"
Choose elements ONLY from this closed list (do not invent others):
{elements}

Rules:
- Select only elements the term explicitly supports (by its own wording).
- Do NOT add treatment methods, herbs, diseases, or external inferences.
- Return STRICT JSON: {{"elements": [...], "evidence": {{"element": "substring of the term"}}}}"""


def call_llm(prompt, retries=3):
    body = json.dumps({'model': MODEL,
                       'messages': [{'role': 'user', 'content': prompt}],
                       'temperature': 0.0}).encode('utf-8')
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BASE_URL.rstrip('/') + '/chat/completions', data=body,
                headers={'Content-Type': 'application/json',
                         'Authorization': 'Bearer ' + KEY})
            with urllib.request.urlopen(req, timeout=60) as resp:
                d = json.loads(resp.read().decode('utf-8'))
            return d['choices'][0]['message']['content'].strip()
        except Exception as e:
            print('retry %d: %s' % (attempt + 1, e))
    return None


def parse_elements(text):
    if not text:
        return []
    try:
        m = json.loads(text[text.index('{'):text.rindex('}') + 1])
        els = m.get('elements', [])
        return [e for e in els if e in ELEMENTS]
    except Exception:
        return []


def main():
    if not KEY:
        raise SystemExit('LLM_API_KEY is not set')
    rows = []
    with open(VOCAB, encoding='utf-8') as f:
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) >= 2:
                rows.append((int(p[0]), p[1].strip()))
    j_rows = [(i, l) for i, l in rows if l.startswith('J:')]
    print('labels: %d, J to decompose: %d' % (len(rows), len(j_rows)))

    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(open(CACHE, encoding='utf-8'))
    todo = [l for _, l in j_rows if l not in cache]
    print('cached: %d, to call: %d' % (len(cache), len(todo)))

    lock = threading.Lock()
    done = [0]

    def work(lab):
        text = call_llm(PROMPT.format(term=lab[2:], elements=', '.join(ELEMENTS)))
        with lock:
            done[0] += 1
            if done[0] % 100 == 0:
                print('called %d/%d' % (done[0], len(todo)))
            if text:
                cache[lab] = text
                if len(cache) % 100 == 0:
                    json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
        return lab

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, todo))
    json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False)

    eidx = {e: i for i, e in enumerate(ELEMENTS)}
    mat = []
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as fcsv:
        w = csv.writer(fcsv)
        w.writerow(['raw_label_id', 'raw_label', 'element_id', 'evidence'])
        for i, lab in rows:
            row = [0] * len(ELEMENTS)
            els = []
            if lab.startswith('J:'):
                els = parse_elements(cache.get(lab, ''))
            elif lab.startswith('Z:'):
                organ = lab[2:].strip().lower()
                if organ in eidx:
                    els = [organ]
            for e in els:
                row[eidx[e]] = 1
                w.writerow([i, lab, 'E_%s' % e, e])
            mat.append(row)
    import numpy as np
    M = np.array(mat, dtype=np.float32)
    np.savetxt(OUT_MAT, M, fmt='%g')
    rng = np.random.RandomState(7)
    perm = rng.permutation(M.shape[0])
    np.savetxt(OUT_MAT_RAND, M[perm], fmt='%g')

    with open(OUT_VOCAB, 'w', encoding='utf-8') as f:
        for i, e in enumerate(ELEMENTS):
            f.write('%d\tE_%s\t%s\n' % (i, e, e))
    covered = int((M.sum(axis=1) > 0).sum())
    print('labels with elements: %d/%d, elements used: %d/%d' %
          (covered, M.shape[0], int((M.sum(axis=0) > 0).sum()), len(ELEMENTS)))
    print('-> %s\n-> %s\n-> %s\n-> %s' % (OUT_VOCAB, OUT_CSV, OUT_MAT, OUT_MAT_RAND))


if __name__ == '__main__':
    main()
