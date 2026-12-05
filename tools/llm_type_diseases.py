#coding:utf8
"""Assign fine-grained three-level taxonomy labels to diseases via an LLM.

Motivation: the curated MeSH/HPO classes are too coarse for the disease-side
hypergraph channel (48 labels, mean 61 diseases/label, max 331). This script
asks an LLM for finer, reusable labels per disease:

  System   (broad organ system, controlled vocabulary)
  Category (reusable disease-group name, 2-4 words — the mid-granularity
            workhorse meant to yield ~300-500 distinct labels)
  Nature   (pathology type, small controlled vocabulary)

Input : disease_classes_raw.tsv (for names/aliases/MeSH/HPO grounding)
Output: disease_types_llm.tsv (Disease ID / System / Category / Nature)
Cache : disease_llm_types_cache.json (resumable)

Env vars: LLM_API_KEY (required), LLM_BASE_URL, LLM_MODEL.
Set LIMIT=N to type only the first N uncached diseases (smoke test).
"""
import concurrent.futures as cf
import json
import os
import re
import threading
import urllib.request

DATASET = 'src/dataset-evidence'
TSV = os.path.join(DATASET, 'disease_classes_raw.tsv')
OUT = os.path.join(DATASET, 'disease_types_llm.tsv')
CACHE = os.path.join(DATASET, 'disease_llm_types_cache.json')

BASE_URL = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
KEY = os.environ.get('LLM_API_KEY', '')
LIMIT = int(os.environ.get('LIMIT', '0'))

PROMPT = """You are a medical taxonomy expert. Assign the disease below to a fine-grained three-level taxonomy, for building a disease-similarity graph in a machine-learning model.
Output EXACTLY three lines, nothing else:
System: <exactly one of: Respiratory, Cardiovascular, Digestive, Nervous, Immune, Endocrine, Metabolic, Musculoskeletal, Skin, Urogenital, Reproductive, Hematologic, Infectious, Neoplastic, Psychiatric, Ophthalmic, Otorhinolaryngologic, Oral, Developmental, Other>
Category: <a REUSABLE disease-group name of 2-4 words — specific enough that only genuinely similar diseases share it, e.g. "Chronic airway disease", "Viral hepatitis", "Inflammatory arthritis", "Breast cancer", "Mood disorders", "Chronic kidney disease">
Nature: <1-3 comma-separated pathology types from: Inflammatory, Autoimmune, Neoplastic, Infectious, Degenerative, Metabolic, Genetic, Vascular, Traumatic, Toxic, Functional, Congenital>

Rules:
- REUSE common category names across similar diseases; never invent a unique category for a single disease.
- English only; no drug names; no explanations.
- If unsure, pick the closest broader category instead of "Unknown".

Disease: {name}
Aliases: {alias}
MeSH class: {mesh}
HPO class: {hpo}"""


def call_llm(prompt, retries=3):
    body = json.dumps({'model': MODEL,
                       'messages': [{'role': 'user', 'content': prompt}],
                       'temperature': 0.2}).encode('utf-8')
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BASE_URL.rstrip('/') + '/chat/completions', data=body,
                headers={'Content-Type': 'application/json',
                         'Authorization': 'Bearer ' + KEY})
            with urllib.request.urlopen(req, timeout=90) as resp:
                d = json.loads(resp.read().decode('utf-8'))
            return d['choices'][0]['message']['content'].strip()
        except Exception as e:
            print('retry %d: %s' % (attempt + 1, e))
    return None


def parse(text):
    out = {}
    for line in text.split('\n'):
        m = re.match(r'\s*(System|Category|Nature)\s*[:：]\s*(.+?)\s*$', line)
        if m:
            out[m.group(1)] = m.group(2).strip().rstrip('.')
    return out


def main():
    if not KEY:
        raise SystemExit('LLM_API_KEY is not set')

    rows = {}
    order = []
    with open(TSV, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        idx = {k: header.index(k) for k in
               ['Disease ID', 'Disease name', 'Disease alias',
                'MeSH disease class', 'HPO disease class']}
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) < len(header):
                cols += [''] * (len(header) - len(cols))
            did = cols[idx['Disease ID']].strip()
            rows[did] = cols
            order.append(did)

    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(open(CACHE, encoding='utf-8'))
    todo = [d for d in order if d not in cache]
    if LIMIT:
        todo = todo[:LIMIT]
    print('diseases: %d, cached: %d, to call: %d' % (len(order), len(cache), len(todo)))

    lock = threading.Lock()
    done = [0]

    def work(did):
        cols = rows[did]
        prompt = PROMPT.format(name=cols[idx['Disease name']] or did,
                               alias=cols[idx['Disease alias']] or '(none)',
                               mesh=cols[idx['MeSH disease class']] or '(none)',
                               hpo=cols[idx['HPO disease class']] or '(none)')
        text = call_llm(prompt)
        parsed = parse(text) if text else {}
        with lock:
            done[0] += 1
            if done[0] % 100 == 0:
                print('called %d/%d' % (done[0], len(todo)))
            if parsed:
                cache[did] = parsed
                if len(cache) % 100 == 0:
                    json.dump(cache, open(CACHE, 'w', encoding='utf-8'),
                              ensure_ascii=False)
        return did

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, todo))
    json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False)

    n_ok = 0
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        f.write('Disease ID\tSystem\tCategory\tNature\n')
        for did in order:
            p = cache.get(did, {})
            if p.get('Category'):
                n_ok += 1
            f.write('%s\t%s\t%s\t%s\n' % (did, p.get('System', ''),
                                          p.get('Category', ''),
                                          p.get('Nature', '')))
    cats = {p.get('Category') for p in cache.values() if p.get('Category')}
    print('typed: %d/%d, distinct categories: %d' % (n_ok, len(order), len(cats)))
    print('-> %s\n-> %s' % (OUT, CACHE))


if __name__ == '__main__':
    main()
