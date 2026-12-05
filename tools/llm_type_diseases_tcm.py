#coding:utf8
"""Assign TCM-native labels (disease name / pathogenesis / zangfu) to diseases.

Rationale: Western taxonomies (MeSH/HPO, LLM three-level) carry no signal for
herb-disease prediction (tested: coarse -0.011, fine ~0.000). TCM's own
understanding of disease (病名/病机/脏腑) is the semantic space in which TCM
prescribing actually operates (药性 ↔ 病机), so a disease channel built from
these labels mirrors the successful herb attribute channel.

Fields per disease:
  TCM disease name (病名): reusable TCM disease category, e.g. "Wheezing (Xiao Chuan)"
  Pathogenesis (病机): 1-3 standard pathomechanism phrases, ';'-separated
  Zangfu (脏腑): 1-3 involved organs from the twelve zangfu

Input : disease_classes_raw.tsv (names/aliases for grounding)
Output: disease_tcm_types.tsv; cache disease_llm_tcm_cache.json (resumable)
Env: LLM_API_KEY (required), LLM_BASE_URL, LLM_MODEL, LIMIT (smoke test)
"""
import concurrent.futures as cf
import json
import os
import re
import threading
import urllib.request

DATASET = 'src/dataset-evidence'
TSV = os.path.join(DATASET, 'disease_classes_raw.tsv')
OUT = os.path.join(DATASET, 'disease_tcm_types.tsv')
CACHE = os.path.join(DATASET, 'disease_llm_tcm_cache.json')

BASE_URL = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
KEY = os.environ.get('LLM_API_KEY', '')
LIMIT = int(os.environ.get('LIMIT', '0'))

PROMPT = """You are an expert clinician of traditional Chinese medicine (TCM).
For the disease below, give its TCM clinical understanding in exactly three lines:
TCM disease name: <the standard TCM disease category in English with pinyin, e.g. "Wheezing (Xiao Chuan)", "Wasting-thirst (Xiao Ke)", "Bi impediment (Bi Zheng)", "Stomach pain (Wei Tong)", "Edema (Shui Zhong)">
Pathogenesis: <1-3 core TCM pathomechanisms as short standard phrases separated by ';', e.g. "Phlegm-heat obstructing lung; Lung qi deficiency", "Liver qi stagnation; Blood stasis", "Wind-cold invading the exterior">
Zangfu: <1-3 primarily involved organs, comma-separated, from: Lung, Heart, Spleen, Stomach, Liver, Gallbladder, Kidney, Bladder, Large Intestine, Small Intestine, Pericardium, Triple Energizer>

Rules:
- Use standard, reusable TCM terminology (the kind found in TCM textbooks); do NOT invent per-disease phrases.
- Base the answer on the disease's typical clinical presentation.
- No Western pathology terms, no drug names, no explanations.

Disease: {name}
Aliases: {alias}"""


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
        m = re.match(r'\s*(TCM disease name|Pathogenesis|Zangfu)\s*[:：]\s*(.+?)\s*$', line)
        if m:
            out[m.group(1)] = m.group(2).strip().rstrip('.')
    return out


def main():
    if not KEY:
        raise SystemExit('LLM_API_KEY is not set')

    rows, order = {}, []
    with open(TSV, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        idx = {k: header.index(k) for k in ['Disease ID', 'Disease name', 'Disease alias']}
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
                               alias=cols[idx['Disease alias']] or '(none)')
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
        f.write('Disease ID\tTCM disease name\tPathogenesis\tZangfu\n')
        for did in order:
            p = cache.get(did, {})
            if p.get('TCM disease name'):
                n_ok += 1
            f.write('%s\t%s\t%s\t%s\n' % (did, p.get('TCM disease name', ''),
                                          p.get('Pathogenesis', ''),
                                          p.get('Zangfu', '')))
    names = {p.get('TCM disease name') for p in cache.values() if p.get('TCM disease name')}
    print('typed: %d/%d, distinct TCM disease names: %d' % (n_ok, len(order), len(names)))
    print('-> %s\n-> %s' % (OUT, CACHE))


if __name__ == '__main__':
    main()
