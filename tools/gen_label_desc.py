#coding:utf8
"""Generate one-sentence TCM explanations for every attribute label via LLM.

Labels come from the vocab files (row order == incidence-matrix column
order, so downstream .npy rows align with matrix columns):
  herb_attr_incidence_vocab.txt   P:/M:/U:/T: prefixed (207)
  disease_attr_incidence_vocab.txt B:/J:/Z: prefixed (1185)

The prompt explains the TERM ONLY (no herb-disease pairs involved), so the
resulting text is leakage-safe by construction. Responses cached in
label_descs_cache.json; reruns are free.

Output: label_descs.json  {vocab_label: sentence}
Env: LLM_API_KEY (required), LLM_BASE_URL, LLM_MODEL
"""
import concurrent.futures as cf
import json
import os
import threading
import urllib.request

DATASET = 'src/dataset-evidence'
CACHE = os.path.join(DATASET, 'label_descs_cache.json')
OUT = os.path.join(DATASET, 'label_descs.json')

BASE_URL = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
KEY = os.environ.get('LLM_API_KEY', '')

PREFIX_HINT = {
    'P': 'a traditional Chinese medicine PROPERTY term (nature/qi or flavor/wei, e.g. warm, cold, bitter, sweet)',
    'M': 'a TCM MERIDIAN TROPISM term (the meridian/system a herb acts on, e.g. Liver, Lung meridian)',
    'U': 'a TCM MEDICINAL PART term (the plant part used, e.g. root, rhizome, seed)',
    'T': 'a TCM TOXICITY term (e.g. non-toxic, slightly toxic)',
    'B': 'a TCM DISEASE NAME term (traditional disease category, often with pinyin)',
    'J': 'a TCM PATHOGENESIS term (a disease mechanism pattern, e.g. qi deficiency, blood stasis, phlegm-heat)',
    'Z': 'a TCM ZANGFU organ term (a functional organ system, e.g. Liver, Spleen)',
}

PROMPT = """Explain this traditional Chinese medicine term in ONE concise English sentence, for use as input to a text embedding model.
Term: {term}
It is {hint}.
Start directly with the explanation, no preamble, no quotes."""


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
            with urllib.request.urlopen(req, timeout=60) as resp:
                d = json.loads(resp.read().decode('utf-8'))
            return d['choices'][0]['message']['content'].strip()
        except Exception as e:
            print('retry %d: %s' % (attempt + 1, e))
    return None


def main():
    if not KEY:
        raise SystemExit('LLM_API_KEY is not set')
    labels = []
    for vocab_name in ['herb_attr_incidence_vocab.txt', 'disease_attr_incidence_vocab.txt']:
        with open(os.path.join(DATASET, vocab_name), encoding='utf-8') as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) >= 2:
                    labels.append(parts[1].strip())
    labels = list(dict.fromkeys(labels))
    print('labels: %d' % len(labels))

    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(open(CACHE, encoding='utf-8'))
    todo = [l for l in labels if l not in cache]
    print('cached: %d, to call: %d' % (len(cache), len(todo)))

    lock = threading.Lock()
    done = [0]

    def work(lab):
        pfx, term = lab.split(':', 1)
        text = call_llm(PROMPT.format(term=term, hint=PREFIX_HINT.get(pfx, 'a TCM term')))
        with lock:
            done[0] += 1
            if done[0] % 100 == 0:
                print('called %d/%d' % (done[0], len(todo)))
            if text:
                cache[lab] = ' '.join(text.split())
                if len(cache) % 100 == 0:
                    json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False)
        return lab

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, todo))
    json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False)

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump({l: cache.get(l, '') for l in labels}, f, ensure_ascii=False, indent=0)
    n_ok = sum(1 for l in labels if cache.get(l))
    print('described: %d/%d' % (n_ok, len(labels)))
    print('-> %s' % OUT)


if __name__ == '__main__':
    main()
