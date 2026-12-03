#coding:utf8
"""Complete missing HERB 2.0 attribute fields with a generative LLM.

Structured completion (v2): the LLM returns the six attribute fields in the
same concise database style; values already present in HERB 2.0 are kept
verbatim and only fields marked (missing) are filled from the LLM's TCM
knowledge. No free-form prose, no chemical constituents, no modern
pharmacology — the output text has the same labeled-field shape as
herb_texts.tsv (V2), differing only in that missing fields are filled.

Output is in ENGLISH because the downstream encoder is bge-small-en.

Env vars:
  LLM_API_KEY   (required)
  LLM_BASE_URL  (default: DashScope OpenAI-compatible endpoint)
  LLM_MODEL     (default: qwen-plus)

Raw LLM responses are cached in herb_llm_cache_fields.json (committed for
reproducibility; reruns only call the API for missing ids). Per-herb lists of
LLM-filled fields go to herb_llm_filled.json for audit. Output rows follow
H_C.txt first-appearance order, same as herb_texts.tsv.
"""
import concurrent.futures as cf
import json
import os
import re
import urllib.request

DATASET = 'src/dataset-evidence'
HC = os.path.join(DATASET, 'H_C.txt')
TSV = os.path.join(DATASET, 'herb_summary_raw.tsv')
OUT = os.path.join(DATASET, 'herb_texts_enriched.tsv')
CACHE = os.path.join(DATASET, 'herb_llm_cache_fields.json')
FILLED = os.path.join(DATASET, 'herb_llm_filled.json')

BASE_URL = os.environ.get('LLM_BASE_URL',
                          'https://dashscope.aliyuncs.com/compatible-mode/v1')
MODEL = os.environ.get('LLM_MODEL', 'qwen-plus')
KEY = os.environ.get('LLM_API_KEY', '')

NAME_FIELDS = ['Herb Chinese name', 'Herb pinyin name', 'Herb English name',
               'Herb Latin name']

# prompt label -> herb_summary_raw.tsv column
LABELS = {'Property': 'Property', 'Meridian': 'Meridian',
          'Medicinal part': 'Use part', 'Functions': 'Function',
          'Indications': 'Indication', 'Toxicity': 'Toxicity'}

PROMPT = """You are a traditional Chinese medicine (TCM) expert. Complete the six attribute fields of the medicinal herb below, in the SAME concise database style as the given HERB 2.0 values.
Output EXACTLY six lines in this format, no other text:
Property: <nature and flavor, e.g. "Bitter; Sweet; Slightly Cold">
Meridian: <e.g. "Lung; Liver; Stomach">
Medicinal part: <e.g. "Root"; "Tuber"; "Whole herb">
Functions: <TCM functions as short phrases, e.g. "Tonifies qi; Strengthens spleen">
Indications: <TCM clinical indications as short phrases>
Toxicity: <e.g. "Non-toxic"; "Slightly toxic"; "Unknown">

Rules:
- Repeat the provided HERB 2.0 values verbatim; only genuinely fill fields marked (missing).
- For missing fields use only well-established TCM knowledge and stay in TCM terminology: NO chemical constituents, NO modern pharmacology, NO dosage or safety advice.
- If a field is genuinely unknowable for this herb, write "Unknown".

Herb: {names}
HERB 2.0 fields:
{fields}"""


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


def clean(s):
    s = (s or '').strip()
    return '' if s.upper() == 'NA' else s


def parse_fields(text):
    out = {}
    for line in text.split('\n'):
        m = re.match(r'\s*([A-Za-z ]+?)\s*[:：]\s*(.+?)\s*$', line)
        if m and m.group(1) in LABELS:
            out[m.group(1)] = m.group(2).strip().rstrip('.')
    return out


def main():
    if not KEY:
        raise SystemExit('LLM_API_KEY is not set')

    seen, herbs = set(), []
    for line in open(HC, encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            herbs.append(hid)

    info = {}
    with open(TSV, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        idx = {k: header.index(k) for k in NAME_FIELDS + list(LABELS.values())}
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) < len(header):
                cols += [''] * (len(header) - len(cols))
            info[cols[0].strip()] = cols

    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(open(CACHE, encoding='utf-8'))

    def build_prompt(hid):
        cols = info.get(hid, [''] * 20)
        names = ', '.join(p for p in (clean(cols[idx[k]]) for k in NAME_FIELDS) if p)
        fields = '\n'.join('%s: %s' % (label, clean(cols[idx[col]]) or '(missing)')
                           for label, col in LABELS.items())
        return PROMPT.format(names=names or hid, fields=fields)

    todo = [h for h in herbs if h not in cache]
    print('herbs: %d, cached: %d, to call: %d' % (len(herbs), len(cache), len(todo)))

    done = [0]
    def work(hid):
        text = call_llm(build_prompt(hid))
        done[0] += 1
        if done[0] % 25 == 0:
            print('called %d/%d' % (done[0], len(todo)))
        return hid, text

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for hid, text in ex.map(work, todo):
            if text:
                cache[hid] = text
                if len(cache) % 25 == 0:
                    json.dump(cache, open(CACHE, 'w', encoding='utf-8'),
                              ensure_ascii=False, indent=0)
    json.dump(cache, open(CACHE, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)

    filled_map, n_empty = {}, 0
    with open(OUT, 'w', encoding='utf-8', newline='') as f:
        f.write('Herb ID\ttext\n')
        for hid in herbs:
            cols = info.get(hid, [''] * 20)
            llm = parse_fields(cache.get(hid, ''))
            segs, filled = [], []
            for label, col in LABELS.items():
                orig = clean(cols[idx[col]])
                if orig:
                    segs.append('%s: %s.' % (label, orig))
                else:
                    v = llm.get(label, '')
                    if v and v.lower() != 'unknown':
                        segs.append('%s: %s.' % (label, v))
                        filled.append(label)
            if filled:
                filled_map[hid] = filled
            text = ' '.join(segs)
            if not text:
                n_empty += 1
            f.write('%s\t%s\n' % (hid, text))
    json.dump(filled_map, open(FILLED, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=0)
    n_filled = sum(len(v) for v in filled_map.values())
    print('herbs with LLM-filled fields: %d, fields filled: %d'
          % (len(filled_map), n_filled))
    print('still empty texts: %d' % n_empty)
    print('-> %s\n-> %s\n-> %s' % (OUT, CACHE, FILLED))


if __name__ == '__main__':
    main()
