#coding:utf8
"""Zero-shot LLM baseline for herb-disease association prediction.

Asks DeepSeek to rate, for each (herb, disease) test pair, the likelihood that
the herb is used for the disease (0-10). Computes AUROC/AUPRC on the SAME
cold-start test pairs our model is evaluated on (taken from the newest
results/cv fold files — all negseed-43 runs share identical test pairs).

Purpose: quantifies how much of the association knowledge the LLM already
holds (benchmark-contamination probe) and provides the "LLM-as-predictor"
baseline for the paper.

Output: prints per-fold and pooled metrics; cache llm_zeroshot_cache.json.
Env: LLM_API_KEY (required), LLM_BASE_URL, LLM_MODEL, SAMPLE_PER_FOLD (def 1000).
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import threading
import urllib.request

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

DATASET = 'src/dataset-evidence'
CV_DIR = 'results/cv'

BASE_URL = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
KEY = os.environ.get('LLM_API_KEY', '')
PER_FOLD = int(os.environ.get('SAMPLE_PER_FOLD', '1000'))

PROMPT_V1 = """In traditional Chinese medicine, is the herb "{herb}" used to treat or alleviate "{disease}"?
Rate the strength of this association from 0 to 10 (0 = no known relation, 5 = possible/indirect, 10 = well-established clinical use).
Output ONLY the integer."""

# v2: mirrors HERB 2.0's H-D association definition — evidence-based records
# (literature/clinical/experimental) OR statistical target-enrichment
# (ingredient targets vs disease targets, Fisher FDR<0.01), direction-agnostic.
PROMPT_V2 = """Evaluate the association between the traditional Chinese medicine herb "{herb}" and the disease "{disease}".
An association EXISTS if any of the following holds:
1. Literature, clinical trials, or experiments link this herb (or its ingredients) to this disease;
2. The herb's active ingredients act on targets or pathways related to this disease (target overlap/enrichment);
3. The herb is traditionally or clinically used for this disease in any way.
Note: association does NOT require proven treatment effect — any documented or mechanistic link counts.
Rate the strength of the association from 0 to 10 (0 = no known association, 5 = weak/indirect, 10 = strong documented association).
Output ONLY the integer."""

PROMPT_VERSION = os.environ.get('PROMPT_VERSION', 'v1')
PROMPT = PROMPT_V2 if PROMPT_VERSION == 'v2' else PROMPT_V1
_SUFFIX = '' if PROMPT_VERSION == 'v1' else '_' + PROMPT_VERSION
CACHE = os.path.join(DATASET, 'llm_zeroshot_cache%s.json' % _SUFFIX)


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


def parse_score(text):
    if not text:
        return None
    m = re.search(r'\d+', text)
    if not m:
        return None
    return min(max(int(m.group()), 0), 10)


def main():
    if not KEY:
        raise SystemExit('LLM_API_KEY is not set')

    # newest 5 fold files = one complete negseed-43 run's test pairs
    files = sorted(glob.glob(os.path.join(CV_DIR, '*.txt')), key=os.path.getmtime)[-5:]
    print('test files:', [os.path.basename(f) for f in files])

    # id -> names
    herbs = {}
    with open(os.path.join(DATASET, 'herb_summary_raw.tsv'), encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        for line in f:
            c = line.rstrip('\n').split('\t')
            if len(c) > 5:
                nm = ', '.join(x for x in [c[2], c[1], c[4]] if x and x != 'NA')
                herbs[c[0].strip()] = nm or c[0].strip()
    diseases = {}
    with open(os.path.join(DATASET, 'disease_classes_raw.tsv'), encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        i_id, i_nm = header.index('Disease ID'), header.index('Disease name')
        for line in f:
            c = line.rstrip('\n').split('\t')
            if len(c) > i_nm:
                diseases[c[i_id].strip()] = c[i_nm].strip() or c[i_id].strip()

    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(open(CACHE, encoding='utf-8'))

    rng = np.random.RandomState(42)
    all_y, all_s, fold_metrics = [], [], []
    pred_rows = []
    lock = threading.Lock()

    for fold, path in enumerate(files, 1):
        rows = [l.rstrip('\n').split(',') for l in open(path, encoding='utf-8')]
        pos = [r for r in rows if float(r[2]) == 1.0]
        neg = [r for r in rows if float(r[2]) == 0.0]
        take = min(PER_FOLD // 2, len(pos), len(neg))
        sel = [pos[i] for i in rng.choice(len(pos), take, replace=False)] + \
              [neg[i] for i in rng.choice(len(neg), take, replace=False)]

        def work(r):
            key = r[0] + '|' + r[1]
            if key in cache:
                return key, cache[key]
            prompt = PROMPT.format(herb=herbs.get(r[0], r[0]),
                                   disease=diseases.get(r[1], r[1]))
            s = parse_score(call_llm(prompt))
            with lock:
                if s is not None:
                    cache[key] = s
                    if len(cache) % 200 == 0:
                        json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
                        print('scored %d' % len(cache))
            return key, s

        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(work, sel))
        y = [float(r[2]) for r, (k, s) in zip(sel, results) if s is not None]
        s = [sc / 10.0 for r, (k, sc) in zip(sel, results) if sc is not None]
        pred_rows += [(r[0], r[1], r[2], sc) for r, (k, sc) in zip(sel, results)
                      if sc is not None]
        auc = roc_auc_score(y, s)
        auprc = average_precision_score(y, s)
        fold_metrics.append((fold, len(y), auc, auprc))
        all_y += y
        all_s += s
        json.dump(cache, open(CACHE, 'w', encoding='utf-8'))
        print('fold %d: n=%d AUROC=%.4f AUPRC=%.4f' % (fold, len(y), auc, auprc))

    print('=== POOLED: n=%d AUROC=%.4f AUPRC=%.4f ==='
          % (len(all_y), roc_auc_score(all_y, all_s), average_precision_score(all_y, all_s)))
    print('score distribution:', np.bincount([int(x * 10) for x in all_s], minlength=11).tolist())
    out_pred = os.path.join(DATASET, 'llm_zeroshot_predictions%s.tsv' % _SUFFIX)
    with open(out_pred, 'w', encoding='utf-8', newline='') as f:
        f.write('herb\tdisease\tlabel\tllm_score\n')
        for h, d, lb, sc in pred_rows:
            f.write('%s\t%s\t%s\t%s\n' % (h, d, lb, sc))
    print('-> %s (%d rows)' % (out_pred, len(pred_rows)))
    print('-> %s' % CACHE)


if __name__ == '__main__':
    main()
