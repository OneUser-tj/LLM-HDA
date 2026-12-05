#coding:utf8
"""Build the SHARED TCM-concept space: one label set linking herbs AND diseases.

A single layer of atomic TCM concepts (pathogens / qi-blood-yin-yang / deficiency)
plus the twelve zangfu organs. Both sides map into it deterministically:

  herb side  : Property + Functions/Indications (keyword match) + Meridian (organs)
               from herb_texts_enriched.tsv (LLM-completed six fields)
  disease side: Pathogenesis (keyword match) + Zangfu (organs)
               from disease_tcm_types.tsv

The same node (e.g. C:Heat, O:Lung) therefore connects heat-clearing herbs to
heat-syndrome diseases — the 药性<->病机 alignment. No association labels used.

Outputs (same column space):
  herb_shared_incidence.txt   (568 x S)
  disease_shared_incidence.txt (1329 x S)
  shared_vocab.txt
"""
import os
import re
import numpy as np

DATASET = 'src/dataset-evidence'
HERB_TSV = os.path.join(DATASET, 'herb_texts_enriched.tsv')
DIS_TSV = os.path.join(DATASET, 'disease_tcm_types.tsv')
OUT_H = os.path.join(DATASET, 'herb_shared_incidence.txt')
OUT_D = os.path.join(DATASET, 'disease_shared_incidence.txt')
OUT_V = os.path.join(DATASET, 'shared_vocab.txt')

CONCEPTS = {
    'Wind': [r'\bwind\b'],
    'Cold': [r'\bcold\b'],
    'Heat': [r'\bheat\b', r'\bhot\b', r'\bfire\b', r'\bwarm\b', r'\bfebrile\b'],
    'Damp': [r'\bdamp'],
    'Dry': [r'\bdry', r'\bdryness\b'],
    'Phlegm': [r'\bphlegm'],
    'Stasis': [r'\bstasis\b', r'\bstagnant blood\b'],
    'Toxin': [r'\btoxin', r'\btoxic\b', r'\bpoison'],
    'Qi': [r'\bqi\b'],
    'Blood': [r'\bblood\b'],
    'Yin': [r'\byin\b'],
    'Yang': [r'\byang\b'],
    'Deficiency': [r'\bdeficien', r'\binsufficien', r'\bdeplet', r'\btonif'],
    'Essence': [r'\bessence\b', r'\bjing\b'],
}
ORGANS = ['Lung', 'Heart', 'Spleen', 'Stomach', 'Liver', 'Gallbladder',
          'Kidney', 'Bladder', 'Large Intestine', 'Small Intestine',
          'Pericardium', 'Triple Energizer']
CONCEPT_RE = {c: [re.compile(p, re.I) for p in pats] for c, pats in CONCEPTS.items()}
ORGAN_RE = {o: re.compile(r'\b' + re.escape(o) + r'\b', re.I) for o in ORGANS}
VOCAB = ['C:' + c for c in CONCEPTS] + ['O:' + o for o in ORGANS]
VIDX = {v: i for i, v in enumerate(VOCAB)}


def match_labels(text):
    labels = set()
    for c, res in CONCEPT_RE.items():
        if any(r.search(text) for r in res):
            labels.add('C:' + c)
    for o, r in ORGAN_RE.items():
        if r.search(text):
            labels.add('O:' + o)
    return labels


def herb_rows():
    seen, order = set(), []
    for line in open(os.path.join(DATASET, 'H_C.txt'), encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            order.append(hid)
    texts = {}
    with open(HERB_TSV, encoding='utf-8') as f:
        f.readline()
        for line in f:
            hid, text = line.rstrip('\n').split('\t', 1)
            texts[hid] = text
    return order, texts


def disease_rows():
    seen, order = set(), []
    for line in open(os.path.join(DATASET, 'P_D.txt'), encoding='utf-8'):
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        did = parts[1].strip()
        if did.startswith('HBDIS') and did not in seen:
            seen.add(did)
            order.append(did)
    rows = {}
    with open(DIS_TSV, encoding='utf-8') as f:
        f.readline()
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) < 4:
                continue
            rows[cols[0].strip()] = ' '.join(cols[1:4])
    return order, rows


def build(order, text_by_id):
    mat = np.zeros((len(order), len(VOCAB)), dtype=np.float32)
    for i, k in enumerate(order):
        for l in match_labels(text_by_id.get(k, '')):
            mat[i, VIDX[l]] = 1.0
    return mat


def main():
    h_order, h_texts = herb_rows()
    d_order, d_rows = disease_rows()
    H = build(h_order, h_texts)
    D = build(d_order, d_rows)

    # IDF down-weighting (soft fuse): a node covering most nodes on a side
    # (e.g. C:Deficiency touches 97% of herbs) gets log(N/deg) -> ~0 weight,
    # rare shared nodes keep high weight. Applied per side before saving.
    def idf(mat):
        deg = np.maximum((mat > 0).sum(axis=0), 1)
        w = np.log(mat.shape[0] / deg).astype(np.float32)
        return mat * w

    H, D = idf(H), idf(D)

    np.savetxt(OUT_H, H, fmt='%.6f')
    np.savetxt(OUT_D, D, fmt='%.6f')
    with open(OUT_V, 'w', encoding='utf-8') as f:
        for i, v in enumerate(VOCAB):
            f.write('%d\t%s\n' % (i, v))

    h_deg = (H > 0).sum(axis=0)
    d_deg = (D > 0).sum(axis=0)
    shared = int(((h_deg > 0) & (d_deg > 0)).sum())
    print('shared nodes: %d (herb-side touched %d, disease-side touched %d, BOTH %d)'
          % (len(VOCAB), int((h_deg > 0).sum()), int((d_deg > 0).sum()), shared))
    print('herb: labels/herb mean %.1f, zero %d; diseases/label max %d'
          % ((H > 0).sum(axis=1).mean(), int(((H > 0).sum(axis=1) == 0).sum()), int(h_deg.max())))
    print('disease: labels/disease mean %.1f, zero %d; diseases/label max %d'
          % ((D > 0).sum(axis=1).mean(), int(((D > 0).sum(axis=1) == 0).sum()), int(d_deg.max())))
    print('-> %s\n-> %s\n-> %s' % (OUT_H, OUT_D, OUT_V))


if __name__ == '__main__':
    main()
