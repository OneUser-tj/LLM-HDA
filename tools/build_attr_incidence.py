#coding:utf8
"""Build herb-attribute incidence matrix for the attribute hypergraph channel.

Parses the four categorical fields (Property / Meridian / Medicinal part /
Toxicity) from herb_texts_enriched.tsv (LLM-completed) into a 0/1 incidence
matrix: rows = herbs (H_C order = model herb index), columns = attribute
labels (field-prefixed, e.g. "P:Bitter", "M:Lung", "U:Tuber", "T:Non-toxic").

Unlike the kNN similarity graph, this matrix is the channel structure itself:
each attribute label forms a hyperedge over the herbs carrying it. No
similarity computation involved.

Output: herb_attr_incidence.txt (568 x L), herb_attr_incidence_vocab.txt
"""
import os
import re
import numpy as np

DATASET = 'src/dataset-evidence'
TEXTS = os.path.join(DATASET, 'herb_texts_enriched.tsv')
OUT_MAT = os.path.join(DATASET, 'herb_attr_incidence.txt')
OUT_VOCAB = os.path.join(DATASET, 'herb_attr_incidence_vocab.txt')

FIELD_PREFIX = {'Property': 'P', 'Meridian': 'M',
                'Medicinal part': 'U', 'Toxicity': 'T'}
LINE_RE = re.compile(r'(Property|Meridian|Medicinal part|Toxicity):\s*([^.]*)')


def main():
    rows = {}
    with open(TEXTS, encoding='utf-8') as f:
        f.readline()
        for line in f:
            hid, text = line.rstrip('\n').split('\t', 1)
            labels = set()
            for field, value in LINE_RE.findall(text):
                for v in value.split(';'):
                    v = v.strip()
                    if v and v.lower() != 'unknown':
                        labels.add('%s:%s' % (FIELD_PREFIX[field], v))
            rows[hid] = labels

    herbs = list(rows.keys())
    vocab = sorted({l for ls in rows.values() for l in ls})
    lidx = {l: i for i, l in enumerate(vocab)}

    mat = np.zeros((len(herbs), len(vocab)), dtype=np.float32)
    for i, hid in enumerate(herbs):
        for l in rows[hid]:
            mat[i, lidx[l]] = 1.0

    np.savetxt(OUT_MAT, mat, fmt='%g')
    with open(OUT_VOCAB, 'w', encoding='utf-8') as f:
        for i, l in enumerate(vocab):
            f.write('%d\t%s\n' % (i, l))

    per_herb = mat.sum(axis=1)
    per_label = mat.sum(axis=0)
    print('herbs: %d, labels: %d' % (len(herbs), len(vocab)))
    print('labels per herb: mean %.1f, min %d, max %d, zero %d'
          % (per_herb.mean(), per_herb.min(), per_herb.max(), (per_herb == 0).sum()))
    print('herbs per label: mean %.1f, min %d, max %d'
          % (per_label.mean(), per_label.min(), per_label.max()))
    print('-> %s\n-> %s' % (OUT_MAT, OUT_VOCAB))


if __name__ == '__main__':
    main()
