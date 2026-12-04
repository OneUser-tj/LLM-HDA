#coding:utf8
"""Build disease-attribute incidence matrix for the disease-side channel.

Parses MeSH disease class + HPO disease class from disease_classes_raw.tsv
(HERB 2.0 curated taxonomies) into a 0/1 incidence matrix:
rows = diseases (P_D.txt column-1 first-appearance order = model disease
index), columns = class labels (prefixed "Me:" / "H:").

Output: disease_attr_incidence.txt (1329 x L), disease_attr_incidence_vocab.txt
"""
import os
import numpy as np

DATASET = 'src/dataset-evidence'
TSV = os.path.join(DATASET, 'disease_classes_raw.tsv')
OUT_MAT = os.path.join(DATASET, 'disease_attr_incidence.txt')
OUT_VOCAB = os.path.join(DATASET, 'disease_attr_incidence_vocab.txt')

FIELDS = {'MeSH disease class': 'Me', 'HPO disease class': 'H'}


def main():
    # model disease order = P_D.txt column-1 first appearance
    seen, order = set(), []
    for line in open(os.path.join(DATASET, 'P_D.txt'), encoding='utf-8'):
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        did = parts[1].strip()
        if did.startswith('HBDIS') and did not in seen:
            seen.add(did)
            order.append(did)

    by_id = {}
    with open(TSV, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        idx = {k: header.index(k) for k in FIELDS}
        id_i = header.index('Disease ID')
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) < len(header):
                cols += [''] * (len(header) - len(cols))
            labels = set()
            for field, prefix in FIELDS.items():
                for v in cols[idx[field]].split(';'):
                    v = v.strip()
                    if v and v.upper() != 'NA':
                        labels.add('%s:%s' % (prefix, v))
            by_id[cols[id_i].strip()] = labels

    rows = [(did, by_id.get(did, set())) for did in order]

    vocab = sorted({l for _, ls in rows for l in ls})
    lidx = {l: i for i, l in enumerate(vocab)}
    mat = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    for i, (_, labels) in enumerate(rows):
        for l in labels:
            mat[i, lidx[l]] = 1.0

    np.savetxt(OUT_MAT, mat, fmt='%g')
    with open(OUT_VOCAB, 'w', encoding='utf-8') as f:
        for i, l in enumerate(vocab):
            f.write('%d\t%s\n' % (i, l))

    per_d = mat.sum(axis=1)
    per_l = mat.sum(axis=0)
    print('diseases: %d, labels: %d' % (len(rows), len(vocab)))
    print('labels per disease: mean %.1f, min %d, max %d, zero %d'
          % (per_d.mean(), per_d.min(), per_d.max(), (per_d == 0).sum()))
    print('diseases per label: mean %.1f, min %d, max %d'
          % (per_l.mean(), per_l.min(), per_l.max()))
    print('-> %s\n-> %s' % (OUT_MAT, OUT_VOCAB))


if __name__ == '__main__':
    main()
