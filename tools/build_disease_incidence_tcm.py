#coding:utf8
"""Build disease-attribute incidence from LLM TCM-native types (病名/病机/脏腑).

Labels: B:<TCM disease name>, J:<pathogenesis item> (';'-separated),
Z:<zangfu organ>. Rows follow P_D.txt col-1 first-appearance order.
Giant-edge fuse: labels covering >10% of diseases dropped.

Output overwrites disease_attr_incidence.txt (previous versions in git history).
"""
import os
import numpy as np

DATASET = 'src/dataset-evidence'
TSV = os.path.join(DATASET, 'disease_tcm_types.tsv')
OUT_MAT = os.path.join(DATASET, 'disease_attr_incidence.txt')
OUT_VOCAB = os.path.join(DATASET, 'disease_attr_incidence_vocab.txt')
CAP = 0.10


def main():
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
        f.readline()
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) < 4:
                continue
            did, name, patho, zangfu = cols[0].strip(), cols[1].strip(), cols[2].strip(), cols[3].strip()
            labels = set()
            if name:
                labels.add('B:' + name)
            for v in patho.split(';'):
                v = v.strip()
                if v:
                    labels.add('J:' + v)
            for v in zangfu.split(','):
                v = v.strip()
                if v:
                    labels.add('Z:' + v)
            by_id[did] = labels

    n = len(order)
    df = {}
    for did in order:
        for l in by_id.get(did, set()):
            df[l] = df.get(l, 0) + 1
    cap_n = int(CAP * n)
    dropped = sorted([l for l, c in df.items() if c > cap_n])
    vocab = sorted([l for l in df if df[l] <= cap_n])
    lidx = {l: i for i, l in enumerate(vocab)}

    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, did in enumerate(order):
        for l in by_id.get(did, set()):
            if l in lidx:
                mat[i, lidx[l]] = 1.0

    np.savetxt(OUT_MAT, mat, fmt='%g')
    with open(OUT_VOCAB, 'w', encoding='utf-8') as f:
        for i, l in enumerate(vocab):
            f.write('%d\t%s\n' % (i, l))

    per_d = mat.sum(axis=1)
    per_l = mat.sum(axis=0)
    print('diseases: %d, labels: %d (dropped %d giant edges >%d: %s)'
          % (n, len(vocab), len(dropped), cap_n, [d[:30] for d in dropped[:5]]))
    print('labels per disease: mean %.1f, min %d, max %d, zero %d'
          % (per_d.mean(), per_d.min(), per_d.max(), (per_d == 0).sum()))
    print('diseases per label: mean %.1f, min %d, max %d'
          % (per_l.mean(), per_l.min(), per_l.max()))
    print('-> %s\n-> %s' % (OUT_MAT, OUT_VOCAB))


if __name__ == '__main__':
    main()
