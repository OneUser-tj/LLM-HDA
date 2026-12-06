#coding:utf8
"""Build the pair-level LLM score matrix (568 x 1329) from zero-shot predictions.

Reads llm_zeroshot_predictions.tsv (herb, disease, label, llm_score 0-10),
maps ids to model indices (herb: H_C first-appearance order; disease: P_D
col-1 first-appearance order), normalizes scores to 0-1, and fills unscored
pairs with the global mean of scored pairs.

Output: llm_score_matrix.txt (568 x 1329, dense)
"""
import os
import numpy as np

DATASET = 'src/dataset-evidence'
PRED = os.path.join(DATASET, 'llm_zeroshot_predictions.tsv')
OUT = os.path.join(DATASET, 'llm_score_matrix.txt')


def main():
    seen, h_order = set(), []
    for line in open(os.path.join(DATASET, 'H_C.txt'), encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            h_order.append(hid)
    seen, d_order = set(), []
    for line in open(os.path.join(DATASET, 'P_D.txt'), encoding='utf-8'):
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        did = parts[1].strip()
        if did.startswith('HBDIS') and did not in seen:
            seen.add(did)
            d_order.append(did)
    h_idx = {h: i for i, h in enumerate(h_order)}
    d_idx = {d: i for i, d in enumerate(d_order)}

    scores = {}
    with open(PRED, encoding='utf-8') as f:
        f.readline()
        for line in f:
            c = line.rstrip('\n').split('\t')
            if len(c) < 4:
                continue
            scores[(c[0].strip(), c[1].strip())] = float(c[3]) / 10.0

    fill = float(np.mean(list(scores.values())))
    mat = np.full((len(h_order), len(d_order)), fill, dtype=np.float32)
    n_hit = 0
    for (h, d), s in scores.items():
        if h in h_idx and d in d_idx:
            mat[h_idx[h], d_idx[d]] = s
            n_hit += 1

    np.savetxt(OUT, mat, fmt='%.4f')
    print('matrix: %s, scored pairs: %d (%.1f%%), fill=%.4f'
          % (mat.shape, n_hit, 100.0 * n_hit / mat.size, fill))
    print('score mean %.4f, nonzero(>0.01) %.1f%%'
          % (mat.mean(), 100.0 * (mat > 0.01).mean()))
    print('-> %s' % OUT)


if __name__ == '__main__':
    main()
