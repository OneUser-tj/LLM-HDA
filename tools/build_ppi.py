#coding:utf8
"""Build sparse symmetric-normalized PPI adjacency for the 10,933 HERB targets.

Source: STRING v12.0 human (9606), physical links, combined_score >= 700
(confidence threshold, fixed). Protein order = C_P.txt col-2 first
appearance (= model protein index). Targets map to STRING via gene symbol
(aliases table); unmapped targets keep only a self-loop.

Outputs (npz with row/col/data/shape, CSR-compatible COO):
  ppi_human_string_700.npz        real PPI
  ppi_human_string_700_rand.npz   degree-preserving node-permuted control
"""
import gzip
import os
import numpy as np

DATASET = 'src/dataset-evidence'
ALIASES = os.path.join(DATASET, '9606.protein.aliases.v12.0.txt.gz')
LINKS = os.path.join(DATASET, '9606.protein.physical.links.v12.0.txt.gz')
TARGETS = os.path.join(DATASET, 'target_ids_raw.tsv')
OUT_REAL = os.path.join(DATASET, 'ppi_human_string_700.npz')
OUT_RAND = os.path.join(DATASET, 'ppi_human_string_700_rand.npz')
SCORE_MIN = 700


def main():
    # protein order
    seen, order = set(), []
    for line in open(os.path.join(DATASET, 'C_P.txt'), encoding='utf-8'):
        p = line.split('\t')
        if len(p) < 2:
            continue
        tid = p[1].strip()
        if tid.startswith('HBTAR') and tid not in seen:
            seen.add(tid)
            order.append(tid)
    tid2idx = {t: i for i, t in enumerate(order)}
    n = len(order)

    # target -> symbol / ensembl
    sym, ens = {}, {}
    for line in open(TARGETS, encoding='utf-8'):
        c = line.rstrip('\n').split('\t')
        if len(c) >= 5 and c[0].strip() in tid2idx:
            i = tid2idx[c[0].strip()]
            if c[1].strip():
                sym[i] = c[1].strip().upper()
            if c[4].strip():
                ens[i] = c[4].strip().upper()

    # alias -> string id (gene symbols / entrez)
    alias2sid = {}
    with gzip.open(ALIASES, 'rt', encoding='utf-8', errors='ignore') as f:
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) < 2:
                continue
            a = p[1].strip().upper()
            if a and a not in alias2sid:
                alias2sid[a] = p[0].strip()

    idx2sid = {}
    for i in range(n):
        for key in (ens.get(i, ''), sym.get(i, '')):
            if key and key in alias2sid:
                idx2sid[i] = alias2sid[key]
                break
    mapped = len(idx2sid)
    sid2idx = {s: i for i, s in idx2sid.items()}
    n_by_ens = sum(1 for i in idx2sid if ens.get(i) and alias2sid.get(ens.get(i)) == idx2sid[i])
    print('targets: %d, mapped to STRING: %d (%.1f%%, via Ensembl: %d)' % (n, mapped, 100.0 * mapped / n, n_by_ens))

    # string network edges among mapped proteins
    rows, cols = [], []
    with gzip.open(LINKS, 'rt', encoding='utf-8', errors='ignore') as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            try:
                score = int(p[2])
            except ValueError:
                continue
            if score < SCORE_MIN:
                continue
            a, b = sid2idx.get(p[0]), sid2idx.get(p[1])
            if a is not None and b is not None:
                rows += [a, b]
                cols += [b, a]
    print('PPI edges (>= %d, mapped subset): %d' % (SCORE_MIN, len(rows) // 2))

    def build_save(r, c, out):
        from scipy.sparse import coo_matrix, eye, diags
        A = coo_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, n)).tocsr()
        A = A + eye(n, dtype=np.float32, format='csr')  # self loops
        deg = np.asarray(A.sum(axis=1)).ravel()
        dinv = diags(1.0 / np.sqrt(np.maximum(deg, 1e-8)))
        A = (dinv @ A @ dinv).tocoo()
        np.savez(out, row=A.row.astype(np.int64), col=A.col.astype(np.int64),
                 data=A.data.astype(np.float32), shape=np.array([n, n]))
        print('-> %s (nnz=%d)' % (out, A.nnz))

    build_save(rows, cols, OUT_REAL)
    rng = np.random.RandomState(7)
    perm = rng.permutation(n)
    build_save([perm[i] for i in rows], [perm[i] for i in cols], OUT_RAND)


if __name__ == '__main__':
    main()
