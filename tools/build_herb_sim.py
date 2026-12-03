#coding:utf8
"""Build a herb-herb kNN similarity graph from herb embeddings.

Input : src/dataset-evidence/herb_text_embedding-64.txt (568 x d, unit-norm rows)
Output: src/dataset-evidence/herb_sim_knn{K}.txt (568 x 568, row-normalized)

cosine sim (dot product on unit-norm rows) -> drop non-positive sims and the
diagonal -> keep top-K per row -> symmetrize (elementwise max) -> row-normalize,
so that S @ H is a weighted average of neighbor representations and stays on
the same scale as the term it is added to in the model.
"""
import os
import sys
import numpy as np

DATASET = 'src/dataset-evidence'
EMB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATASET, 'herb_text_embedding-64.txt')
K = 10
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATASET, 'herb_sim_knn%d.txt' % K)


def main():
    emb = np.loadtxt(EMB, dtype=np.float32)
    n = emb.shape[0]
    sim = emb @ emb.T
    np.fill_diagonal(sim, 0.0)
    sim[sim < 0] = 0.0

    knn = np.zeros_like(sim)
    idx = np.argpartition(-sim, K, axis=1)[:, :K]
    rows = np.repeat(np.arange(n), K)
    knn[rows, idx.ravel()] = sim[rows, idx.ravel()]
    knn = np.maximum(knn, knn.T)

    deg = knn.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    S = knn / deg

    np.savetxt(OUT, S, fmt='%.6f')
    nonzero = (knn > 0).sum(axis=1)
    print('herbs: %d, k: %d' % (n, K))
    print('neighbors per herb (after symmetrize): mean %.1f, min %d, max %d'
          % (nonzero.mean(), nonzero.min(), nonzero.max()))
    print('isolated herbs (no positive-sim neighbor): %d' % int((nonzero == 0).sum()))
    nz = knn[knn > 0]
    print('kept sim values: mean %.3f, min %.3f, max %.3f' % (nz.mean(), nz.min(), nz.max()))
    print('-> %s' % OUT)


if __name__ == '__main__':
    main()
