#coding:utf8
"""Encode herb texts with a local sentence-transformers model, compress to 64-d.

Input : src/dataset-evidence/herb_texts.tsv (row order = model herb index)
Output: src/dataset-evidence/herb_text_embedding-64.txt (568 x 64)

Pipeline: bge-small-en-v1.5 (384-d, L2-normalized) -> PCA(64) via SVD ->
row L2-norm. Fully deterministic and offline. Set HF_ENDPOINT (e.g.
https://hf-mirror.com) before running if huggingface.co is unreachable.
"""
import os
import sys
import numpy as np

DATASET = 'src/dataset-evidence'
TEXTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATASET, 'herb_texts.tsv')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATASET, 'herb_text_embedding-64.txt')
MODEL = 'BAAI/bge-small-en-v1.5'
DIM = 64


def main():
    from sentence_transformers import SentenceTransformer

    ids, texts = [], []
    with open(TEXTS, encoding='utf-8') as f:
        f.readline()
        for line in f:
            hid, text = line.rstrip('\n').split('\t', 1)
            ids.append(hid)
            texts.append(text)
    print('texts: %d' % len(texts))

    model = SentenceTransformer(MODEL, device='cpu')
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True,
                       show_progress_bar=True)
    emb = np.asarray(emb, dtype=np.float32)
    print('encoded: %s' % (emb.shape,))

    # PCA via SVD (numpy only, deterministic)
    centered = emb - emb.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    red = (centered @ vt[:DIM].T).astype(np.float32)
    ev = (s ** 2) / (len(emb) - 1)
    print('PCA explained variance (64 comps): %.4f' % float(ev[:DIM].sum() / ev.sum()))

    norms = np.linalg.norm(red, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    red = red / norms

    empty = np.array([t.strip() == '' for t in texts])
    red[empty] = 0.0
    print('empty-text herbs zeroed (isolated in sim graph): %d' % int(empty.sum()))

    np.savetxt(OUT, red, fmt='%.6f')
    print('row norm mean %.3f -> %.3f' % (float(np.linalg.norm(red, axis=1).mean()), 1.0))
    print('-> %s (%d x %d)' % (OUT, red.shape[0], red.shape[1]))


if __name__ == '__main__':
    main()
