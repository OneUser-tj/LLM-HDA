#coding:utf8
"""Encode herb texts with a local sentence-transformers model, compress to 64-d.

Input : src/dataset-evidence/herb_texts.tsv (row order = model herb index)
Output: src/dataset-evidence/herb_text_embedding-64.txt (568 x 64)

Pipeline: bge-small-en-v1.5 (384-d, L2-normalized) -> PCA(64) -> row L2-norm.
PCA keeps the projection deterministic (fixed random_state) and offline.
Set HF_ENDPOINT (e.g. https://hf-mirror.com) before running if huggingface.co
is unreachable.
"""
import os
import numpy as np

DATASET = 'src/dataset-evidence'
TEXTS = os.path.join(DATASET, 'herb_texts.tsv')
OUT = os.path.join(DATASET, 'herb_text_embedding-64.txt')
MODEL = 'BAAI/bge-small-en-v1.5'
DIM = 64


def main():
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA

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

    pca = PCA(n_components=DIM, random_state=42)
    red = pca.fit_transform(emb).astype(np.float32)
    print('PCA explained variance (64 comps): %.4f' % pca.explained_variance_ratio_.sum())

    norms = np.linalg.norm(red, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    red = red / norms

    np.savetxt(OUT, red, fmt='%.6f')
    print('row norm mean %.3f -> %.3f' % (float(np.linalg.norm(red, axis=1).mean()), 1.0))
    print('-> %s (%d x %d)' % (OUT, red.shape[0], red.shape[1]))


if __name__ == '__main__':
    main()
