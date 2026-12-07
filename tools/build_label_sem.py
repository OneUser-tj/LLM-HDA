#coding:utf8
"""Encode label descriptions into semantic vectors aligned to vocab order.

Reads label_descs.json (from gen_label_desc.py) and the two vocab files;
row i of each output .npy corresponds EXACTLY to column i of the matching
incidence matrix (herb_attr_incidence.txt / disease_attr_incidence.txt).

Output: herb_attr_sem.npy (207 x 384), disease_tcm_sem.npy (1185 x 384),
row L2-normalized (bge-small-en-v1.5). Run via the numpy-shadow venv:
  USE_TF=0 PYTHONPATH=.venv-embed-pkgs HF_ENDPOINT=https://hf-mirror.com
"""
import json
import os
import numpy as np

DATASET = 'src/dataset-evidence'
DESC = os.path.join(DATASET, 'label_descs.json')
OUT_H = os.path.join(DATASET, 'herb_attr_sem.npy')
OUT_D = os.path.join(DATASET, 'disease_tcm_sem.npy')


def main():
    from sentence_transformers import SentenceTransformer

    descs = json.load(open(DESC, encoding='utf-8'))
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')

    for vocab_name, out_path in [('herb_attr_incidence_vocab.txt', OUT_H),
                                 ('disease_attr_incidence_vocab.txt', OUT_D)]:
        labels, texts = [], []
        with open(os.path.join(DATASET, vocab_name), encoding='utf-8') as f:
            for line in f:
                lab = line.rstrip('\n').split('\t')[1].strip()
                labels.append(lab)
                texts.append(descs.get(lab, lab))
        emb = model.encode(texts, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=True)
        emb = np.asarray(emb, dtype=np.float32)
        assert emb.shape[0] == len(labels)
        np.save(out_path, emb)
        print('%s: %d labels -> %s (mean norm %.3f)'
              % (vocab_name, len(labels), out_path, float(np.linalg.norm(emb, axis=1).mean())))


if __name__ == '__main__':
    main()
