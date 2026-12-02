#coding:utf8
"""Build multi-hot herb attribute matrix (Property + Meridian) for HGHDA.

Input : src/dataset-evidence/herb_summary_raw.tsv (from fetch_herb_properties.py)
Output: <dataset-dir>/herb_attribute_multihot.txt  (568 x k, 0/1, space-separated)
        <dataset-dir>/herb_attribute_vocab.txt     (column index -> field:label)

Row order follows H_C.txt first-appearance order of herb ids — this matches
the herb index order used by src/rating.py (HC[0].unique()), so row i of the
matrix corresponds to model herb index i.

Columns: sorted Property labels + <MISSING_PROPERTY> + sorted Meridian labels
+ <MISSING_MERIDIAN>. Missing bits are set to 1 when the field is NA/empty, so
herbs without records get a learnable "unknown" signal instead of an all-zero row.
"""
import os
import numpy as np

DATASET = 'src/dataset-evidence'
HC = os.path.join(DATASET, 'H_C.txt')
TSV = os.path.join(DATASET, 'herb_summary_raw.tsv')
OUT_MAT = os.path.join(DATASET, 'herb_attribute_multihot.txt')
OUT_VOCAB = os.path.join(DATASET, 'herb_attribute_vocab.txt')

MISS_P = '<MISSING_PROPERTY>'
MISS_M = '<MISSING_MERIDIAN>'


def split_labels(cell):
    if cell is None:
        return []
    cell = cell.strip()
    if cell == '' or cell.upper() == 'NA':
        return []
    return [x.strip() for x in cell.split(';') if x.strip() and x.strip().upper() != 'NA']


def main():
    # herb order = first appearance in H_C.txt
    seen, herbs = set(), []
    for line in open(HC, encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            herbs.append(hid)

    # attributes by herb id
    attr = {}
    with open(TSV, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        i_prop, i_mer = header.index('Property'), header.index('Meridian')
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) <= max(i_prop, i_mer):
                continue
            attr[cols[0].strip()] = (split_labels(cols[i_prop]), split_labels(cols[i_mer]))

    missing_ids = [h for h in herbs if h not in attr]
    if missing_ids:
        print('WARNING: %d herbs missing from tsv: %s' % (len(missing_ids), missing_ids[:5]))

    p_labels = sorted({p for h in herbs for p in attr.get(h, ([], []))[0]})
    m_labels = sorted({m for h in herbs for m in attr.get(h, ([], []))[1]})
    vocab = [('Property', p) for p in p_labels] + [('Property', MISS_P)] + \
            [('Meridian', m) for m in m_labels] + [('Meridian', MISS_M)]
    p_idx = {p: i for i, p in enumerate(p_labels)}
    miss_p_idx = len(p_labels)
    m_offset = len(p_labels) + 1
    m_idx = {m: m_offset + i for i, m in enumerate(m_labels)}
    miss_m_idx = len(vocab) - 1

    mat = np.zeros((len(herbs), len(vocab)), dtype=np.float32)
    for i, h in enumerate(herbs):
        props, mers = attr.get(h, ([], []))
        for p in props:
            mat[i, p_idx[p]] = 1.0
        for m in mers:
            mat[i, m_idx[m]] = 1.0
        if not props:
            mat[i, miss_p_idx] = 1.0
        if not mers:
            mat[i, miss_m_idx] = 1.0

    np.savetxt(OUT_MAT, mat, fmt='%g')
    with open(OUT_VOCAB, 'w', encoding='utf-8') as f:
        for i, (field, label) in enumerate(vocab):
            f.write('%d\t%s\t%s\n' % (i, field, label))

    print('herbs: %d, dims: %d (property %d + missing 1, meridian %d + missing 1)'
          % (len(herbs), len(vocab), len(p_labels), len(m_labels)))
    print('property missing: %d, meridian missing: %d'
          % (int(mat[:, miss_p_idx].sum()), int(mat[:, miss_m_idx].sum())))
    print('nonzero per row: mean %.2f, max %d'
          % (mat.sum(axis=1).mean(), int(mat.sum(axis=1).max())))
    print('-> %s\n-> %s' % (OUT_MAT, OUT_VOCAB))


if __name__ == '__main__':
    main()
