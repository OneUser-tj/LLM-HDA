#coding:utf8
"""Draw the herb-attribute attention heatmap (paper figure).

Reads the 5 per-fold attention matrices saved by the -att run
(results/herb_attribute_attention*.txt, 568 x 207), averages them, picks the
most-studied herbs (top H-D degree with >=4 labels), and shows each herb's
top attention labels as a heatmap. Output: docs/attention_heatmap.pdf/.png
"""
import glob
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = ['Microsoft YaHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DATASET = 'src/dataset-evidence'
TOP_HERBS = 12
TOP_LABELS = 6


def main():
    files = sorted(glob.glob('src/results/herb_attribute_attention*.txt'),
                   key=os.path.getmtime)[-5:]
    print('attention files:', len(files))
    attn = np.mean([np.loadtxt(f) for f in files], axis=0)

    vocab = [l.rstrip('\n').split('\t')[1] for l in open(os.path.join(DATASET, 'herb_attr_incidence_vocab.txt'), encoding='utf-8')]
    names = {}
    with open(os.path.join(DATASET, 'herb_summary_raw.tsv'), encoding='utf-8') as f:
        f.readline()
        for line in f:
            c = line.rstrip('\n').split('\t')
            if len(c) > 2:
                names[c[0].strip()] = c[2] if len(c) > 2 and c[2] != 'NA' else c[1]

    seen, h_order = set(), []
    for line in open(os.path.join(DATASET, 'H_C.txt'), encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        if hid.startswith('HERB') and hid not in seen:
            seen.add(hid)
            h_order.append(hid)

    deg = {}
    for line in open(os.path.join(DATASET, 'H_D.txt'), encoding='utf-8'):
        hid = line.split('\t')[0].strip()
        deg[hid] = deg.get(hid, 0) + 1

    cands = [(deg.get(h, 0), i, h) for i, h in enumerate(h_order)
             if (attn[i] > 0).sum() >= 4]
    cands.sort(reverse=True)
    sel = cands[:TOP_HERBS]

    cols, col_set = [], set()
    for _, i, h in sel:
        top = np.argsort(-attn[i])[:TOP_LABELS]
        for l in top:
            if attn[i, l] > 0 and l not in col_set:
                col_set.add(l)
                cols.append(l)
    cols.sort(key=lambda l: (vocab[l][0], vocab[l]))

    mat = np.zeros((len(sel), len(cols)))
    for r, (_, i, h) in enumerate(sel):
        for cj, l in enumerate(cols):
            mat[r, cj] = attn[i, l]

    fig, ax = plt.subplots(figsize=(max(8, len(cols) * 0.42), 0.55 * len(sel) + 1.8), dpi=300)
    im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=mat.max())
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([vocab[l] for l in cols], rotation=55, ha='right', fontsize=7.5)
    ax.set_yticks(range(len(sel)))
    ax.set_yticklabels(['%s (%s)' % (names.get(h, h), h) for _, _, h in sel], fontsize=8.5)
    for r in range(len(sel)):
        for cj in range(len(cols)):
            v = mat[r, cj]
            if v > 0.01:
                ax.text(cj, r, '%.2f' % v, ha='center', va='center',
                        fontsize=6, color='black' if v < mat.max() * 0.6 else 'white')
    fig.colorbar(im, ax=ax, label='attention weight', shrink=0.75)
    ax.set_title('Herb-attribute attention weights (mean of 5 folds)', fontsize=10)
    fig.tight_layout()
    os.makedirs('docs', exist_ok=True)
    fig.savefig('docs/attention_heatmap.pdf', bbox_inches='tight')
    fig.savefig('docs/attention_heatmap.png', bbox_inches='tight')
    print('-> docs/attention_heatmap.pdf / .png')


if __name__ == '__main__':
    main()
