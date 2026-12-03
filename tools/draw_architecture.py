#coding:utf8
"""Draw the paper-style architecture figure of LLM-guided HGHDA.

Output: docs/architecture.pdf (vector, for the paper) + docs/architecture.png
Blue = original HGHDA, orange = this work (LLM-guided additions), green = output.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'dejavusans'

BLUE_F, BLUE_E = '#DAE3F3', '#2F5597'
ORAN_F, ORAN_E = '#FBE5D6', '#C55A11'
GREE_F, GREE_E = '#E2EFDA', '#538135'
ARROW = '#404040'

fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 70)
ax.set_aspect('equal')
ax.axis('off')


def box(x, y, w, h, text, fc, ec, fs=8.5, dashed=False):
    b = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.2',
                       fc=fc, ec=ec, lw=1.3, linestyle='--' if dashed else '-',
                       mutation_aspect=1.0)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, linespacing=1.45)


def arrow(x1, y1, x2, y2, color=ARROW, dashed=False, elbow=None):
    cs = None
    if elbow == 'hv':
        cs = 'angle,angleA=0,angleB=90'
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11,
                        lw=1.2, color=color, linestyle='--' if dashed else '-',
                        connectionstyle=cs, shrinkA=1, shrinkB=1)
    ax.add_patch(a)


# ---------------- inputs (left column) ----------------
box(2, 55.5, 20, 10,
    'Herb attributes\n(6 TCM fields)\nbge-small-en $\\rightarrow$ SVD\n$A\\in\\mathbb{R}^{568\\times 64}$',
    ORAN_F, ORAN_E)
box(2, 42.5, 20, 10,
    'H–C hypergraph\n$H_e\\in\\mathbb{R}^{568\\times 11669}$\n$H_n\\in\\mathbb{R}^{11669\\times 568}$',
    BLUE_F, BLUE_E)
box(2, 30.5, 20, 9,
    'Compound emb. $C^0$\n$\\mathbb{R}^{11669\\times 64}$\nMorgan FP $\\rightarrow$ AE',
    BLUE_F, BLUE_E)
box(2, 18, 20, 10,
    'P–D hypergraph\n$P_e\\in\\mathbb{R}^{1329\\times 10933}$\n$P_n\\in\\mathbb{R}^{10933\\times 1329}$',
    BLUE_F, BLUE_E)
box(2, 6, 20, 9,
    'Protein emb. $P^0$\n$\\mathbb{R}^{10933\\times 64}$\nsequence sim $\\rightarrow$ AE',
    BLUE_F, BLUE_E)

# ---------------- herb channel (top) ----------------
box(27, 54, 26, 7.5,
    'similarity channel\n$E^l\\!\\leftarrow\\! E^l+\\alpha_s\\,SE^l$,  $S=\\mathrm{kNN}(A)$',
    ORAN_F, ORAN_E)
box(27, 36, 26, 15,
    'herb-channel hypergraph\nconvolution ($L{=}5$)\n$E^l = H_e\\,C^{l-1}$\n'
    '$C^l = \\rho\\left(W^l H_n E^l\\right)\\oplus C^{l-1}$\n$\\ell_2$-norm',
    BLUE_F, BLUE_E)
box(57.5, 39.5, 14, 8, '$h_c=\\sum_{l}E^l$\n$\\mathbb{R}^{568\\times 64}$', BLUE_F, BLUE_E)
box(76, 39.5, 22, 8,
    'attribute injection\n$h_{herb}=h_c+\\alpha\\, A W_a$\n$W_a$: trainable proj.',
    ORAN_F, ORAN_E)

# ---------------- disease channel (bottom) ----------------
box(27, 11, 26, 15,
    'disease-channel hypergraph\nconvolution ($L{=}5$)\n$F^l = P_e\\,P^{l-1}$\n'
    '$P^l = \\rho\\left(W^l P_n F^l\\right)\\oplus P^{l-1}$\n$\\ell_2$-norm',
    BLUE_F, BLUE_E)
box(57.5, 14.5, 14, 8, '$h_d=\\sum_{l}F^l$\n$\\mathbb{R}^{1329\\times 64}$', BLUE_F, BLUE_E)

# ---------------- prediction ----------------
box(76.5, 22, 21, 9,
    '$\\hat{y}=\\sigma\\left(h_{herb}\\, h_d^{\\top}\\right)$\nBCE $+$ L2 reg.\nnegative sampling 1:1',
    GREE_F, GREE_E)

# ---------------- arrows ----------------
arrow(22, 57.5, 27, 57.5, color=ORAN_E)            # attr -> sim channel
arrow(22, 60.5, 87, 47.5, color=ORAN_E, elbow='hv')  # attr -> injection
arrow(22, 47.5, 27, 46)                             # H-C -> herb conv
arrow(22, 35, 27, 39)                               # compound emb -> herb conv
arrow(40, 54, 40, 51.3, color=ORAN_E, dashed=True)  # sim -> herb conv (per layer)
arrow(53, 43.5, 57.5, 43.5)                         # herb conv -> sum
arrow(71.5, 43.5, 76, 43.5)                         # sum -> injection
arrow(87, 39.5, 87, 31.3)                           # injection -> score
arrow(22, 23, 27, 21)                               # P-D -> disease conv
arrow(22, 10.5, 27, 14)                             # protein emb -> disease conv
arrow(53, 18.5, 57.5, 18.5)                         # disease conv -> sum
arrow(71.5, 18.5, 82, 22, elbow='hv')               # sum -> score

# ---------------- legend ----------------
ax.add_patch(FancyBboxPatch((57, 66.3), 3, 2.2, boxstyle='round,pad=0.2',
                            fc=BLUE_F, ec=BLUE_E, lw=1.1))
ax.text(61, 67.4, 'original HGHDA', fontsize=8.5, va='center')
ax.add_patch(FancyBboxPatch((74.5, 66.3), 3, 2.2, boxstyle='round,pad=0.2',
                            fc=ORAN_F, ec=ORAN_E, lw=1.1))
ax.text(78.5, 67.4, 'ours (LLM-guided)', fontsize=8.5, va='center')

os.makedirs('docs', exist_ok=True)
fig.savefig('docs/architecture.pdf', bbox_inches='tight')
fig.savefig('docs/architecture.png', bbox_inches='tight')
print('-> docs/architecture.pdf / .png')
