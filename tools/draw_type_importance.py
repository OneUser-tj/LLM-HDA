#coding:utf8
"""Draw the type-importance bar chart from the multiplicative type-gate betas.

Data: learned type_beta values from the seed-42 type.gate run
(HGHDA_cold_typegate.conf, 5 folds, deterministic). betas are multiplicative
on the global-mean aggregation; 1.0 = neutral (no re-weighting).
Output: docs/type_importance.pdf / .png
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = ['Microsoft YaHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# seed-42 type.gate run, per-fold betas (from training log)
HERB = {  # P, M, U, T
    'P 四气五味': [0.941, 0.932, 0.938, 0.946, 0.943],
    'M 归经':     [0.918, 0.914, 0.917, 0.916, 0.919],
    'U 药用部位': [1.051, 1.101, 1.081, 1.080, 1.044],
    'T 毒性':     [0.976, 0.975, 0.978, 0.976, 0.977],
}
DIS = {  # B, J, Z
    'B 病名': [0.934, 0.928, 0.936, 0.927, 0.932],
    'J 病机': [0.952, 0.953, 0.955, 0.956, 0.956],
    'Z 脏腑': [0.907, 0.897, 0.882, 0.888, 0.903],
}


def main():
    labels = list(HERB.keys()) + list(DIS.keys())
    means = [np.mean(v) for v in list(HERB.values()) + list(DIS.values())]
    stds = [np.std(v) for v in list(HERB.values()) + list(DIS.values())]
    colors = ['#2F5597'] * len(HERB) + ['#C55A11'] * len(DIS)
    colors[2] = '#538135'  # highlight U (the only boosted type)

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=300)
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88,
                  error_kw=dict(lw=1.2, ecolor='#404040'))
    ax.axhline(1.0, ls='--', lw=1.2, color='#808080')
    ax.text(len(labels) - 0.4, 1.003, 'neutral β=1', ha='right', fontsize=8, color='#606060')
    for xi, m, s in zip(x, means, stds):
        ax.text(xi, m + s + 0.004, '%.3f' % m, ha='center', fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.85, 1.14)
    ax.set_ylabel('type gate β (5-fold mean ± std)')
    ax.set_title('Learned type-importance from multiplicative type-gating\n'
                 '(herb side: blue, boosted U: green; disease side: orange)', fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc='#2F5597', label='herb attribute types'),
                       Patch(fc='#538135', label='use part (boosted)'),
                       Patch(fc='#C55A11', label='disease TCM types')],
              fontsize=8, loc='upper left')
    fig.tight_layout()
    os.makedirs('docs', exist_ok=True)
    fig.savefig('docs/type_importance.pdf', bbox_inches='tight')
    fig.savefig('docs/type_importance.png', bbox_inches='tight')
    print('-> docs/type_importance.pdf / .png')


if __name__ == '__main__':
    main()
