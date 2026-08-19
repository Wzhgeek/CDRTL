#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图2d 新方案：固定 LR 下，23 患者 × 7 种特征组合在 5 个 outer folds 中被内层选中的次数热图。

数据源: nested_cv_clf_LR.json 的 per_patient[].fold_combos（每折内层选出的特征组合）
输出  : fig2d_heatmap.pdf / .png
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
# 新罗马字体（Times New Roman）；系统用度量兼容的 Liberation Serif 替代
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Liberation Serif', 'Nimbus Roman', 'FreeSerif', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'stix'
import matplotlib.pyplot as plt
import seaborn as sns

RES = '/srv/New_eeg_code/3M/review_code/r1c3/results'

combos = ['S', 'T', 'D', 'S+T', 'S+D', 'T+D', 'ALL']
labels = ['G', 'T', 'D', 'G+T', 'G+D', 'T+D', 'ALL']

data = json.load(open(f'{RES}/nested_cv_clf_LR.json'))
pats = sorted(data['per_patient'], key=lambda p: p['patient_id'])
assert all('fold_combos' in p for p in pats), '缺少 fold_combos（需重跑脚本）'

X = np.zeros((len(pats), len(combos)), dtype=int)
for i, p in enumerate(pats):
    for c in p['fold_combos']:
        X[i, combos.index(c)] += 1

# 校验：每行和 = 5
assert np.all(X.sum(axis=1) == 5), f'行和 != 5: {X.sum(axis=1)}'

# 转置: 行=特征(7), 列=患者(23)
Xt = X.T

fig, ax = plt.subplots(figsize=(11.5, 3.8))
sns.heatmap(Xt, annot=True, fmt='d', cmap='Blues', vmin=0, vmax=5,
            xticklabels=[p['patient_id'] for p in pats], yticklabels=labels,
            linewidths=0.5, linecolor='white', annot_kws={'size': 16},
            cbar_kws={'shrink': 0.8},
            ax=ax)
ax.tick_params(axis='both', labelsize=16, length=0)
ax.grid(False)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=16)
for s in ax.spines.values():
    s.set_visible(False)
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=14, length=0)

fig.subplots_adjust(left=0.05, right=0.90, top=0.96, bottom=0.10)
plt.savefig(f'{RES}/fig2d_heatmap.pdf')
plt.savefig(f'{RES}/fig2d_heatmap.png', dpi=200)
print('已保存: fig2d_heatmap.pdf / fig2d_heatmap.png')
