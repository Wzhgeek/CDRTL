#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用固定分类器嵌套 CV 的逐患者全指标 CSV 生成 Table s1_fixed_full 的新行文本。

读 r1c3/results/nested_cv_clf_{CLF}_per_patient.csv（CLF=LR/SVM/KNN/RF/GBDT），
输出 LaTeX 行（Patient & Model & Acc & Sens & Spec & F1 & AUC & Best Feat），
AVG 行用 nested_cv_clf_summary.csv 的每分类器均值 + 95% CI。
"""
import csv, json
from pathlib import Path

RES = Path('/srv/New_eeg_code/3M/review_code/r1c3/results')
CLFS = ['LR', 'SVM', 'KNN', 'RF', 'GBDT']

FEAT_LATEX = {
    'S': 'G', 'T': 'T', 'D': 'D',
    'S+T': 'G+T', 'S+D': 'G+D', 'T+D': 'T+D', 'ALL': 'ALL',
}


def sig(v):
    from decimal import Decimal, ROUND_HALF_UP
    v = float(v)
    if v == 1.0:
        return '1.000'
    if v == 0.0:
        return '0.000'
    import math
    nd = 3 - 1 - int(math.floor(math.log10(abs(v))))
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP))


def main():
    # 加载每分类器逐患者数据
    data = {}  # pid -> {clf: row}
    for clf in CLFS:
        with open(RES / f'nested_cv_clf_{clf}_per_patient.csv') as f:
            for r in csv.DictReader(f):
                data.setdefault(r['patient_id'], {})[clf] = r

    patients = sorted(data.keys())
    for pid in patients:
        for clf in CLFS:
            r = data[pid][clf]
            feat = FEAT_LATEX.get(r['combo_mode'], r['combo_mode'])
            print(f"{pid} & {clf} & {sig(r['acc'])} & {sig(r['prec'])} & "
                  f"{sig(r['sens'])} & {sig(r['spec'])} & {sig(r['f1'])} & "
                  f"{sig(r['auc'])} & {feat} \\\\")
        print(r'\midrule')

    # AVG 行：每分类器对各指标做患者级 bootstrap 95% CI
    import numpy as np
    rng = np.random.RandomState(42)
    N_BOOT = 10000
    METRICS = ['acc', 'prec', 'sens', 'spec', 'f1', 'auc']

    def boot_ci(vals):
        vals = np.asarray(vals, dtype=float)
        means = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(N_BOOT)])
        return float(np.mean(vals)), np.percentile(means, 2.5), np.percentile(means, 97.5)

    print('\\noalign{\\smallskip}')
    print('\\scriptsize')  # 缩小字号避免 AVG 行超宽
    for clf in CLFS:
        with open(RES / f'nested_cv_clf_{clf}_per_patient.csv') as f:
            rows = list(csv.DictReader(f))
        cells = []
        for m in METRICS:
            mean, lo, hi = boot_ci([float(r[m]) for r in rows])
            cells.append(f"\\textbf{{{sig(mean)}}}[{sig(lo)},{sig(hi)}]")
        print(f"\\textbf{{AVG}} & {clf} & {' & '.join(cells)} & NCV \\\\")
    print('\\normalsize')
    print(f"\n# 每分类器均值: " + "; ".join(
        f"{clf}={boot_ci([float(r['acc']) for r in csv.DictReader(open(RES / f'nested_cv_clf_{clf}_per_patient.csv'))])[0]:.4f}"
        for clf in CLFS))


if __name__ == '__main__':
    main()
