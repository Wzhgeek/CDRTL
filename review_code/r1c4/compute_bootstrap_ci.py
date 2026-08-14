"""基于 coupled_results.csv 计算 sigmoid/tanh 各指标的 95% bootstrap CI，保存 txt。"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path('review_code/r1c4/results')
df = pd.read_csv(OUT_DIR / 'coupled_results.csv')

rng = np.random.RandomState(42)
N_BOOT = 10000

def bootstrap_ci(vals, n_boot=N_BOOT):
    vals = np.asarray(vals, dtype=float)
    boot_means = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)])
    return boot_means.mean(), boot_means.std(), np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)

METRICS = ['acc', 'prec', 'sens', 'spec', 'f1', 'auc']
NAMES = {'acc': 'Accuracy', 'prec': 'Precision', 'sens': 'Sensitivity',
         'spec': 'Specificity', 'f1': 'F1-Score', 'auc': 'AUC'}

for method in ['sigmoid', 'tanh']:
    lines = []
    lines.append('=' * 62)
    lines.append(f'  {method}（带耦合）95% bootstrap 置信区间（23 患者）')
    lines.append('=' * 62)
    lines.append('')
    lines.append(f'  {"指标":<12} {"均值":>8} {"±标准差":>10} {"95% CI 下界":>12} {"95% CI 上界":>12}')
    lines.append('  ' + '-' * 58)
    for m in METRICS:
        col = f'{method}_{m}'
        mean, std, lo, hi = bootstrap_ci(df[col])
        lines.append(f'  {NAMES[m]:<12} {mean:>8.4f} {std:>10.4f} {lo:>12.4f} {hi:>12.4f}')
    lines.append('')
    lines.append('  CDRTL 参照（最优值）: 整体准确率 = 0.9975')
    lines.append('')

    txt_path = OUT_DIR / f'{method}_bootstrap_ci.txt'
    txt_path.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print(f'已保存: {txt_path}\n')
