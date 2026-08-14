"""基于 per_patient_clean.csv 生成 SET-SVD-1D-CNN 的 95% bootstrap 置信区间 txt。"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path('review_code/set_svd_1dcnn/results')
df = pd.read_csv(OUT_DIR / 'per_patient_clean.csv')

rng = np.random.RandomState(42)
N_BOOT = 10000

def bootstrap_ci(vals):
    vals = np.asarray(vals, dtype=float)
    boot_means = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(N_BOOT)])
    return boot_means.mean(), boot_means.std(), np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)

METRICS = ['Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1', 'AUC']

lines = []
lines.append('=' * 64)
lines.append('  SET-SVD-1D-CNN 基线 95% bootstrap 置信区间（23 患者）')
lines.append('=' * 64)
lines.append('')
lines.append(f'  {"指标":<12} {"均值":>8} {"±标准差":>10} {"95% CI 下界":>12} {"95% CI 上界":>12}')
lines.append('  ' + '-' * 58)
for m in METRICS:
    mean, std, lo, hi = bootstrap_ci(df[m])
    lines.append(f'  {m:<12} {mean:>8.4f} {std:>10.4f} {lo:>12.4f} {hi:>12.4f}')
lines.append('')
lines.append('  --- 各患者指标 ---')
for _, r in df.iterrows():
    lines.append(f'  {r["patient_id"]}: Acc={r["Accuracy"]:.4f} Prec={r["Precision"]:.4f} '
                 f'Sens={r["Sensitivity"]:.4f} Spec={r["Specificity"]:.4f} F1={r["F1"]:.4f} AUC={r["AUC"]:.4f}')
lines.append('')

txt_path = OUT_DIR / 'set_svd_1dcnn_bootstrap_ci.txt'
txt_path.write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
print(f'已保存: {txt_path}')
