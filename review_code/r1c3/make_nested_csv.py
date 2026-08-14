"""从 nested_cv_full.json 生成 CSV，并计算 23 患者准确率的 95% bootstrap CI。
"""
import json, csv, numpy as np
from pathlib import Path

OUT_DIR = Path('review_code/r1c3/results')
d = json.load(open(OUT_DIR / 'nested_cv_full.json'))
rows = d['per_patient']

# ---- 1. CSV：逐患者 + 每折 combo + 每折 outer_acc ----
csv_path = OUT_DIR / 'nested_cv_full.csv'
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    header = ['patient_id', 'nested_acc'] + \
             [f'fold{i}_combo' for i in range(5)] + \
             [f'fold{i}_acc' for i in range(5)]
    writer.writerow(header)
    for r in rows:
        cfgs = sorted(r['configs'], key=lambda x: x['fold'])
        combos = [c['combo'] for c in cfgs]
        f_accs = [c['outer_acc'] for c in cfgs]
        writer.writerow([r['patient'], r['nested_acc']] + combos + f_accs)

# ---- 2. bootstrap 95% CI（患者级，对 23 患者均值）----
accs = np.array([r['nested_acc'] for r in rows], dtype=float)
rng = np.random.RandomState(42)
n_boot = 10000
boot_means = np.array([rng.choice(accs, size=len(accs), replace=True).mean() for _ in range(n_boot)])
ci_mean_low, ci_mean_high = np.percentile(boot_means, 2.5), np.percentile(boot_means, 97.5)

# ---- 3. 每折的 bootstrap CI（5 折的 outer_acc 均值）----
fold_accs = np.array([[c['outer_acc'] for c in sorted(r['configs'], key=lambda x: x['fold'])] for r in rows])
print("=== 嵌套 CV 结果（每折平均方式）===")
print(f"  均值: {accs.mean():.4f} ± {accs.std():.4f}")
print(f"  95% bootstrap CI (患者级均值): [{ci_mean_low:.4f}, {ci_mean_high:.4f}]")
print()
print("=== 每折 bootstrap CI ===")
for fi in range(5):
    vals = fold_accs[:, fi]
    bm = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(bm, 2.5), np.percentile(bm, 97.5)
    print(f"  fold{fi}: mean={vals.mean():.4f} ± {vals.std():.4f}  95% CI=[{lo:.4f}, {hi:.4f}]")

# 追加汇总到 CSV
with open(csv_path, 'a', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['MEAN', round(accs.mean(), 4)] + [''] * 10)
    writer.writerow(['STD', round(accs.std(), 4)] + [''] * 10)
    writer.writerow(['BOOT_95CI_LOW', round(ci_mean_low, 4)] + [''] * 10)
    writer.writerow(['BOOT_95CI_HIGH', round(ci_mean_high, 4)] + [''] * 10)

print(f"\n已保存: {csv_path}")
