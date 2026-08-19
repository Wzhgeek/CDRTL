"""R1C3 补充实验：固定分类器的嵌套 CV（供 Fig2 panel c / d 使用）。

panel c：对 LR/SVM/KNN/RF/GBDT 各跑一遍嵌套 CV，内层只允许该分类器
（仍在内层 3 折网格搜索中选特征组合 + 该分类器超参），得到每分类器
23 患者外层 5 折均值（± bootstrap 95% CI）。

panel d：固定 LR 时的逐患者嵌套 CV accuracy + 每折最优特征组合众数。

用法: python run_nested_cv_fixed_classifier.py --clf LR
  （--clf all 依次跑全部 5 个分类器）

输出（r1c3/results/）:
  nested_cv_clf_{CLF}.json        —— 每分类器 summary + per_patient
  nested_cv_clf_summary.csv       —— 5 分类器均值/CI 汇总（panel c）
  nested_cv_clf_LR_per_patient.csv —— LR 逐患者（panel d / Table s1_fixed）
"""
import os, sys, json, time, argparse, csv
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

BASE_DIR = Path('/srv/New_eeg_code/3M')
OUTER, INNER = 5, 3
DATA_DIR = Path('/mnt/3M/chbmit-allchannels/per_patient_results')
OUT_DIR = BASE_DIR / 'review_code/r1c3/results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFIERS = {
    'LR': (LogisticRegression(max_iter=2000), {'C': [0.01, 0.1, 1.0, 10.0, 100.0]}),
    'SVM': (SVC(probability=True), {'C': [0.1, 1.0, 10.0]}),
    'RF': (RandomForestClassifier(random_state=42), {'n_estimators': [100, 200], 'max_depth': [5, 10, None]}),
    'KNN': (KNeighborsClassifier(), {'n_neighbors': [3, 5, 7]}),
    'GBDT': (GradientBoostingClassifier(random_state=42), {'n_estimators': [100], 'max_depth': [3, 5], 'learning_rate': [0.05, 0.1]}),
}

COMBOS = ['S', 'T', 'D', 'S+T', 'S+D', 'T+D', 'ALL']


def load_features(base_dir, pid, combo):
    parts = []
    if combo == 'ALL' or 'S' in combo:
        parts.append(np.load(base_dir / pid / 'features_S.npy'))
    if combo == 'ALL' or 'T' in combo:
        parts.append(np.load(base_dir / pid / 'features_T.npy'))
    if combo == 'ALL' or 'D' in combo:
        parts.append(np.load(base_dir / pid / 'features_D.npy'))
    return np.hstack(parts)


def _specificity(y_true, y_pred):
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def nested_cv_fixed(base_dir, pid, clf_name):
    """固定分类器 clf_name 的嵌套 CV，返回 (pid, fold_metrics, combos)。"""
    y = np.load(base_dir / pid / 'labels.npy')
    outer = StratifiedKFold(n_splits=OUTER, shuffle=True, random_state=42)
    base_clf, param_grid = CLASSIFIERS[clf_name]

    fold_metrics = {k: [] for k in ['acc', 'prec', 'sens', 'spec', 'f1', 'auc']}
    combos = []
    for fold_i, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        best_score, best_est, best_combo = -1, None, None
        for combo_name in COMBOS:
            X_tr = load_features(base_dir, pid, combo_name)[tr]
            try:
                pipe = Pipeline([('scaler', StandardScaler()), ('clf', base_clf)])
                pg = {f'clf__{k}': v for k, v in param_grid.items()}
                inner = StratifiedKFold(n_splits=INNER, shuffle=True, random_state=42 + fold_i)
                gs = GridSearchCV(pipe, pg, cv=inner, scoring='accuracy', n_jobs=1)
                gs.fit(X_tr, y[tr])
                if gs.best_score_ > best_score:
                    best_score, best_est, best_combo = gs.best_score_, gs.best_estimator_, combo_name
            except Exception:
                pass
        X_all = load_features(base_dir, pid, best_combo)
        best_est.fit(X_all[tr], y[tr])
        y_pred = best_est.predict(X_all[te])
        try:
            y_prob = best_est.predict_proba(X_all[te])[:, 1]
        except Exception:
            y_prob = None
        fold_metrics['acc'].append(accuracy_score(y[te], y_pred))
        fold_metrics['prec'].append(precision_score(y[te], y_pred, zero_division=0))
        fold_metrics['sens'].append(recall_score(y[te], y_pred, zero_division=0))
        fold_metrics['spec'].append(_specificity(y[te], y_pred))
        fold_metrics['f1'].append(f1_score(y[te], y_pred, zero_division=0))
        fold_metrics['auc'].append(roc_auc_score(y[te], y_prob) if y_prob is not None else 0.5)
        combos.append(best_combo)
    return pid, fold_metrics, combos


def bootstrap_ci(vals, n_boot=10000, seed=42):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.RandomState(seed)
    boot = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)])
    return float(np.mean(vals)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def run_clf(clf_name, workers=8):
    base = DATA_DIR
    patients = sorted([d.name for d in base.iterdir()
                       if d.is_dir() and (d / 'features_D.npy').exists()])
    t0 = time.time()
    print(f"[{clf_name}] 开始固定分类器嵌套 CV: {len(patients)} 患者, {workers} workers ...", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pid, fm, combos in ex.map(
                partial(nested_cv_fixed, base, clf_name=clf_name), patients):
            patient = {k: round(float(np.mean(v)), 4) for k, v in fm.items()}
            combo_mode = max(set(combos), key=combos.count)
            results.append({'patient_id': pid, **patient, 'combo_mode': combo_mode,
                            'fold_combos': combos,
                            'fold_accs': [round(x, 4) for x in fm['acc']]})
            print(f"  [{clf_name}] {pid}: acc={patient['acc']:.4f} sens={patient['sens']:.4f} "
                  f"combo={combo_mode}", flush=True)

    results.sort(key=lambda r: r['patient_id'])
    accs = np.array([r['acc'] for r in results])
    mean, lo, hi = bootstrap_ci(accs)
    print(f"[{clf_name}] 均值={mean:.4f} ± {accs.std():.4f}  CI [{lo:.4f}, {hi:.4f}]  "
          f"[{time.time()-t0:.0f}s]", flush=True)

    # per-classifier json
    with open(OUT_DIR / f'nested_cv_clf_{clf_name}.json', 'w') as f:
        json.dump({'classifier': clf_name,
                   'summary': {'mean': round(float(mean), 4), 'std': round(float(accs.std()), 4),
                               'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4)},
                   'per_patient': results}, f, indent=2, ensure_ascii=False)

    # 每分类器逐患者 CSV（含全指标，供 panel c / d / Table s1_fixed）
    with open(OUT_DIR / f'nested_cv_clf_{clf_name}_per_patient.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['patient_id', 'acc', 'prec', 'sens', 'spec', 'f1', 'auc', 'combo_mode'])
        for r in results:
            w.writerow([r['patient_id'], f"{r['acc']:.4f}", f"{r['prec']:.4f}",
                        f"{r['sens']:.4f}", f"{r['spec']:.4f}", f"{r['f1']:.4f}",
                        f"{r['auc']:.4f}", r['combo_mode']])

    return {'classifier': clf_name, 'mean': round(float(mean), 4),
            'std': round(float(accs.std()), 4), 'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clf', default='all', help='LR/SVM/KNN/RF/GBDT 或 all')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    clfs = list(CLASSIFIERS.keys()) if args.clf == 'all' else [args.clf]
    summary = []
    for clf in clfs:
        summary.append(run_clf(clf, workers=args.workers))

    # 汇总 CSV（panel c）
    with open(OUT_DIR / 'nested_cv_clf_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['classifier', 'mean_acc', 'std', 'ci_lo', 'ci_hi'])
        for s in summary:
            w.writerow([s['classifier'], f"{s['mean']:.4f}", f"{s['std']:.4f}",
                        f"{s['ci_lo']:.4f}", f"{s['ci_hi']:.4f}"])

    print(f"\n{'='*56}")
    print("  固定分类器嵌套 CV 汇总（panel c）")
    print(f"{'='*56}")
    for s in sorted(summary, key=lambda x: -x['mean']):
        print(f"  {s['classifier']:<5}: {s['mean']:.4f} ± {s['std']:.4f}  CI [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]")
    print(f"\n  saved: {OUT_DIR}/nested_cv_clf_summary.csv")


if __name__ == '__main__':
    main()
