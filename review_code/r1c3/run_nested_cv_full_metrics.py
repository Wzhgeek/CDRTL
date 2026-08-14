"""R1C3: 嵌套交叉验证（全指标版）。

外层 CV：5 折，评估泛化能力。
内层 CV：3 折，在训练集内部选择最优的（特征组合 + 分类器 + 超参数）。

对每个外层测试折计算 acc / prec / sens / spec / F1 / AUC，
患者级取均值，最后 23 患者做 bootstrap 95% CI。

用法: python run_nested_cv_full_metrics.py [--data-dir DIR] [--out-prefix PREFIX]
默认 data-dir 指向 Lorenz per_patient_results；Rössler 时传 per_patient_results_rossler。
"""
import os, sys, json, time, argparse
import numpy as np
from pathlib import Path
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

CLASSIFIERS = {
    'LR': (LogisticRegression(max_iter=2000), {'C': [0.01, 0.1, 1.0, 10.0, 100.0]}),
    'SVM': (SVC(probability=True), {'C': [0.1, 1.0, 10.0]}),
    'RF': (RandomForestClassifier(random_state=42), {'n_estimators': [100, 200], 'max_depth': [5, 10, None]}),
    'KNN': (KNeighborsClassifier(), {'n_neighbors': [3, 5, 7]}),
    'GBDT': (GradientBoostingClassifier(random_state=42), {'n_estimators': [100], 'max_depth': [3, 5], 'learning_rate': [0.05, 0.1]}),
}

COMBOS = ['S', 'T', 'D', 'S+T', 'S+D', 'T+D', 'ALL']
FEAT_FILES = {'S': 'features_S.npy', 'T': 'features_T.npy', 'D': 'features_D.npy'}


def load_features(base_dir, pid, combo):
    parts = []
    if combo == 'ALL' or 'S' in combo:
        parts.append(np.load(base_dir / pid / 'features_S.npy'))
    if combo == 'ALL' or 'T' in combo:
        parts.append(np.load(base_dir / pid / 'features_T.npy'))
    if combo == 'ALL' or 'D' in combo:
        parts.append(np.load(base_dir / pid / 'features_D.npy'))
    return np.hstack(parts)


def specificity_score(y_true, y_pred):
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def fold_metrics(y_true, y_pred, y_prob):
    return {
        'acc': accuracy_score(y_true, y_pred),
        'prec': precision_score(y_true, y_pred, zero_division=0),
        'sens': recall_score(y_true, y_pred, zero_division=0),
        'spec': specificity_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc': roc_auc_score(y_true, y_prob) if y_prob is not None else 0.5,
    }


def nested_cv(base_dir, pid):
    y = np.load(base_dir / pid / 'labels.npy')
    outer_cv = StratifiedKFold(n_splits=OUTER, shuffle=True, random_state=42)

    fold_metric_list = []
    best_configs = []
    chosen_combos = []
    chosen_clfs = []

    for fold_i, (train_idx, test_idx) in enumerate(outer_cv.split(np.zeros(len(y)), y)):
        y_train, y_test = y[train_idx], y[test_idx]

        best_score, best_estimator, best_combo, best_clf = -1, None, None, None
        for combo_name in COMBOS:
            X_all = load_features(base_dir, pid, combo_name)
            X_tr = X_all[train_idx]
            for clf_name, (base_clf, param_grid) in CLASSIFIERS.items():
                try:
                    pipe = Pipeline([('scaler', StandardScaler()), ('clf', base_clf)])
                    pg = {f'clf__{k}': v for k, v in param_grid.items()}
                    inner_cv = StratifiedKFold(n_splits=INNER, shuffle=True, random_state=42 + fold_i)
                    gs = GridSearchCV(pipe, pg, cv=inner_cv, scoring='accuracy', n_jobs=1)
                    gs.fit(X_tr, y_train)
                    if gs.best_score_ > best_score:
                        best_score, best_estimator, best_combo = gs.best_score_, gs.best_estimator_, combo_name
                        best_clf = clf_name
                except Exception:
                    pass

        X_all = load_features(base_dir, pid, best_combo)
        best_estimator.fit(X_all[train_idx], y_train)
        y_pred = best_estimator.predict(X_all[test_idx])
        try:
            y_prob = best_estimator.predict_proba(X_all[test_idx])[:, 1]
        except Exception:
            y_prob = None

        m = fold_metrics(y_test, y_pred, y_prob)
        fold_metric_list.append(m)
        best_configs.append({'fold': fold_i, 'inner_best_score': round(best_score, 4),
                             'combo': best_combo, 'clf': best_clf,
                             'outer_acc': round(m['acc'], 4)})
        chosen_combos.append(best_combo)
        chosen_clfs.append(best_clf)

    per_fold = {k: [fold[k] for fold in fold_metric_list] for k in fold_metric_list[0]}
    patient = {k: float(np.mean(v)) for k, v in per_fold.items()}
    return patient, best_configs, chosen_combos, chosen_clfs


def bootstrap_ci(vals, n_boot=10000, seed=42):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.RandomState(seed)
    boot = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)])
    return float(boot.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def run_one(base_dir, pid):
    t0 = time.time()
    patient, configs, combos, clfs = nested_cv(base_dir, pid)
    combo_mode = max(set(combos), key=combos.count)
    clf_mode = max(set(clfs), key=clfs.count)
    row = {'patient_id': pid, **{k: round(patient[k], 4) for k in patient},
           'combo_mode': combo_mode, 'clf_mode': clf_mode,
           'fold_combos': combos, 'fold_clfs': clfs}
    print(f"  {pid}: acc={patient['acc']:.4f} sens={patient['sens']:.4f} "
          f"auc={patient['auc']:.4f} combo={combo_mode} clf={clf_mode} "
          f"[{time.time()-t0:.0f}s]", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='/mnt/3M/chbmit-allchannels/per_patient_results')
    ap.add_argument('--out-prefix', default='nested_cv_full')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    base = Path(args.data_dir)
    out = BASE_DIR / 'review_code/r1c3/results'
    out.mkdir(parents=True, exist_ok=True)

    patients = sorted([d.name for d in base.iterdir()
                       if d.is_dir() and (d / 'features_D.npy').exists()])
    print(f"嵌套 CV 全指标: {len(patients)} 患者, 外层{OUTER}折/内层{INNER}折, "
          f"{args.workers} workers", flush=True)

    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for row in ex.map(partial(run_one, base), patients):
            rows.append(row)
    rows.sort(key=lambda r: r['patient_id'])

    all_patient = {k: [] for k in ['acc', 'prec', 'sens', 'spec', 'f1', 'auc']}
    for r in rows:
        for k in all_patient:
            all_patient[k].append(r[k])

    # 汇总 + bootstrap CI（患者级）
    summary = {}
    for k in all_patient:
        mean, lo, hi = bootstrap_ci(all_patient[k])
        summary[k] = {'mean': round(float(np.mean(all_patient[k])), 4),
                      'std': round(float(np.std(all_patient[k])), 4),
                      'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4)}

    # 每折外层测试均值（跨患者）
    print(f"\n{'='*64}")
    print("  嵌套 CV 全指标汇总（23 患者，均值 ± std，95% bootstrap CI）")
    print(f"{'='*64}")
    for k in all_patient:
        s = summary[k]
        print(f"  {k:<6}: {s['mean']:.4f} ± {s['std']:.4f}  CI [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]")

    json_out = out / f'{args.out_prefix}_metrics.json'
    with open(json_out, 'w') as f:
        json.dump({'summary': summary, 'per_patient': rows}, f, indent=2, ensure_ascii=False)
    print(f"\n  saved: {json_out}")

    # 每患者最优结果 CSV（喂给 Fig2 panel b / Table s1_best）
    import csv
    csv_out = out / f'{args.out_prefix}_best_per_patient.csv'
    with open(csv_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['patient_id', 'acc', 'prec', 'sens', 'spec', 'f1', 'auc',
                    'combo_mode', 'clf_mode'])
        for r in rows:
            w.writerow([r['patient_id'], f"{r['acc']:.4f}", f"{r['prec']:.4f}",
                        f"{r['sens']:.4f}", f"{r['spec']:.4f}", f"{r['f1']:.4f}",
                        f"{r['auc']:.4f}", r['combo_mode'], r['clf_mode']])
    print(f"  saved: {csv_out}")


if __name__ == '__main__':
    main()
