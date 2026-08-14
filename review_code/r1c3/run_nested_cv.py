"""R1C3: 真正的嵌套交叉验证。

外层 CV：5 折，评估泛化能力。
内层 CV：3 折，在训练集内部选择最优的（特征组合 + 分类器 + 超参数）。
"""
import numpy as np, json, time
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from pathlib import Path

RES_DIR = Path('/mnt/3M/chbmit-allchannels/per_patient_results')
OUT_DIR = Path('review_code/r1c3/results')
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTER = 5; INNER = 3

# --------------- 分类器 + 超参网格 ---------------
CLASSIFIERS = {
    'LR': (LogisticRegression(max_iter=2000), {'C': [0.01, 0.1, 1.0, 10.0, 100.0]}),
    'SVM': (SVC(probability=True), {'C': [0.1, 1.0, 10.0]}),
    'RF': (RandomForestClassifier(), {'n_estimators': [100, 200], 'max_depth': [5, 10, None]}),
    'KNN': (KNeighborsClassifier(), {'n_neighbors': [3, 5, 7]}),
    'GBDT': (GradientBoostingClassifier(), {'n_estimators': [100], 'max_depth': [3, 5], 'learning_rate': [0.05, 0.1]}),
}

# --------------- 特征组合 ---------------
BASE_DIR = RES_DIR

def load_features(pid, combo):
    """加载指定特征组合。D/S/T 各自独立加载，多组时水平拼接。"""
    parts = []
    if combo == 'ALL' or 'S' in combo: parts.append(np.load(BASE_DIR / pid / 'features_S.npy'))
    if combo == 'ALL' or 'T' in combo: parts.append(np.load(BASE_DIR / pid / 'features_T.npy'))
    if combo == 'ALL' or 'D' in combo: parts.append(np.load(BASE_DIR / pid / 'features_D.npy'))
    return np.hstack(parts)

COMBOS = ['S', 'T', 'D', 'S+T', 'S+D', 'T+D', 'ALL']

def nested_cv(pid):
    """对一个患者跑真正的嵌套 CV。"""
    y = np.load(BASE_DIR / pid / 'labels.npy')
    outer_cv = StratifiedKFold(n_splits=OUTER, shuffle=True, random_state=42)

    fold_accs = []  # 每折单独的外层测试准确率
    best_configs = []  # 每一折选出的最优配置

    for fold_i, (train_idx, test_idx) in enumerate(outer_cv.split(np.zeros(len(y)), y)):
        y_train, y_test = y[train_idx], y[test_idx]

        # ---------- 内层：在训练集上选最优组合 ----------
        best_score = -1
        best_clf = None
        best_combo_name = None

        for combo_name in COMBOS:
            X_all = load_features(pid, combo_name)
            X_tr = X_all[train_idx]

            for clf_name, (base_clf, param_grid) in CLASSIFIERS.items():
                try:
                    pipe = Pipeline([
                        ('scaler', StandardScaler()),
                        ('clf', base_clf)
                    ])
                    pg = {f'clf__{k}': v for k, v in param_grid.items()}
                    inner_cv = StratifiedKFold(n_splits=INNER, shuffle=True, random_state=42 + fold_i)
                    gs = GridSearchCV(pipe, pg, cv=inner_cv, scoring='accuracy', n_jobs=1)
                    gs.fit(X_tr, y_train)

                    if gs.best_score_ > best_score:
                        best_score = gs.best_score_
                        best_clf = gs.best_estimator_
                        best_combo_name = combo_name
                except Exception:
                    pass

        # ---------- 外层：在测试集上评估 ----------
        X_all = load_features(pid, best_combo_name)
        X_test = X_all[test_idx]

        # best_clf 是 Pipeline(scaler, clf)，内部自行 fit 训练集并 transform 测试集
        best_clf.fit(X_all[train_idx], y_train)
        y_pred = best_clf.predict(X_test)

        # 每折单独算准确率，最后取平均
        fold_acc = accuracy_score(y_test, y_pred)
        fold_accs.append(fold_acc)
        best_configs.append({'fold': fold_i, 'inner_best_score': round(best_score, 4),
                             'combo': best_combo_name, 'outer_acc': round(fold_acc, 4)})

    acc = np.mean(fold_accs)
    return acc, best_configs

def main():
    patients = sorted([d.name for d in RES_DIR.iterdir()
                       if d.is_dir() and (d / 'features_D.npy').exists()])
    print(f"R1C3 真正嵌套 CV: 外层{OUTER}折 / 内层{INNER}折")
    print(f"  内层搜索空间: {len(COMBOS)}特征组 × {len(CLASSIFIERS)}分类器 × 超参网格")
    print(f"  共 {len(patients)} 患者\n")

    results = []
    for pid in patients:
        t0 = time.time()
        acc, configs = nested_cv(pid)
        combos_used = [c['combo'] for c in configs]
        print(f"  {pid}: nested_acc={acc:.4f}  combos={combos_used}  [{time.time()-t0:.0f}s]", flush=True)
        results.append({'patient': pid, 'nested_acc': round(acc, 4), 'configs': configs})

    accs = [r['nested_acc'] for r in results]
    print(f"\n{'='*55}")
    print(f"  均值: {np.mean(accs):.4f}  标准差: {np.std(accs):.4f}")
    for r in results:
        print(f"  {r['patient']}: {r['nested_acc']:.4f}")
    print(f"  均值: {np.mean(accs):.4f}")

    out_path = OUT_DIR / 'nested_cv_full.json'
    with open(out_path, 'w') as f:
        json.dump({'summary': {'mean': round(float(np.mean(accs)), 4),
                               'std': round(float(np.std(accs)), 4)},
                   'per_patient': results}, f, indent=2, ensure_ascii=False)
    print(f"\n  saved: {out_path}")

if __name__ == '__main__':
    main()
