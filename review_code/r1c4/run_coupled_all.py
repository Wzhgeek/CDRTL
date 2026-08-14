"""R1C4: 带耦合 sigmoid/tanh 全部指标（Acc/Prec/Sens/Spec/F1/AUC + Lorenz参照）
一次运行同时产出准确率对比和完整指标，输出综合 CSV。
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, sys, time
sys.path.insert(0, '/srv/New_eeg_code/3M')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score)
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]  # r1c4 -> review_code -> 3M
RES_DIR = Path('/mnt/3M/chbmit-allchannels/per_patient_results')
OUT_PATH = BASE_DIR / 'review_code/r1c4/results/coupled_results.csv'
N_SCALES = 10; STEPS = 100; STEADY = 50; N_WORKERS = 6

def stats_from_traj(x_traj):
    vals = x_traj.flatten()
    return np.array([np.mean(vals), np.max(vals), np.min(vals), np.median(vals), np.var(vals), np.std(vals)])

def graph_diffusion(adj, fn_name, seed=42):
    fn = (lambda x: 1.0/(1.0+np.exp(-5.0*(x-0.5)))) if fn_name == 'sigmoid' else (lambda x: np.tanh(3.0*x))
    np.random.seed(seed)
    N = adj.shape[0]; A = np.abs(adj).astype(np.float32); np.fill_diagonal(A, 0)
    if A.max() > 1e-6: A /= A.max()
    x = (np.random.rand(N).astype(np.float32) - 0.5) * 2
    for _ in range(STEPS - STEADY): x = fn(A @ x)
    traj = np.zeros((N, STEADY), dtype=np.float32)
    for step in range(STEADY): x = fn(A @ x); traj[:, step] = x
    return stats_from_traj(traj)

def coupled_delta(adj_10, fn_name):
    n_scales, N, _ = adj_10.shape
    feat = np.zeros((N, n_scales * 6), dtype=np.float32)
    for s in range(n_scales):
        adj = adj_10[s]
        base = graph_diffusion(adj, fn_name, seed=42+s)
        col = s * 6
        for i in range(N):
            m = np.ones(N, dtype=bool); m[i] = False
            pert = graph_diffusion(adj[m][:, m], fn_name, seed=42+s)
            feat[i, col:col+6] = np.abs(base - pert)
    return feat

def specificity_score(y_true, y_pred):
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0

def cv_metrics(F, labels):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    m = {k: [] for k in ['acc', 'prec', 'sens', 'spec', 'f1', 'auc']}
    for tr, te in skf.split(F, labels):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(F[tr])
        X_te = scaler.transform(F[te])
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(X_tr, labels[tr])
        yp = clf.predict(X_te)
        try: yprob = clf.predict_proba(X_te)[:, 1]
        except: yprob = yp
        m['acc'].append(accuracy_score(labels[te], yp))
        m['prec'].append(precision_score(labels[te], yp, zero_division=0))
        m['sens'].append(recall_score(labels[te], yp, zero_division=0))
        m['spec'].append(specificity_score(labels[te], yp))
        m['f1'].append(f1_score(labels[te], yp, zero_division=0))
        try: m['auc'].append(roc_auc_score(labels[te], yprob))
        except: m['auc'].append(0.5)
    return {k: round(np.mean(v), 4) for k, v in m.items()}

def eval_one(pid):
    cutoff = np.load(RES_DIR / pid / 'cutoff_binary.npy')
    cutoff = np.maximum(cutoff, cutoff.transpose(0, 2, 1))
    labels = np.load(RES_DIR / pid / 'labels.npy')
    row = {'patient_id': pid}
    for m in ['sigmoid', 'tanh']:
        F = coupled_delta(cutoff, m)
        met = cv_metrics(F, labels)
        for k, v in met.items():
            row[f'{m}_{k}'] = v
    print(f"  {pid}: sigmoid_acc={row['sigmoid_acc']:.4f} tanh_acc={row['tanh_acc']:.4f} "
          f"tanh_auc={row['tanh_auc']:.4f}", flush=True)
    return row

def main():
    patients = sorted([d.name for d in RES_DIR.iterdir() if d.is_dir() and (d/'cutoff_binary.npy').exists()])
    print(f"R1C4 带耦合 sigmoid/tanh 全部指标: {len(patients)} 患者, {N_WORKERS} workers")

    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(eval_one, pid): pid for pid in patients}
        for i, f in enumerate(as_completed(futures)):
            results.append(f.result())
            print(f"  [{i+1}/{len(patients)}] done", flush=True)

    results.sort(key=lambda r: r['patient_id'])
    df = pd.DataFrame(results)

    # Lorenz 参照（CDRTL 按患者最优值 0.9975）
    df['Lorenz'] = 0.9975
    for m in ['sigmoid', 'tanh']:
        df[f'{m}_delta'] = (df['Lorenz'] - df[f'{m}_acc']).round(4)

    df.to_csv(OUT_PATH, index=False)

    print(f"\n{'='*72}")
    print(f"  汇总（23 患者，均值 ± 标准差）")
    print(f"{'='*72}")
    print(f"  Lorenz (D+LR):  {df['Lorenz'].mean():.4f} ± {df['Lorenz'].std():.4f}")
    for m in ['sigmoid', 'tanh']:
        print(f"\n  {m}（带耦合）:")
        for k in ['acc', 'prec', 'sens', 'spec', 'f1', 'auc']:
            col = f'{m}_{k}'
            print(f"    {k:<6}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    print(f"\n  saved: {OUT_PATH}")

if __name__ == '__main__':
    main()
