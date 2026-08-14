import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, sys, time, json, yaml, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/srv/New_eeg_code/3M')
from src.matrix.similarity import compute_similarity_matrix_2d
from src.matrix.graph_builder import filter_negative_correlations, apply_gaussian_kernel, partition_by_quantile, binarize_cutoff
from src.features.lorenz import simulate_lorenz_sparse, LorenzConfig, LorenzOscillator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

DATA = Path('/mnt/3M/chbmit-allchannels/patients_data')
OUT = Path(__file__).parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)
PID = 'chb01'
N_SCALES = 10
SEEDS = [12345, 777, 999, 42, 1, 2, 3, 4, 5, 6]
INIT_OFFSET = 1000
N_WORKERS = 8
JSON_PATH = OUT / 'shuffle_person.json'
TXT_PATH = OUT / 'shuffle_person_ci.txt'
CSV_PATH = OUT / 'shuffle_person.csv'
for p in [JSON_PATH, TXT_PATH, CSV_PATH]:
    if p.exists():
        p.unlink()

with open('/srv/New_eeg_code/3M/configs/per_patient.yaml') as f:
    config = yaml.safe_load(f)


def lorenz_delta(adj_10, coupling, init_seed, per_node=False):
    lcfg = LorenzConfig(coupling_strength=coupling, coupling_mode="xyz_all",
                        dt=0.01, total_steps=100, steady_steps=50)
    osc = LorenzOscillator(delta=10.0, gamma=60.0, beta=8.0 / 3.0, rk=0.0)
    n_scales, N, _ = adj_10.shape
    feat = np.zeros((N, n_scales * 6), dtype=np.float32)
    for s in range(n_scales):
        adj = adj_10[s]
        r = simulate_lorenz_sparse(adj, lcfg, osc, random_seed=init_seed + s)
        x = r['stats']['x']
        base = np.array([x['mean'], x['max'], x['min'], x['median'], x['var'], x['std']])
        col = s * 6
        for i in range(N):
            m = np.ones(N, dtype=bool); m[i] = False
            rseed = init_seed * 100000 + s * 100000 + i if per_node else init_seed + s
            rp = simulate_lorenz_sparse(adj[m][:, m], lcfg, osc, random_seed=rseed)
            xp = rp['stats']['x']
            pert = np.array([xp['mean'], xp['max'], xp['min'], xp['median'], xp['var'], xp['std']])
            feat[i, col:col + 6] = np.abs(base - pert)
    return feat


def classify(F, labels, cv_seed=42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cv_seed)
    return cross_val_score(LogisticRegression(max_iter=1000, C=1.0),
                           StandardScaler().fit_transform(F), labels, cv=skf)


def shuffle_pearson_upper(P, seed):
    N = P.shape[0]
    iu, ju = np.triu_indices(N, 1)
    vals = P[iu, ju].copy()
    rng = np.random.RandomState(seed)
    rng.shuffle(vals)
    P_shuf = P.copy()
    P_shuf[iu, ju] = vals
    P_shuf[ju, iu] = vals
    return P_shuf


def cutoff_from_p(P, config_dict):
    graph_cfg = config_dict.get('graph', {})
    A, _ = filter_negative_correlations(P)
    A_prime = apply_gaussian_kernel(A, exponent=graph_cfg.get('gaussian_exponent', 1))
    n_scales = graph_cfg.get('n_scales', 10)
    Cutoff_weight, thresholds, _ = partition_by_quantile(A_prime, k=n_scales)
    return binarize_cutoff(Cutoff_weight, thresholds)


def process_one(seed):
    if seed == 'orig':
        F = lorenz_delta(cb_real, coupling=0.42, init_seed=42)
        return 'orig', float(classify(F, labels, cv_seed=42).mean())
    P_shuf = shuffle_pearson_upper(P, seed)
    cb_shuf = cutoff_from_p(P_shuf, config)
    F = lorenz_delta(cb_shuf, coupling=0.0, init_seed=INIT_OFFSET + seed, per_node=True)
    return seed, float(classify(F, labels, cv_seed=42).mean())


def main():
    global P, cb_real, labels
    x = np.load(DATA / PID / 'x_data.npy')
    labels = np.load(DATA / PID / 'y_labels.npy')
    print(f"{PID}: x_data={x.shape}, labels={len(labels)}", flush=True)

    sim_cfg = config.get('similarity', {})
    P = compute_similarity_matrix_2d(x, method=sim_cfg.get('method', 'pearson'),
                                     chunk_size=sim_cfg.get('chunk_size', 200),
                                     rbf_gamma=sim_cfg.get('rbf_gamma', 1.0), verbose=False)
    cb_real = cutoff_from_p(P, config)

    results = {}

    def save(results):
        with open(JSON_PATH, 'w') as f:
            json.dump(results, f, indent=2)

    t0_all = time.time()
    tasks = ['orig'] + list(SEEDS)
    acc_orig = None
    shuf_accs = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for name, acc in ex.map(process_one, tasks):
            if name == 'orig':
                acc_orig = acc
                results['original_coupled'] = round(acc_orig, 4)
                print(f"  原始有耦合 = {acc_orig:.4f} ({time.time()-t0_all:.0f}s)", flush=True)
            else:
                shuf_accs.append(acc)
                results[f'shuffle_nocoupling_seed{name}'] = round(acc, 4)
                print(f"  打乱无耦合 seed={name} = {acc:.4f}", flush=True)
            save(results)

    shuf_arr = np.array(shuf_accs)
    mean = float(shuf_arr.mean())
    std = float(shuf_arr.std())
    results['shuffle_nocoupling_mean'] = round(mean, 4)
    results['shuffle_nocoupling_std'] = round(std, 4)
    results['drop'] = round(acc_orig - mean, 4)

    rng = np.random.RandomState(42)
    n_boot = 10000
    boot = np.array([rng.choice(shuf_arr, size=len(shuf_arr), replace=True).mean() for _ in range(n_boot)])
    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))
    results['shuffle_ci'] = {'mean': round(mean, 4), 'ci_lo': round(ci_lo, 4), 'ci_hi': round(ci_hi, 4)}
    save(results)

    lines = []
    lines.append('=' * 60)
    lines.append('  R2C3 连通性打乱检验（chb01）')
    lines.append('=' * 60)
    lines.append(f'  原始有耦合        : {acc_orig:.4f}')
    lines.append(f'  打乱 Pearson + 无耦合 : {mean:.4f} ± {std:.4f}')
    lines.append(f'    95% CI          : [{ci_lo:.4f}, {ci_hi:.4f}]')
    lines.append(f'  下降幅度          : {acc_orig - mean:+.4f}')
    TXT_PATH.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))

    row = {'patient_id': PID, 'original_coupled': results['original_coupled']}
    for seed in SEEDS:
        row[f'shuffle_seed{seed}'] = results[f'shuffle_nocoupling_seed{seed}']
    row['shuffle_nocoupling_mean'] = results['shuffle_nocoupling_mean']
    row['shuffle_nocoupling_std'] = results['shuffle_nocoupling_std']
    row['drop'] = results['drop']
    row['ci_lo'] = round(ci_lo, 4)
    row['ci_hi'] = round(ci_hi, 4)
    with open(CSV_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)

    print(f"\n  已保存: {JSON_PATH}")
    print(f"  已保存: {TXT_PATH}")
    print(f"  已保存: {CSV_PATH}")


if __name__ == '__main__':
    main()
