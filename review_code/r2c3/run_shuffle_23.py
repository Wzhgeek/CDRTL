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
RES = Path('/mnt/3M/chbmit-allchannels/per_patient_results')
OUT = Path(__file__).parent / 'result_23'
OUT.mkdir(parents=True, exist_ok=True)
N_SCALES = 10
SEEDS = [12345, 777, 999, 42, 1, 2, 3, 4, 5, 6]
INIT_OFFSET = 1000
N_WORKERS = 8
JSON_PATH = OUT / 'shuffle_person_23.json'
TXT_PATH = OUT / 'shuffle_person_23_ci.txt'
CSV_PATH = OUT / 'shuffle_person_23.csv'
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


def process_patient(pid):
    t0 = time.time()
    x = np.load(DATA / pid / 'x_data.npy')
    labels = np.load(DATA / pid / 'y_labels.npy')
    sim_cfg = config.get('similarity', {})
    P = compute_similarity_matrix_2d(x, method=sim_cfg.get('method', 'pearson'),
                                     chunk_size=sim_cfg.get('chunk_size', 200),
                                     rbf_gamma=sim_cfg.get('rbf_gamma', 1.0), verbose=False)
    cb_real = cutoff_from_p(P, config)
    acc_orig = float(classify(lorenz_delta(cb_real, 0.42, 42, per_node=False), labels).mean())
    pid_int = int(pid[3:])
    shuf_accs = []
    for seed in SEEDS:
        P_shuf = shuffle_pearson_upper(P, seed)
        cb_shuf = cutoff_from_p(P_shuf, config)
        F = lorenz_delta(cb_shuf, 0.0, pid_int * 10 + SEEDS.index(seed), per_node=True)
        shuf_accs.append(float(classify(F, labels).mean()))
    shuf_mean = float(np.mean(shuf_accs))
    row = {'patient_id': pid,
           'original_coupled': round(acc_orig, 4),
           'shuffle_nocoupling_mean': round(shuf_mean, 4),
           'shuffle_nocoupling_std': round(float(np.std(shuf_accs)), 4),
           'drop': round(acc_orig - shuf_mean, 4)}
    for s, a in zip(SEEDS, shuf_accs):
        row[f'shuffle_seed{s}'] = round(a, 4)
    print(f"  {pid}: orig={acc_orig:.4f} shuf={shuf_mean:.4f}±{np.std(shuf_accs):.4f} "
          f"drop={row['drop']:+.4f} [{time.time()-t0:.0f}s]", flush=True)
    return row


def main():
    patients = sorted([d.name for d in RES.iterdir()
                       if d.is_dir() and (d / 'features_D.npy').exists()])
    print(f"R2C3 打乱 Pearson + 无耦合: {len(patients)} 患者 × {len(SEEDS)} seeds, "
          f"{N_WORKERS} workers", flush=True)
    t0_all = time.time()
    rows = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for row in ex.map(process_patient, patients):
            rows[row['patient_id']] = row
            with open(JSON_PATH, 'w') as f:
                json.dump({'patients': rows}, f, indent=2)
            print(f"    已增量保存 {len(rows)}/{len(patients)} 患者", flush=True)

    rng = np.random.RandomState(42)
    N_BOOT = 10000
    real = np.array([rows[p]['original_coupled'] for p in patients])
    shuf = np.array([rows[p]['shuffle_nocoupling_mean'] for p in patients])
    drop = real - shuf

    def boot(vals):
        means = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(N_BOOT)])
        return float(means.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    summary = {}
    lines = []
    lines.append('=' * 66)
    lines.append('  R2C3 连通性打乱检验（23 患者，患者级 95% bootstrap CI）')
    lines.append('=' * 66)
    for name, vals in [('original_coupled', real), ('shuffle_nocoupling', shuf), ('drop', drop)]:
        mean, lo, hi = boot(vals)
        summary[name] = {'mean': round(mean, 4), 'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4)}
        lines.append(f'  {name:<20}: {mean:.4f}  [CI {lo:.4f}, {hi:.4f}]')
    lines.append('')
    lines.append(f'  原始有耦合   均值: {summary["original_coupled"]["mean"]:.4f}  '
                 f'95% CI [{summary["original_coupled"]["ci_lo"]:.4f}, {summary["original_coupled"]["ci_hi"]:.4f}]')
    lines.append(f'  打乱 + 无耦合 均值: {summary["shuffle_nocoupling"]["mean"]:.4f}  '
                 f'95% CI [{summary["shuffle_nocoupling"]["ci_lo"]:.4f}, {summary["shuffle_nocoupling"]["ci_hi"]:.4f}]')
    lines.append(f'  下降幅度    : {summary["drop"]["mean"]:+.4f}  '
                 f'95% CI [{summary["drop"]["ci_lo"]:+.4f}, {summary["drop"]["ci_hi"]:+.4f}]')
    TXT_PATH.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))

    cols = ['patient_id', 'original_coupled', 'shuffle_nocoupling_mean',
            'shuffle_nocoupling_std', 'drop'] + [f'shuffle_seed{s}' for s in SEEDS]
    with open(CSV_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in patients:
            w.writerow(rows[p])

    with open(JSON_PATH, 'w') as f:
        json.dump({'patients': rows, 'summary': summary}, f, indent=2)

    print(f"\n  已保存: {JSON_PATH}")
    print(f"  已保存: {TXT_PATH}")
    print(f"  已保存: {CSV_PATH}")
    print(f"  总耗时 {time.time()-t0_all:.0f}s")


if __name__ == '__main__':
    main()
