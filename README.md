# CDRTL：Chaotic Dynamics-Regulated Topological Learning for Seizure Prediction


Epileptic seizures arise from complex, nonlinear interactions within brain networks, yet reliable prediction from electroencephalography (EEG) remains challenging due to the nonstationary and heterogeneous nature of neural dynamics. While machine learning and topological data analysis, particularly persistent homology, have advanced this field, existing methods typically analyze EEG data as static or weakly time-dependent snapshots. Consequently, they overlook the intrinsic chaotic dynamics of neural oscillators and lack the geometric sensitivity required to capture the hierarchical, localized evolution of the epileptogenic zone. To address these fundamental limitations, we propose chaotic dynamics-regulated topological learning (CDRTL), a framework that unifies chaotic dynamics, multiscale algebraic topology, and local network differentiation. Specifically, we first partition EEG signals into discrete functional subnetworks based on correlation strengths, effectively capturing the brain’s multi-scale connectivity from strongly coupled pathological hubs to desynchronized global networks. By modeling each node as a Lorenz oscillator, we explicitly embed the underlying chaotic signal dynamics into the network architecture. We then apply the persistent Laplacian to simultaneously extract topological invariants and geometric shape evolution through harmonic and non-harmonic spectral analysis. Additionally, we implement a node-removal topological differentiation strategy to isolate specific, localized neural contributions. Validated on the benchmark CHB-MIT database, CDRTL fuses these multiscale dynamical, topological, and geometric features to successfully distinguish preictal states from interictal periods. Our approach provides an expressive representation of pre-seizure brain states, offering a robust and principled paradigm for epilepsy monitoring and prediction.


---

## Methods

Overview of modules and data flow:
![](Figures/fig1.png)

---

## How to use

- **Python** 3.10+ (Ubuntu 22.04)
- **Dependencies**: from the repository root,

```bash
pip install -r requirements.txt
```

Optional: use a conda env with Python 3.10+, then run the same command.

---

## Run

Run commands from the repository root. Before running, update the dataset and output paths in the corresponding YAML files under `configs/`.

Main CHB-MIT workflow:

```bash
python -m src.scripts.extract_chbmit --config configs/data_extraction/chbmit.yaml
python -m src.scripts.generate_matrices --config configs/matrix_generation.yaml
python -m src.scripts.extract_features --config configs/feature_extraction.yaml
python -m src.scripts.run_patient_analysis --config configs/per_patient.yaml
```

Optional analysis scripts:

```bash
python -m src.scripts.run_ablation --config configs/ablation.yaml
python -m src.scripts.run_scale_ablation --config configs/scale_ablation.yaml
python -m src.scripts.run_coupling_scale_ablation --config configs/coupling_scale_ablation.yaml
python -m src.scripts.run_noise_robustness --config configs/noise_robustness.yaml
python -m src.scripts.run_consensus_analysis --config configs/consensus_analysis.yaml
```

---


