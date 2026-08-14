#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SET-SVD-1D-CNN Baseline CLI."""

import os, sys, json, time, yaml, argparse, subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

_project_root = Path(__file__).resolve().parent.parent.parent.parent
_review_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_review_root))


def resolve_path(path_str: str, base_dir: str) -> str:
    p = Path(path_str)
    return str(p) if p.is_absolute() else str(Path(base_dir) / p)


def parse_args():
    p = argparse.ArgumentParser(description="SET-SVD-1D-CNN Baseline")
    p.add_argument("--config", required=True)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--patients", default=None)
    p.add_argument("--folds", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-cdrtl", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    project_root = str(_project_root)

    if args.data_dir:
        config["data"]["patients_data_dir"] = args.data_dir
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir

    data_dir = config["data"]["patients_data_dir"]
    output_dir = resolve_path(config["output"]["output_dir"], project_root)
    cache_dir = resolve_path(config["output"]["cache_dir"], project_root)
    manifest_path = resolve_path(config["output"]["fold_manifest_path"], project_root)
    n_channels = config["data"].get("target_channels", 18)

    # Device
    from set_svd_1dcnn.src.training import _get_device, _set_seeds
    device = _get_device(args.device)
    train_cfg = config.get("training", {})
    _set_seeds(train_cfg.get("seed", 42), train_cfg.get("deterministic", True))
    print(f"Device: {device}")

    # Patient list
    data_p = Path(data_dir)
    all_patients = sorted([d.name for d in data_p.iterdir() if d.is_dir() and (d / "x_data.npy").exists()])
    exclude = set(config["data"].get("exclude_patients", []))
    all_patients = [p for p in all_patients if p not in exclude]
    if args.patients and args.patients != "all":
        patients = [p for p in args.patients.split(",") if p in all_patients]
    else:
        patients = all_patients

    selected_folds = None
    if args.folds:
        selected_folds = set(int(f) for f in args.folds.split(","))

    print(f"Patients: {patients}")

    # Dry run: SET validation + 1 sample shape check
    if args.dry_run:
        print("\n=== SET Sinusoid Validation ===")
        from set_svd_1dcnn.src.set_transform import validate_set_with_sinusoid
        vr = validate_set_with_sinusoid()
        for k, v in vr.items(): print(f"  {k}: {v}")
        assert vr["all_finite"] and vr["max_freq_near_10hz"] and vr["set_sparser_than_stft"] and vr["reproducible"], \
            "SET validation FAILED"

        print("\n=== Feature Shape Check (chb01, first row) ===")
        from set_svd_1dcnn.src.set_transform import compute_set
        from set_svd_1dcnn.src.set_svd_features import set_to_svd_features
        x = np.load(os.path.join(data_dir, "chb01", "x_data.npy"), mmap_mode="r")
        T_set, f, t = compute_set(x[0], **config.get("set", {}))
        feat = set_to_svd_features(T_set, **config.get("svd", {}))
        print(f"  SET shape: {T_set.shape}, freq range: {f[0]:.1f}-{f[-1]:.1f} Hz, time bins: {len(t)}")
        print(f"  Feature shape: {feat.shape}, dtype: {feat.dtype}, finite: {np.all(np.isfinite(feat))}")

        from set_svd_1dcnn.src.model import SETSVD1DCNN
        import torch
        model = SETSVD1DCNN(**config.get("model", {}))
        x_in = torch.randn(4, 1, 230)
        out = model(x_in)
        print(f"  Model forward: {x_in.shape} -> {out.shape}, params: {model.num_parameters:,}")
        print("\nDry run complete.")
        return

    # Generate fold manifest
    print("\n=== Fold Manifest ===")
    from set_svd_1dcnn.src.folds import generate_manifest_all_patients, load_manifest
    if not os.path.exists(manifest_path):
        manifest = generate_manifest_all_patients(data_dir, patients, manifest_path)
        print(f"  Generated: {manifest_path}")
    else:
        manifest = load_manifest(manifest_path)
        print(f"  Loaded: {manifest_path}")
    print(f"  Rows: {len(manifest)}, patients: {manifest['patient_id'].nunique()}")

    # Train
    print("\n=== Training ===")
    import torch
    from set_svd_1dcnn.src.set_transform import compute_set
    from set_svd_1dcnn.src.set_svd_features import set_to_svd_features
    from set_svd_1dcnn.src.model import SETSVD1DCNN
    from set_svd_1dcnn.src.training import run_patient_folds
    from set_svd_1dcnn.src.reporting import save_metrics_csv, save_summary, save_run_metadata

    set_params = config.get("set", {})
    svd_params = config.get("svd", {})
    model_cfg = config.get("model", {})

    all_patient_results = []

    for pid in patients:
        print(f"\n--- {pid} ---")
        p_dir = Path(data_dir) / pid
        x_data = np.load(p_dir / "x_data.npy", mmap_mode="r")
        y_data = np.load(p_dir / "y_labels.npy")

        # Resume check
        folds_to_run = list(range(5))
        if selected_folds is not None:
            folds_to_run = [f for f in folds_to_run if f in selected_folds]

        oof_path = os.path.join(output_dir, "oof_predictions.csv")
        if args.resume and os.path.exists(oof_path):
            existing = pd.read_csv(oof_path)
            existing_pat = existing[existing["patient_id"] == pid]
            completed = set(existing_pat["fold"].unique())
            folds_to_run = [f for f in folds_to_run if f not in completed]
            if not folds_to_run:
                print(f"  All folds completed -- skipping")
                continue

        # Compute features (or load from cache)
        pat_cache = os.path.join(cache_dir, pid)
        feat_path = os.path.join(pat_cache, "features.npy")
        if not args.rebuild_cache and os.path.exists(feat_path):
            features = np.load(feat_path)
        else:
            features = np.zeros((x_data.shape[0], 230), dtype=np.float32)
            for i in range(x_data.shape[0]):
                T_set, _, _ = compute_set(x_data[i], **set_params)
                features[i] = set_to_svd_features(T_set, **svd_params)
            Path(pat_cache).mkdir(parents=True, exist_ok=True)
            np.save(feat_path, features)
            np.save(os.path.join(pat_cache, "labels.npy"), y_data)
        print(f"  Features: {features.shape}")

        pat_manifest = manifest[manifest["patient_id"] == pid]

        def model_factory():
            return SETSVD1DCNN(**model_cfg)

        result = run_patient_folds(
            model_factory, features, y_data, pat_manifest,
            config, device, folds_to_run=folds_to_run,
        )
        result["patient_id"] = pid
        all_patient_results.append(result)

        # Save fold metrics
        for fm in result["fold_metrics"]:
            fm["patient_id"] = pid
        save_metrics_csv(result["fold_metrics"], os.path.join(output_dir, "fold_metrics.csv"),
                         ["patient_id", "fold", "n_train", "n_test", "best_epoch",
                          "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "AUC"])

        # Save OOF
        oof_df = pd.DataFrame(result["oof_predictions"])
        oof_df["patient_id"] = pid
        cols = ["patient_id", "row_id", "window_id", "channel_id", "fold", "y_true", "y_probability", "y_pred"]
        write_header = not os.path.exists(oof_path)
        oof_df[cols].to_csv(oof_path, mode="a", header=write_header, index=False)

        print(f"  Acc={result['per_patient_metrics']['Accuracy']:.4f}, AUC={result['per_patient_metrics']['AUC']:.4f}")

    # Summary
    print("\n=== Summary ===")
    pp_records = [{"patient_id": r["patient_id"], "n_channel_samples": r["n_channel_samples"], **r["per_patient_metrics"]} for r in all_patient_results]
    pp_path = os.path.join(output_dir, "per_patient_metrics.csv")
    cols = ["patient_id", "n_channel_samples", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "AUC"]
    save_metrics_csv(pp_records, pp_path, cols)
    pp_df = pd.read_csv(pp_path)
    save_summary(pp_df, os.path.join(output_dir, "summary_metrics.csv"))
    print(pp_df[["patient_id", "Accuracy", "AUC"]].to_string(index=False))

    # CDRTL comparison
    if not args.skip_cdrtl:
        print("\n=== CDRTL Comparison ===")
        from src.pipeline.patient_pipeline import load_patient_feature_bundle, build_feature_group_masks
        from src.classification.models import get_models
        from sklearn.preprocessing import StandardScaler
        from sklearn.base import clone
        from set_svd_1dcnn.src.metrics import compute_binary_metrics

        with open("configs/per_patient.yaml") as f:
            cdrtl_config = yaml.safe_load(f)
        cdrtl_models = get_models(42)
        cdrtl_records = []

        for pid in patients:
            try:
                bundle = load_patient_feature_bundle(Path(f"/mnt/3M/chbmit-allchannels/per_patient_results/{pid}"), cdrtl_config)
                masks = build_feature_group_masks(bundle.features.shape[1], cdrtl_config, bundle.feature_dims)
                combined = np.zeros(bundle.features.shape[1], dtype=bool)
                for c in ["S", "T", "D"]:
                    if c in masks: combined |= masks[c]
                X = bundle.features[:, combined]
                y = bundle.labels
                pat_manifest = manifest[manifest["patient_id"] == pid]

                oof_recs = []
                for fold_idx in range(5):
                    test_mask = pat_manifest["fold"].values == fold_idx
                    train_mask = ~test_mask
                    scaler = StandardScaler()
                    X_train = scaler.fit_transform(X[train_mask])
                    X_test = scaler.transform(X[test_mask])
                    clf = clone(cdrtl_models["LR"])
                    clf.fit(X_train, y[train_mask])
                    y_prob = clf.predict_proba(X_test)[:, 1]
                    test_rows = pat_manifest[test_mask]
                    for j, (_, row) in enumerate(test_rows.iterrows()):
                        oof_recs.append({"y_true": int(row["label"]), "y_probability": float(y_prob[j])})
                yt = np.array([r["y_true"] for r in oof_recs])
                yp = np.array([r["y_probability"] for r in oof_recs])
                m = compute_binary_metrics(yt, yp)
                cdrtl_records.append({"patient_id": pid, **{f"CDRTL_{k}": v for k, v in m.items()}})
            except Exception as e:
                print(f"  {pid} CDRTL error: {e}")

        cdrtl_df = pd.DataFrame(cdrtl_records)
        from set_svd_1dcnn.src.reporting import run_wilcoxon_comparison
        tests = run_wilcoxon_comparison(all_patient_results, cdrtl_df,
                                        os.path.join(output_dir, "statistical_tests.csv"))
        print("\n  Wilcoxon tests:")
        for t in tests:
            print(f"    {t['metric']}: SET={t['set_mean']:.4f}, CDRTL={t['cdrtl_mean']:.4f}, p={t['p_value']:.6f}")

    # Metadata
    print("\n=== Metadata ===")
    save_run_metadata({
        "data_dir": data_dir, "output_dir": output_dir,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip(),
        "command": " ".join(sys.argv), "config": config,
        "python_version": sys.version, "torch_version": torch.__version__,
        "device": str(device), "start_time": datetime.now().isoformat(),
    }, output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
