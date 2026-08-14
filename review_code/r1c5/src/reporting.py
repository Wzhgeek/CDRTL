# -*- coding: utf-8 -*-
"""CSV/JSON 报告。"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
from scipy.stats import wilcoxon


def save_metrics_csv(records: List[Dict], path: str, cols: List[str]):
    df = pd.DataFrame(records)
    existing = [c for c in cols if c in df.columns]
    remaining = [c for c in df.columns if c not in existing]
    df = df[existing + remaining]
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def save_summary(per_patient_df: pd.DataFrame, path: str):
    metric_cols = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "AUC"]
    rows = []
    for col in metric_cols:
        if col not in per_patient_df.columns: continue
        vals = per_patient_df[col].dropna().values
        if len(vals) == 0: continue
        rows.append({"metric": col, "mean": float(np.mean(vals)), "std": float(np.std(vals)),
                     "median": float(np.median(vals)), "q1": float(np.percentile(vals, 25)),
                     "q3": float(np.percentile(vals, 75)), "n_patients": len(vals)})
    pd.DataFrame(rows).to_csv(path, index=False)


def run_wilcoxon_comparison(set_results: List[Dict], cdrtl_results: pd.DataFrame, output_path: str):
    """患者级配对 Wilcoxon。"""
    set_df = pd.DataFrame([{"patient_id": r["patient_id"], **r["per_patient_metrics"]} for r in set_results])
    merged = set_df.merge(cdrtl_results, on="patient_id", how="inner", suffixes=("_SET", "_CDRTL"))
    merged.to_csv(output_path.replace(".csv", "_full.csv"), index=False)

    tests = []
    for metric in ["Accuracy", "Sensitivity", "Specificity", "F1", "AUC"]:
        col_s = f"{metric}_SET"; col_c = f"{metric}_CDRTL"
        if col_s not in merged.columns or col_c not in merged.columns: continue
        diff = merged[col_s].values - merged[col_c].values
        if len(diff) < 2: continue
        stat, p = wilcoxon(diff)
        tests.append({"metric": metric, "set_mean": float(merged[col_s].mean()),
                      "cdrtl_mean": float(merged[col_c].mean()),
                      "median_diff": float(np.median(diff)), "wilcoxon_stat": float(stat), "p_value": float(p)})
    pd.DataFrame(tests).to_csv(output_path, index=False)
    return tests


def save_run_metadata(meta: Dict, output_dir: str):
    p = Path(output_dir) / "run_metadata.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f: json.dump(meta, f, indent=2, default=str)
