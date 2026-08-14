# -*- coding: utf-8 -*-
"""Group-aware 5-fold CV: 按 window_id 分组，通道行为预测单元。"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple
from sklearn.model_selection import StratifiedGroupKFold


def generate_channel_fold_manifest(
    x_data_path: str,
    y_labels_path: str,
    patient_id: str,
    n_splits: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """为单患者生成通道级 group-aware fold manifest。

    Args:
        x_data_path: x_data.npy 路径
        y_labels_path: y_labels.npy 路径
        patient_id: 患者 ID
        n_splits: 折数
        random_seed: 随机种子

    Returns:
        DataFrame: [patient_id, row_id, window_id, channel_id, label, fold]
    """
    x_data = np.load(x_data_path, mmap_mode="r")
    y_labels = np.load(y_labels_path)

    n_rows = x_data.shape[0]
    n_channels = 18
    assert n_rows % n_channels == 0

    row_id = np.arange(n_rows, dtype=np.int64)
    window_id = row_id // n_channels
    channel_id = row_id % n_channels

    # 验证标签一致性
    y_matrix = y_labels.reshape(-1, n_channels)
    assert np.all(y_matrix == y_matrix[:, :1]), "同一窗口标签不一致"

    # Group-aware stratified fold
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = np.full(n_rows, -1, dtype=np.int32)
    for fold_idx, (_, test_idx) in enumerate(cv.split(np.zeros(n_rows), y_labels, groups=window_id)):
        folds[test_idx] = fold_idx

    assert np.all(folds >= 0), "存在未分配的通道行"
    # 验证无窗口泄漏
    for fold_idx in range(n_splits):
        train_mask = folds != fold_idx
        test_mask = folds == fold_idx
        assert set(window_id[train_mask]).isdisjoint(set(window_id[test_mask])), \
            f"Fold {fold_idx}: 窗口泄漏"

    records = []
    for i in range(n_rows):
        records.append({
            "patient_id": patient_id,
            "row_id": int(row_id[i]),
            "window_id": int(window_id[i]),
            "channel_id": int(channel_id[i]),
            "label": int(y_labels[i]),
            "fold": int(folds[i]),
        })
    return pd.DataFrame(records)


def generate_manifest_all_patients(
    data_dir: str,
    patients: List[str],
    output_path: str,
    n_splits: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """为所有患者生成共享 fold manifest。"""
    all_dfs = []
    for pid in patients:
        p_dir = Path(data_dir) / pid
        df = generate_channel_fold_manifest(
            str(p_dir / "x_data.npy"),
            str(p_dir / "y_labels.npy"),
            pid, n_splits, random_seed,
        )
        all_dfs.append(df)
    manifest = pd.concat(all_dfs, ignore_index=True)
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(p, index=False)
    return manifest


def load_manifest(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
