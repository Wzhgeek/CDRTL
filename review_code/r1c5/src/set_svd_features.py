# -*- coding: utf-8 -*-
"""SET-SVD 特征提取：rank-10 SVD 压缩 → 230 维时间序列。"""

import os
import json
import hashlib
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple


def set_to_svd_features(
    T_set: np.ndarray,
    rank: int = 10,
    output_length: int = 230,
    log_transform: bool = True,
    normalize: str = "per_sample_zscore",
    eps: float = 1.0e-12,
) -> np.ndarray:
    """将 SET 复矩阵转换为固定长度的 1D 特征序列。

    Args:
        T_set: (n_freq, n_time) SET 复系数矩阵
        rank: SVD 保留的奇异值数量
        output_length: 输出序列的固定长度
        log_transform: 是否做 log1p 变换
        normalization: 归一化方式 ("per_sample_zscore") — 也接受 normalize 别名
        eps: 防零小量

    Returns:
        features: (output_length,) float32
    """
    # 1. 取幅值
    A = np.abs(T_set).astype(np.float64)

    # 2. SVD rank-k 近似
    k = min(rank, min(A.shape))
    try:
        U, s, Vh = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        # SVD 不收敛时返回全零特征
        return np.zeros(output_length, dtype=np.float32)

    # 截断到 rank-k
    A_k = (U[:, :k] * s[:k]) @ Vh[:k, :]

    # 3. 时间轴能量投影
    temporal_energy = np.sqrt(np.mean(np.square(A_k), axis=0))  # (n_time,)

    # 4. log 变换
    if log_transform:
        temporal_energy = np.log1p(temporal_energy)

    # 5. 线性插值到固定长度
    n_time = len(temporal_energy)
    if n_time != output_length:
        x_old = np.linspace(0, 1, n_time)
        x_new = np.linspace(0, 1, output_length)
        temporal_energy = np.interp(x_new, x_old, temporal_energy)

    # 6. 逐样本 z-score
    if normalize == "per_sample_zscore":
        mean_val = np.mean(temporal_energy)
        std_val = np.std(temporal_energy)
        if std_val > eps:
            temporal_energy = (temporal_energy - mean_val) / std_val
        else:
            temporal_energy = np.zeros_like(temporal_energy)

    # 7. 确保无 NaN/Inf
    temporal_energy = np.nan_to_num(temporal_energy, nan=0.0, posinf=0.0, neginf=0.0)

    return temporal_energy.astype(np.float32)


def extract_features_for_patient(
    x_data: np.ndarray,
    set_params: Optional[Dict] = None,
    svd_params: Optional[Dict] = None,
    cache_dir: Optional[str] = None,
    force_rebuild: bool = False,
) -> np.ndarray:
    """为单患者所有通道行提取 SET-SVD 特征。

    Args:
        x_data: (N_rows, 2560) EEG 数据
        set_params: SET 参数字典
        svd_params: SVD 参数字典
        cache_dir: 缓存目录
        force_rebuild: 是否强制重建

    Returns:
        features: (N_rows, 230) float32
    """
    set_params = set_params or {}
    svd_params = svd_params or {}

    rank = svd_params.get("rank", 10)
    output_length = svd_params.get("output_length", 230)
    log_transform = svd_params.get("log_transform", True)
    normalize = svd_params.get("normalization", "per_sample_zscore")
    eps_val = svd_params.get("eps", 1.0e-12)

    n_rows = x_data.shape[0]
    features = np.zeros((n_rows, output_length), dtype=np.float32)

    for i in range(n_rows):
        T_set, _, _ = compute_set_single(x_data[i], set_params)
        features[i] = set_to_svd_features(
            T_set, rank=rank, output_length=output_length,
            log_transform=log_transform, normalize=normalize, eps=eps_val,
        )

    if cache_dir:
        p = Path(cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.save(p / "features.npy", features)

    return features


def compute_set_single(
    x: np.ndarray,
    set_params: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对单个通道行计算 SET（用于批量提取时的独立调用）。"""
    from .set_transform import compute_set
    set_params = set_params or {}
    return compute_set(
        x,
        fs=set_params.get("fs", 256),
        window=set_params.get("window", "hann"),
        nperseg=set_params.get("nperseg", 128),
        noverlap=set_params.get("noverlap", 120),
        nfft=set_params.get("nfft", 256),
        fmin=set_params.get("fmin", 0.5),
        fmax=set_params.get("fmax", 70.0),
        frequency_tolerance_bins=set_params.get("frequency_tolerance_bins", 1.0),
        relative_amplitude_floor=set_params.get("relative_amplitude_floor", 1.0e-8),
        eps=set_params.get("eps", 1.0e-12),
    )
