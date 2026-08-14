# -*- coding: utf-8 -*-
"""SET (Synchroextracting Transform) 的 Python/NumPy/SciPy 实现。

基于 Yu et al. (2017) "Synchroextracting Transform" IEEE TIE 的定义：
1. 计算 STFT G(f,t)
2. 从相位沿时间方向的梯度估计瞬时频率 f_hat(f,t)
3. 只保留 |f_hat(f,t) - f| <= tolerance * delta_f 的系数
4. 抑制幅值过低的噪声区域

参考：STFATool (https://github.com/yugang-2010/STFATool) 的 MATLAB/Python 实现，
但本实现使用 scipy.signal.stft + 相位梯度方法，与计划中描述的方案一致。
"""

import numpy as np
from scipy.signal import stft
from typing import Tuple, Optional


def compute_set(
    x: np.ndarray,
    fs: float = 256.0,
    window: str = "hann",
    nperseg: int = 128,
    noverlap: int = 120,
    nfft: int = 256,
    fmin: float = 0.5,
    fmax: float = 70.0,
    frequency_tolerance_bins: float = 1.0,
    relative_amplitude_floor: float = 1.0e-8,
    eps: float = 1.0e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算单通道信号的 SET 时频表示。

    Args:
        x: 1D 信号 (T,)
        fs: 采样率 (Hz)
        window: scipy STFT 窗函数名
        nperseg: 每段采样点数
        noverlap: 重叠点数
        nfft: FFT 点数
        fmin: 最低保留频率 (Hz)
        fmax: 最高保留频率 (Hz)
        frequency_tolerance_bins: 瞬时频率匹配容差 (frequency bin 数量)
        relative_amplitude_floor: 相对幅值阈值
        eps: 防零小量

    Returns:
        T_set: (n_freq, n_time) SET 复系数矩阵
        frequencies: (n_freq,) 保留的频率 bin (Hz)
        times: (n_time,) 时间 bin (s)
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if len(x) == 0:
        raise ValueError("输入信号不能为空")

    # 全零信号 → 直接返回零矩阵
    max_abs = np.max(np.abs(x))
    if max_abs <= eps:
        f, t, _ = stft(
            np.zeros_like(x), fs=fs, window=window,
            nperseg=nperseg, noverlap=noverlap, nfft=nfft,
            boundary=None, padded=False, return_onesided=True,
        )
        freq_mask = (f >= fmin) & (f <= fmax)
        T_set = np.zeros((np.sum(freq_mask), len(t)), dtype=np.complex128)
        return T_set, f[freq_mask].astype(np.float32), t.astype(np.float32)

    # 1. 计算 STFT，包含相位信息
    f, t, G = stft(
        x, fs=fs, window=window,
        nperseg=nperseg, noverlap=noverlap, nfft=nfft,
        boundary=None, padded=False, return_onesided=True,
    )
    # G: (n_freq_all, n_time)

    # 2. 从相位梯度估计瞬时频率
    #    使用 np.unwrap 沿时间轴展开相位，再求数值梯度
    phase = np.unwrap(np.angle(G), axis=1)         # (n_freq_all, n_time)
    dphase_dt = np.gradient(phase, t, axis=1)       # (n_freq_all, n_time)
    f_hat = dphase_dt / (2.0 * np.pi)               # Hz

    # 3. 构建 SET 提取掩码
    amplitude = np.abs(G)
    amplitude_max = np.max(amplitude)
    if amplitude_max <= eps:
        # 数值退化：返回全零
        freq_mask = (f >= fmin) & (f <= fmax)
        T_set = np.zeros((np.sum(freq_mask), len(t)), dtype=np.complex128)
        return T_set, f[freq_mask].astype(np.float32), t.astype(np.float32)

    # 幅值掩码：只保留幅值不低于 relative_amplitude_floor * max(|G|) 的点
    valid_amp = amplitude >= relative_amplitude_floor * amplitude_max

    # 频率匹配掩码：瞬时频率必须落在当前频率 bin 的容差范围内
    delta_f = f[1] - f[0]  # 频率分辨率
    f_bin = f[:, None]     # (n_freq_all, 1) 广播到 (n_freq_all, n_time)
    seo_mask = np.abs(f_hat - f_bin) <= frequency_tolerance_bins * delta_f

    # 合成掩码
    mask = valid_amp & seo_mask

    # 4. 应用掩码
    T_set_full = np.where(mask, G, 0.0 + 0.0j)

    # 5. 频率筛选
    freq_mask = (f >= fmin) & (f <= fmax)
    T_set = T_set_full[freq_mask, :]
    frequencies = f[freq_mask].astype(np.float32)
    times = t.astype(np.float32)

    return T_set, frequencies, times


def validate_set_with_sinusoid() -> dict:
    """用 10 Hz 正弦波验证 SET 实现的正确性。

    验证项：
    1. SET 输出全部为有限数
    2. 最大能量频率位于 10 Hz 附近一个 bin 内
    3. SET 非零系数比例小于原始 STFT
    4. 重复运行结果一致
    """
    fs = 256.0
    duration = 10.0
    t = np.arange(0, duration, 1.0 / fs)
    x = np.sin(2.0 * np.pi * 10.0 * t).astype(np.float64)

    # Run twice for reproducibility check
    T1, f1, t1 = compute_set(x, fs=fs)
    T2, f2, t2 = compute_set(x, fs=fs)

    results = {}

    # Check 1: finite
    results["all_finite"] = bool(np.all(np.isfinite(T1)))

    # Check 2: max energy near 10 Hz
    energy = np.sum(np.abs(T1), axis=1)
    max_freq = float(f1[np.argmax(energy)])
    delta_f = float(f1[1] - f1[0])
    results["max_freq_near_10hz"] = abs(max_freq - 10.0) <= delta_f * 1.5
    results["max_freq_actual"] = max_freq

    # Check 3: SET sparser than STFT
    # Compute STFT for comparison
    f_stft, _, G = stft(
        x, fs=fs, window="hann", nperseg=128, noverlap=120, nfft=256,
        boundary=None, padded=False, return_onesided=True,
    )
    stft_nonzero = np.sum(np.abs(G) > 1e-12)
    set_nonzero = np.sum(np.abs(T1) > 1e-12)
    results["set_sparser_than_stft"] = set_nonzero < stft_nonzero
    results["stft_nonzero"] = int(stft_nonzero)
    results["set_nonzero"] = int(set_nonzero)

    # Check 4: reproducible
    results["reproducible"] = bool(np.allclose(T1, T2))

    return results
