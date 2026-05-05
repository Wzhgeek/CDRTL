# -*- coding: utf-8 -*-
# Author: 王梓涵 <wangzh011031@163.com>
"""CHB-MIT：summary 解析、窗口、采样、EDF 加载与通道展开为 (N*C, T)。"""

import os
import gc
import warnings
from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

import mne
import numpy as np

from .summary_parser import SummaryParser, PatientInfo
from .window_generator import WindowGenerator, WindowMeta, WindowSegment
from .sampler import BalancedSampler
from .preprocessor import COMMON_CHANNELS

try:
    from ..utils.console import (
        print_success,
        print_warning,
        print_error,
        print_info,
        create_progress,
        console
    )
except ImportError:
    from contextlib import contextmanager
    @contextmanager
    def create_progress():
        class DummyProgress:
            def add_task(self, *args, **kwargs): return 0
            def advance(self, *args, **kwargs): pass
        yield DummyProgress()
    def print_success(msg): print(f"[SUCCESS] {msg}")
    def print_warning(msg): print(f"[WARNING] {msg}")
    def print_error(msg): print(f"[ERROR] {msg}")
    def print_info(msg): print(f"[INFO] {msg}")


# 静默 MNE 日志
mne.set_log_level("ERROR")


def _load_single_window(args: Tuple[dict, Dict[str, Any]]) -> Tuple[Optional[np.ndarray], int, str, str]:
    """
    并行 worker：加载一个 WindowMeta 并返回 (C, T)。

    Args:
        args: (窗口字典, 配置字典)

    Returns:
        data: (C, T) float32 数组，如果失败则为 None
        label: 标签 (0/1)
        patient_id: 患者 ID
        error: 错误信息，空字符串表示成功
    """
    window_dict, config = args
    try:
        mne.set_log_level("ERROR")

        # 重建 WindowMeta
        if "segments" in window_dict and window_dict["segments"]:
            window_dict["segments"] = [
                WindowSegment(**{k: v for k, v in s.items() 
                               if k in WindowSegment.__init__.__code__.co_varnames})
                for s in window_dict["segments"]
            ]
        window = WindowMeta(**window_dict)

        target_channels = int(config["preprocessing"]["target_channels"])
        target_channel_names = COMMON_CHANNELS[:target_channels] if len(COMMON_CHANNELS) >= target_channels else COMMON_CHANNELS
        target_sfreq = float(config["preprocessing"]["sampling_rate"])

        raws = []
        for segment in window.segments:
            if not os.path.exists(segment.file_path):
                return None, window.label, window.patient_id, f"文件不存在: {segment.file_path}"

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw_seg = mne.io.read_raw_edf(segment.file_path, preload=False, verbose=False)

            file_duration = float(raw_seg.times[-1])
            if segment.start_sec >= file_duration:
                continue

            safe_end = min(segment.end_sec, file_duration)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw_seg.crop(tmin=segment.start_sec, tmax=safe_end)
                raw_seg.load_data()

            # 通道统一命名（处理 "-" vs " "）
            rename_map = {}
            available = set(raw_seg.ch_names)
            for ch in target_channel_names:
                if ch not in available:
                    ch_alt = ch.replace("-", " ")
                    if ch_alt in available:
                        rename_map[ch_alt] = ch
            if rename_map:
                try:
                    raw_seg.rename_channels(rename_map)
                except Exception:
                    pass

            # 补齐缺失通道
            available = set(raw_seg.ch_names)
            missing = [ch for ch in target_channel_names if ch not in available]
            if missing:
                try:
                    sfreq = float(raw_seg.info["sfreq"])
                    zeros = np.zeros((len(missing), raw_seg.n_times), dtype=np.float64)
                    info_missing = mne.create_info(
                        ch_names=missing, sfreq=sfreq, ch_types=["eeg"] * len(missing)
                    )
                    raw_missing = mne.io.RawArray(zeros, info_missing, verbose=False)
                    raw_seg.add_channels([raw_missing], force_update_info=True)
                except Exception:
                    pass

            # 固定顺序挑选通道
            try:
                raw_seg.pick_channels(target_channel_names, ordered=True)
            except Exception:
                picked = [ch for ch in target_channel_names if ch in raw_seg.ch_names]
                if picked:
                    raw_seg.pick_channels(picked, ordered=True)

            raws.append(raw_seg)

        if not raws:
            return None, window.label, window.patient_id, "没有成功加载任何数据片段"

        # 拼接片段
        if len(raws) > 1:
            try:
                raw = mne.concatenate_raws(raws, verbose=False)
            except ValueError as e:
                return None, window.label, window.patient_id, f"拼接失败: {str(e)}"
        else:
            raw = raws[0]

        # 滤波/陷波
        filter_config = config["preprocessing"]["filter"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw.filter(
                l_freq=filter_config["l_freq"],
                h_freq=filter_config["h_freq"],
                method="fir",
                fir_design="firwin",
                verbose=False,
            )
            raw.notch_filter(freqs=filter_config["notch_freq"], method="fir", verbose=False)

        # 重采样
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw.resample(sfreq=target_sfreq, npad="auto", verbose=False)

        data = raw.get_data()

        # 统一通道数
        current_c = int(data.shape[0])
        if current_c < target_channels:
            padding = np.zeros((target_channels - current_c, data.shape[1]), dtype=data.dtype)
            data = np.vstack([data, padding])
        elif current_c > target_channels:
            data = data[:target_channels, :]

        # per-channel zscore 归一化
        mean = np.mean(data, axis=1, keepdims=True)
        std = np.std(data, axis=1, keepdims=True)
        std = np.where(std == 0, 1, std)
        data = (data - mean) / std
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        return data, window.label, window.patient_id, ""
    except Exception as e:
        return None, int(window_dict.get("label", 0)), str(window_dict.get("patient_id", "")), f"处理错误: {str(e)}"


class CHBMITLoader:
    """
    CHB-MIT 数据集通道级样本加载器
    
    将多通道 EEG 窗口展开为单通道样本，适用于通道级特征分析。
    
    Attributes:
        config: 配置字典
        data_root: CHB-MIT 数据根目录
        n_workers: 并行工作进程数
        target_channels: 目标通道数
        time_points: 时间点数
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化加载器
        
        Args:
            config: 配置字典，需包含:
                - data.root_path: CHB-MIT 数据根目录
                - preprocessing.sampling_rate: 采样率
                - preprocessing.window_size: 窗口大小（秒）
                - preprocessing.target_channels: 目标通道数
        """
        self.config = config
        data_config = config.get("data", {})
        parallel_config = config.get("parallel", {})
        preprocess_config = config.get("preprocessing", {})

        self.data_root = data_config.get("root_path")
        self.n_workers = int(parallel_config.get("n_workers", 8))
        self.chunk_size = int(parallel_config.get("chunk_size", 10))

        self.sampling_rate = float(preprocess_config.get("sampling_rate", 256))
        self.window_size = float(preprocess_config.get("window_size", 10))
        self.target_channels = int(preprocess_config.get("target_channels", 18))
        self.time_points = int(round(self.window_size * self.sampling_rate))

    def get_patient_list(self) -> List[str]:
        """
        获取要处理的患者列表
        
        Returns:
            患者 ID 列表
        """
        data_config = self.config.get("data", {})
        patients_config = data_config.get("patients", "all")
        exclude_patients = data_config.get("exclude_patients", [])

        if patients_config == "all":
            # 扫描数据目录获取所有患者
            patients = []
            for item in os.listdir(self.data_root):
                if item.startswith("chb") and os.path.isdir(os.path.join(self.data_root, item)):
                    patients.append(item)
            patients.sort()
        else:
            patients = list(patients_config)

        # 排除指定患者
        patients = [p for p in patients if p not in exclude_patients]
        return patients

    def extract_all(
        self,
        output_dir: Optional[str] = None,
        batch_size: int = 50,
        show_progress: bool = True
    ) -> Tuple[str, str, str, str, int]:
        """
        执行完整的数据提取流程
        
        Args:
            output_dir: 输出目录
            batch_size: 批处理大小
            show_progress: 是否显示进度
            
        Returns:
            x_path: 数据文件路径
            y_path: 标签文件路径
            pid_path: 患者 ID 文件路径
            ch_path: 通道索引文件路径
            n_samples: 总样本数
        """
        if output_dir is None:
            output_dir = self.config.get("output", {}).get("base_dir", "/mnt/3M/chbmit-allchannels")
        os.makedirs(output_dir, exist_ok=True)

        # Step 1: 获取患者列表
        patients = self.get_patient_list()
        print_info(f"将处理 {len(patients)} 个患者")

        # Step 2: 解析患者信息
        summary_parser = SummaryParser(self.data_root)
        patient_infos: List[PatientInfo] = []
        for pid in patients:
            try:
                info = summary_parser.parse(pid)
                patient_infos.append(info)
                print_success(f"{pid}: {len(info.files)} 文件, {info.total_seizures} 次发作")
            except Exception as e:
                print_warning(f"解析 {pid} 失败: {e}")

        if not patient_infos:
            print_error("没有可用的患者数据")
            return "", "", "", "", 0

        # Step 3: 生成窗口元数据
        print_info("生成窗口元数据...")
        window_generator = WindowGenerator(self.config)
        all_windows = window_generator.generate_all(patient_infos)
        if not all_windows:
            print_error("没有生成任何窗口")
            return "", "", "", "", 0

        # Step 4: 按患者独立采样
        print_info("按患者平衡采样...")
        sampled_windows = self._sample_by_patient(all_windows)
        if not sampled_windows:
            print_error("采样后没有任何窗口")
            return "", "", "", "", 0

        # Step 5: 加载并展开通道
        print_info(f"加载数据并展开通道 ({len(sampled_windows)} 窗口)...")
        result = self._load_and_expand(sampled_windows, output_dir, batch_size, show_progress)

        return result

    def _sample_by_patient(self, all_windows: List[WindowMeta]) -> List[WindowMeta]:
        """按患者独立采样"""
        import random
        
        sampling_config = self.config.get("sampling", {})
        max_total_per_patient = int(sampling_config.get("max_total_samples", 500))
        seed = int(sampling_config.get("random_seed", 42))
        random.seed(seed)

        # 按患者分组
        patient_to_windows = defaultdict(list)
        for w in all_windows:
            patient_to_windows[w.patient_id].append(w)

        sampled_windows = []
        for pid in sorted(patient_to_windows.keys()):
            p_wins = patient_to_windows[pid]
            n_per_label = self._compute_windows_per_label(p_wins, max_total_per_patient)

            if n_per_label > 0:
                pre_wins = [w for w in p_wins if w.label == 1]
                int_wins = [w for w in p_wins if w.label == 0]

                p_sampled_pre = random.sample(pre_wins, min(n_per_label, len(pre_wins)))
                p_sampled_int = random.sample(int_wins, min(n_per_label, len(int_wins)))

                sampled_windows.extend(p_sampled_pre)
                sampled_windows.extend(p_sampled_int)

        return sampled_windows

    def _compute_windows_per_label(self, patient_windows: List[WindowMeta], max_total: int) -> int:
        """计算单患者每类应采多少窗口"""
        max_samples_per_label = max_total // 2
        max_windows_per_label = max_samples_per_label // self.target_channels

        pre_avail = sum(1 for w in patient_windows if w.label == 1)
        int_avail = sum(1 for w in patient_windows if w.label == 0)

        return min(pre_avail, int_avail, max_windows_per_label)

    def _load_and_expand(
        self,
        windows: List[WindowMeta],
        output_dir: str,
        batch_size: int,
        show_progress: bool
    ) -> Tuple[str, str, str, str, int]:
        """流式加载窗口并展开通道写盘"""
        x_path = os.path.join(output_dir, "x_data.npy")
        y_path = os.path.join(output_dir, "y_labels.npy")
        patient_ids_path = os.path.join(output_dir, "patient_ids.npy")
        channel_indices_path = os.path.join(output_dir, "channel_indices.npy")

        n_windows = len(windows)
        max_total_samples = n_windows * self.target_channels

        # 预分配临时文件
        tmp_x_path = os.path.join(output_dir, ".x_data_tmp.npy")
        X_mmap = np.lib.format.open_memmap(
            tmp_x_path, mode="w+", dtype=np.float32, shape=(max_total_samples, self.time_points)
        )
        y_buf = np.zeros((max_total_samples,), dtype=np.int32)
        pid_buf = np.empty((max_total_samples,), dtype=object)
        ch_buf = np.zeros((max_total_samples,), dtype=np.int16)

        errors: List[str] = []
        n_batches = (n_windows + batch_size - 1) // batch_size
        write_ptr = 0

        def _write_one_window(base_idx: int, data: np.ndarray, label: int, patient_id: str):
            nonlocal write_ptr
            if data.shape[1] >= self.time_points:
                data = data[:, :self.time_points]
            else:
                pad = np.zeros((data.shape[0], self.time_points - data.shape[1]), dtype=data.dtype)
                data = np.hstack([data, pad])

            X_mmap[base_idx:base_idx + self.target_channels] = data.astype(np.float32)
            y_buf[base_idx:base_idx + self.target_channels] = int(label)
            pid_buf[base_idx:base_idx + self.target_channels] = patient_id
            ch_buf[base_idx:base_idx + self.target_channels] = np.arange(self.target_channels, dtype=np.int16)

        if show_progress:
            with create_progress() as progress:
                task = progress.add_task("加载并展开通道", total=n_windows)
                for batch_idx in range(n_batches):
                    start = batch_idx * batch_size
                    end = min((batch_idx + 1) * batch_size, n_windows)
                    batch_windows = windows[start:end]

                    args_list = [(w.to_dict(), self.config) for w in batch_windows]
                    batch_results = []

                    with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
                        futures = {executor.submit(_load_single_window, args): i for i, args in enumerate(args_list)}
                        for future in as_completed(futures):
                            local_idx = futures[future]
                            try:
                                data, label, patient_id, err = future.result()
                                batch_results.append((local_idx, data, label, patient_id, err))
                            except Exception as e:
                                batch_results.append((local_idx, None, 0, "", f"Future 异常: {str(e)}"))

                    batch_results.sort(key=lambda x: x[0])
                    for _, data, label, patient_id, err in batch_results:
                        if err:
                            errors.append(err)
                        elif data is not None:
                            _write_one_window(write_ptr, data, label, patient_id)
                            write_ptr += self.target_channels
                        progress.advance(task)

                    X_mmap.flush()
                    gc.collect()
        else:
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min((batch_idx + 1) * batch_size, n_windows)
                batch_windows = windows[start:end]

                args_list = [(w.to_dict(), self.config) for w in batch_windows]
                batch_results = []

                with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
                    futures = {executor.submit(_load_single_window, args): i for i, args in enumerate(args_list)}
                    for future in as_completed(futures):
                        local_idx = futures[future]
                        try:
                            data, label, patient_id, err = future.result()
                            batch_results.append((local_idx, data, label, patient_id, err))
                        except Exception as e:
                            batch_results.append((local_idx, None, 0, "", f"Future 异常: {str(e)}"))

                batch_results.sort(key=lambda x: x[0])
                for _, data, label, patient_id, err in batch_results:
                    if err:
                        errors.append(err)
                    elif data is not None:
                        _write_one_window(write_ptr, data, label, patient_id)
                        write_ptr += self.target_channels
                X_mmap.flush()
                gc.collect()

        del X_mmap

        # 裁剪为真实样本数
        total_samples = int(write_ptr)
        if total_samples == 0:
            try:
                os.remove(tmp_x_path)
            except Exception:
                pass
            print_error("没有成功加载任何窗口数据")
            return "", "", "", "", 0

        X_final = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.float32, shape=(total_samples, self.time_points)
        )
        X_tmp = np.load(tmp_x_path, mmap_mode="r")
        X_final[:] = X_tmp[:total_samples]
        del X_final, X_tmp
        try:
            os.remove(tmp_x_path)
        except Exception:
            pass

        np.save(y_path, y_buf[:total_samples])
        np.save(patient_ids_path, pid_buf[:total_samples])
        np.save(channel_indices_path, ch_buf[:total_samples])

        if errors:
            print_warning(f"加载过程中有 {len(errors)} 个错误（前 5 条）：")
            for e in errors[:5]:
                print_warning(f"  {e}")

        print_success(f"数据写盘完成: N={total_samples}, T={self.time_points}")

        # 按患者保存独立文件
        if self.config.get("output", {}).get("save_per_patient", False):
            patients_dir = self.config.get("output", {}).get("patients_data_dir", 
                                                              os.path.join(output_dir, "patients_data"))
            self._save_per_patient_files(x_path, y_path, patient_ids_path, channel_indices_path, 
                                         patients_dir, total_samples)

        return x_path, y_path, patient_ids_path, channel_indices_path, total_samples

    def _save_per_patient_files(
        self, 
        x_path: str, 
        y_path: str, 
        pid_path: str, 
        ch_path: str, 
        save_dir: str, 
        total_samples: int
    ):
        """将大文件拆分为 per-patient 的独立文件夹"""
        print_info(f"按患者拆分数据到: {save_dir}")
        os.makedirs(save_dir, exist_ok=True)

        y_labels = np.load(y_path)
        p_ids = np.load(pid_path, allow_pickle=True)
        X_mmap = np.load(x_path, mmap_mode='r')

        unique_patients = np.unique(p_ids)

        with create_progress() as progress:
            task = progress.add_task("按患者拆分数据", total=len(unique_patients))

            for pid in unique_patients:
                pid_mask = (p_ids == pid)
                patient_indices = np.where(pid_mask)[0]

                if len(patient_indices) == 0:
                    progress.advance(task)
                    continue

                patient_dir = os.path.join(save_dir, str(pid))
                os.makedirs(patient_dir, exist_ok=True)

                X_patient = X_mmap[patient_indices]
                y_patient = y_labels[patient_indices]

                np.save(os.path.join(patient_dir, "x_data.npy"), X_patient.astype(np.float32))
                np.save(os.path.join(patient_dir, "y_labels.npy"), y_patient.astype(np.int32))

                progress.advance(task)

        print_success(f"所有患者数据已独立保存")

    def __repr__(self) -> str:
        return f"CHBMITLoader(data_root='{self.data_root}', target_channels={self.target_channels})"
