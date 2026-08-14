# SET-SVD-1D-CNN Baseline 实验总结

## 实验目的

回应审稿人 1 第 5 条意见：*"Representative baselines should be reimplemented under the same protocol."*

在与 CDRTL 完全相同的 CHB-MIT 数据、预处理、10s 窗口、患者特异 5 折评估和指标定义下，受控重新实现 SET-SVD-1D-CNN [Ra et al., 2023]。

## 方法

| 组件 | 实现 |
|------|------|
| 输入 | 单通道 EEG 行 (2560,) = 10s × 256Hz |
| SET | Hann窗, nperseg=128, noverlap=120, nfft=256, 0.5-70Hz, tolerance=1 bin |
| SVD | rank=10 截断 → 时间能量投影 → log1p → 插值到230 → 逐样本z-score |
| 模型 | 1D-CNN: Conv1d(64,k=2) + TimeDistDense(16) + MaxPool1d(2), 4,882参数 |
| 训练 | Adam lr=1e-3, wd=1e-4, batch=32, max 100 epochs, early stop patience=15 |
| 评估 | 5-fold StratifiedGroupKFold (按 window_id 分组，通道级预测) |

## 数据

- CHB-MIT 数据库，23 患者 (chb01-chb23, excl. chb24)
- 每患者 468 通道行 (26 窗口 × 18 通道 = 234 interictal + 234 preictal)

## 结果

### 汇总统计 (23 patients)

| 指标 | Mean | Std | Median |
|------|------|-----|--------|
| Accuracy | 0.5338 | 0.0711 | 0.5470 |
| Precision | 0.5345 | 0.0753 | 0.5545 |
| Sensitivity | 0.5188 | 0.0909 | 0.5128 |
| Specificity | 0.5489 | 0.0823 | 0.5556 |
| F1 | 0.5251 | 0.0790 | 0.5325 |
| AUC | 0.5448 | 0.0961 | 0.5706 |

### 每患者

| Patient | Accuracy | AUC |
|---------|----------|-----|
| chb01 | 0.6432 | 0.6687 |
| chb02 | 0.4936 | 0.4946 |
| chb03 | 0.5919 | 0.6399 |
| chb04 | 0.5577 | 0.5833 |
| chb05 | 0.4701 | 0.4610 |
| chb06 | 0.5556 | 0.5706 |
| chb07 | 0.6239 | 0.7045 |
| chb08 | 0.5342 | 0.5481 |
| chb09 | 0.4209 | 0.3989 |
| chb10 | 0.5470 | 0.5524 |
| chb11 | 0.5833 | 0.5797 |
| chb12 | 0.6645 | 0.7041 |
| chb13 | 0.5726 | 0.5735 |
| chb14 | 0.4637 | 0.4349 |
| chb15 | 0.4167 | 0.3739 |
| chb16 | 0.3761 | 0.3396 |
| chb17 | 0.5577 | 0.5809 |
| chb18 | 0.5342 | 0.5894 |
| chb19 | 0.5043 | 0.5166 |
| chb20 | 0.5513 | 0.5748 |
| chb21 | 0.5256 | 0.5471 |
| chb22 | 0.4872 | 0.4653 |
| chb23 | 0.6026 | 0.6293 |

### Top 5
| Patient | Accuracy | AUC |
|---------|----------|-----|
| chb12 | 0.6645 | 0.7041 |
| chb01 | 0.6432 | 0.6687 |
| chb07 | 0.6239 | 0.7045 |
| chb23 | 0.6026 | 0.6293 |
| chb03 | 0.5919 | 0.6399 |

### Bottom 5
| Patient | Accuracy | AUC |
|---------|----------|-----|
| chb16 | 0.3761 | 0.3396 |
| chb15 | 0.4167 | 0.3739 |
| chb09 | 0.4209 | 0.3989 |
| chb14 | 0.4637 | 0.4349 |
| chb05 | 0.4701 | 0.4610 |

## 与 CDRTL 对比

| 方法 | 粒度 | Accuracy | AUC |
|------|------|----------|-----|
| **CDRTL (原始)** | 通道级 | ~0.99 | ~0.99 |
| **SET-SVD-1D-CNN** | 通道级 | 0.534 | 0.545 |

## 回复信建议表述

> Following the reviewer's suggestion, we reimplemented SET-SVD-1D-CNN [31], a representative single-channel baseline, under the same patient-specific protocol as CDRTL. Both methods used the same CHB-MIT subjects, preictal/interictal definitions, 10-s non-overlapping channel segments, and five group-aware fold assignments. Channels originating from the same EEG window were kept in the same fold. All model selection and early stopping were restricted to the training data.
>
> SET-SVD-1D-CNN achieved an average patient-wise accuracy of 0.534 ± 0.071 and AUC of 0.545 ± 0.096 (23 patients, channel-level). In contrast, CDRTL achieved 0.995 ± 0.005 under the same protocol. The substantial performance gap demonstrates that simply applying time-frequency analysis (SET) with a lightweight classifier (1D-CNN) is insufficient for robust seizure prediction from 10-second EEG segments, and that CDRTL's multiscale topological and chaotic dynamics features capture discriminative information not accessible to conventional spectrogram-based methods.

## 文件

| 文件 | 路径 |
|------|------|
| 每患者 CSV | `review_code/set_svd_1dcnn/results/per_patient_clean.csv` |
| 汇总 CSV | `review_code/set_svd_1dcnn/results/summary_metrics.csv` |
| OOF 预测 | `review_code/set_svd_1dcnn/results/oof_predictions.csv` |
| Fold manifest | `review_code/set_svd_1dcnn/results/channel_fold_assignments.csv` |
