"""生成 23 患者 D+LR 五个评价指标的平均值及方差的 xlsx。"""
import pandas as pd
import numpy as np
from pathlib import Path

SRC = Path('/mnt/3M/chbmit-allchannels/per_patient_results/summary.csv')
OUT = Path('/srv/New_eeg_code/3M/review_code/r1c3') / 'D_LR_23patients_metrics.xlsx'

# 5 个核心分类指标列
METRIC_COLS = {
    'Accuracy': 'D_LR_Accuracy',
    'Precision': 'D_LR_Precision',
    'Sensitivity': 'D_LR_Sensitivity',
    'Specificity': 'D_LR_Specificity',
    'F1-Score': 'D_LR_F1-Score',
}

df = pd.read_csv(SRC)
df = df[df['patient_id'] != 'AVERAGE']  # 去掉汇总行，取 23 患者

# 逐患者表（保留 4 位小数）
per_patient = df[['patient_id'] + list(METRIC_COLS.values())].copy()
per_patient.columns = ['patient_id'] + list(METRIC_COLS.keys())
for col in METRIC_COLS.keys():
    per_patient[col] = per_patient[col].astype(float).round(4)

# 汇总：每个指标的平均值和标准差（保留 4 位小数）
summary = []
for name, col in METRIC_COLS.items():
    vals = df[col].astype(float)
    summary.append({
        'Metric': name,
        'Mean': round(vals.mean(), 4),
        'Std': round(vals.std(), 4),
        'Min': round(vals.min(), 4),
        'Max': round(vals.max(), 4),
    })
summary_df = pd.DataFrame(summary)

# 写 xlsx（两个 sheet），数值统一保留 4 位小数显示
NUM_FMT = '0.0000'
with pd.ExcelWriter(OUT, engine='openpyxl') as writer:
    per_patient.to_excel(writer, sheet_name='逐患者', index=False)
    summary_df.to_excel(writer, sheet_name='汇总_平均与方差', index=False)

    # 设置数值列格式为 4 位小数
    from openpyxl.utils import get_column_letter
    for sheet_name, n_cols in [('逐患者', len(METRIC_COLS)), ('汇总_平均与方差', 4)]:
        ws = writer.sheets[sheet_name]
        for col in range(2, n_cols + 2):  # 第1列是 patient_id/Metric
            for row in range(2, ws.max_row + 1):
                ws.cell(row=row, column=col).number_format = NUM_FMT

print(f"已保存: {OUT}")
print()
print("=== 汇总（23 患者 D+LR）===")
print(summary_df.to_string(index=False))
