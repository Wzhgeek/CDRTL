#!/usr/bin/env python3
"""
Fig4 source-level redraw and assembly.

Layout:
1. Row 1: a (coupling trends), b (coupling heatmap), c (multiscale stability)
2. Row 2: d (mixed consensus: accuracy, sensitivity, specificity)
3. Row 3: e (simplicial analysis), f (demographic feature preference)

Output:
- /srv/New_eeg_code/3M/review_code/newfigs/Fig4.pdf
- /srv/New_eeg_code/3M/review_code/newfigs/Fig4.tiff
- /srv/New_eeg_code/3M/review_code/newfigs/Fig4.eps
- /srv/New_eeg_code/3M/review_code/newfigs/Fig4.svg
"""

import sys
sys.path.insert(0, "/srv/New_eeg_code/3M/Final_plot")

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from analyze_demographics import parse_subject_info, rename_feature_columns
from plot_13_complete import fig13_scale1_scores_from_patient_dir, fig13_top25_by_scale1_rank
from plot_config import get_color_dict, set_plot_style
from utils import load_patient_features


BASE_DIR = Path("/srv/New_eeg_code/3M/Final_plot")
OUT_DIR = Path("/srv/New_eeg_code/3M/review_code/newfigs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COUPLING_CSV = Path("/mnt/3M/chbmit-allchannels/coupling_scale_ablation/data/coupling_scale_perturbation_final.csv")
THRESHOLDS_PATH = Path("/mnt/3M/chbmit-allchannels/per_patient_results/chb01/thresholds.npy")
CONSENSUS_CSV = Path("/srv/New_eeg_code/3M/consensus_analysis_lr/consensus_summary_results.csv")
PATIENT_DIR = Path("/mnt/3M/chbmit-allchannels/per_patient_results/chb01")
BEST_RESULTS_XLSX = Path("/mnt/3M/chbmit-allchannels/per_patient_results/performance_tables_merged.xlsx")
SUBJECT_INFO = Path("/mnt/chb-mit-scalp-eeg-database-1.0.0/SUBJECT-INFO")

FONT_TITLE = 16
FONT_LABEL = 16
FONT_LEGEND = 16
FONT_DATA = 15
FONT_TICK = 14
FONT_PANEL = 40
AXIS_LABEL_FS = 28
AXIS_TICK_FS = 24
LEGEND_FS = 24
DATA_LABEL_FS = 18
SMALL_DATA_FS = 18
E_NODE_FS = 22
F_ANNOT_FS = 20
OUTPUT_DPI = 300
TIFF_PIL_KWARGS = {"compression": "tiff_lzw"}


def set_publication_style():
    """Match the serif-based publication style used in Fig2."""
    set_plot_style()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": FONT_LABEL,
            "axes.titlesize": FONT_TITLE,
            "axes.labelsize": FONT_LABEL,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "legend.fontsize": FONT_LEGEND,
            "legend.title_fontsize": FONT_LEGEND,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.2,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax, label, x=-0.08, y=1.02):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=FONT_PANEL,
        fontweight="bold",
        ha="right",
        va="bottom",
        clip_on=False,
    )


def _bold_ticks(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")


def _nudge_b_phi_last_tick(ax, dx_pt=14.0):
    """将 b 子图横轴上 1.00 的刻度标签向右微调。"""
    fig = ax.figure
    for tick_label in ax.get_xticklabels():
        text = tick_label.get_text().strip()
        try:
            val = float(text)
        except ValueError:
            continue
        if abs(val - 1.0) < 1e-6:
            tick_label.set_transform(
                tick_label.get_transform()
                + mtransforms.ScaledTranslation(dx_pt / 72.0, 0.0, fig.dpi_scale_trans)
            )
            break


def _load_threshold_labels():
    if THRESHOLDS_PATH.exists():
        thresholds = np.load(THRESHOLDS_PATH)
        return np.asarray(thresholds, dtype=float)
    return np.linspace(0.342, 0.416, 10)


def _load_coupling_inputs():
    if not COUPLING_CSV.exists():
        raise FileNotFoundError(f"Missing coupling csv: {COUPLING_CSV}")
    df = pd.read_csv(COUPLING_CSV)
    pivot_acc = df.pivot_table(index="Scale", columns="CouplingStrength", values="Accuracy", aggfunc="mean")
    best_rows = []
    for scale in pivot_acc.index:
        row = pivot_acc.loc[scale]
        best_rows.append(
            {
                "Scale": int(scale),
                "BestCoupling": float(row.idxmax()),
                "BestAccuracy": float(row.max()),
            }
        )
    df_best = pd.DataFrame(best_rows)
    thresholds = _load_threshold_labels()
    df_best["Threshold"] = df_best["Scale"].apply(
        lambda s: thresholds[int(s) - 1] if 0 <= int(s) - 1 < len(thresholds) else float(s)
    )
    df_best = df_best.sort_values("Threshold").reset_index(drop=True)
    return pivot_acc, df_best, thresholds


def draw_panel_a(ax):
    """Coupling scale trends."""
    colors = get_color_dict()
    _, df_best, _ = _load_coupling_inputs()

    x = np.arange(len(df_best))
    acc_color = colors.get("deep_red", "#8B1A1A")
    phi_color = colors.get("deep_blue", "#2E5A88")
    fill_color = colors.get("mid_red", "#F5B7B1")

    ax2 = ax.twinx()
    bars = ax.bar(
        x,
        df_best["BestAccuracy"].to_numpy(),
        width=0.64,
        color=fill_color,
        edgecolor=acc_color,
        linewidth=1.1,
        label="Accuracy",
        zorder=2,
    )
    ax2.plot(
        x,
        df_best["BestCoupling"].to_numpy(),
        color=phi_color,
        marker="o",
        markersize=6,
        linewidth=2.0,
        label=r"$\varphi$",
        zorder=3,
    )

    # 参考 plot_9：柱状图数值放到副轴上绘制（使用主轴数据坐标），确保层级在线之上
    for bar, val in zip(bars, df_best["BestAccuracy"].to_numpy()):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(0.999, val + 0.008),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=DATA_LABEL_FS,
            fontweight="bold",
            color=acc_color,
            transform=ax.transData,
            bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=0.6),
            zorder=6,
        )
    # 与 plot_9 风格一致：折线数值标在折线点上方
    for xi, phi_val in zip(x, df_best["BestCoupling"].to_numpy()):
        ax2.text(
            xi,
            min(1.03, phi_val + 0.035),
            f"{phi_val:.3f}",
            ha="center",
            va="bottom",
            fontsize=SMALL_DATA_FS,
            fontweight="bold",
            color=phi_color,
            bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=0.6),
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.3f}" for v in df_best["Threshold"].to_numpy()], rotation=45, ha="right")
    ax.set_xlabel(r"$\epsilon$", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.set_ylabel("Accuracy", color=acc_color, fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax2.set_ylabel(r"$\varphi$", color=phi_color, fontweight="bold", fontsize=AXIS_LABEL_FS)

    acc_min = float(df_best["BestAccuracy"].min())
    ax.set_ylim(max(0.70, acc_min - 0.03), 1.0)
    ax2.set_ylim(0.0, 1.05)
    ax.tick_params(axis="y", colors=acc_color, labelsize=AXIS_TICK_FS)
    ax2.tick_params(axis="y", colors=phi_color, labelsize=AXIS_TICK_FS, length=0)
    ax.tick_params(axis="x", labelsize=AXIS_TICK_FS, pad=2)

    _bold_ticks(ax)
    _bold_ticks(ax2)
    # 显式关闭主轴与副轴网格，避免受全局样式或 twinx 影响
    ax.grid(False)
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)
    ax2.grid(False)
    ax2.xaxis.grid(False)
    ax2.yaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=False,
        fontsize=LEGEND_FS,
        prop={"weight": "bold", "size": LEGEND_FS},
        handlelength=1.8,
    )


def draw_panel_b(ax):
    """Coupling scale heatmap."""
    colors = get_color_dict()
    pivot_acc, _, thresholds = _load_coupling_inputs()
    cmap = LinearSegmentedColormap.from_list(
        "fig4_rb",
        [
            colors.get("deep_blue", "#2E5A88"),
            "#F7F7F7",
            colors.get("deep_red", "#8B1A1A"),
        ],
        N=256,
    )

    hm = sns.heatmap(
        pivot_acc,
        cmap=cmap,
        ax=ax,
        linewidths=0.0,
        cbar_kws={"label": "Accuracy", "shrink": 0.92},
        vmin=float(np.nanmin(pivot_acc.values)),
        vmax=float(np.nanmax(pivot_acc.values)),
    )

    cols = pivot_acc.columns.to_numpy()
    step = max(1, len(cols) // 8)
    tick_idx = np.arange(0, len(cols), step)
    if tick_idx[-1] != len(cols) - 1:
        tick_idx = np.append(tick_idx, len(cols) - 1)
    ax.set_xticks(tick_idx + 0.5)
    ax.set_xticklabels([f"{cols[i]:.2f}" for i in tick_idx], rotation=45, ha="right")

    ax.set_yticks(np.arange(len(pivot_acc.index)) + 0.5)
    ax.set_yticklabels([f"{thresholds[int(s) - 1]:.3f}" for s in pivot_acc.index], rotation=0)
    ax.set_xlabel(r"$\varphi$", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.set_ylabel(r"$\epsilon$", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.tick_params(axis="both", labelsize=AXIS_TICK_FS)
    _bold_ticks(ax)
    _nudge_b_phi_last_tick(ax, dx_pt=25.0)

    cbar = hm.collections[0].colorbar
    # 记录 colorbar 轴，便于后续与 b 子图同步平移
    ax._fig4_cbar_ax = cbar.ax
    cbar.set_label("Accuracy", fontsize=AXIS_LABEL_FS, fontweight="bold")
    cbar.ax.tick_params(labelsize=AXIS_TICK_FS)
    for label in cbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    # 参考 Fig9_Coupling_Scale_Heatmap：在色条两端补充 0.0 / 1.0 端点标注
    vmin_hm, vmax_hm = hm.collections[0].get_clim()
    tr = mtransforms.blended_transform_factory(cbar.ax.transAxes, cbar.ax.transData)
    cbar.ax.text(
        1.04,
        vmin_hm,
        "0.0",
        transform=tr,
        va="top",
        ha="left",
        fontsize=AXIS_TICK_FS,
        fontweight="bold",
        clip_on=False,
        zorder=10,
    )
    cbar.ax.text(
        1.04,
        vmax_hm,
        "1.0",
        transform=tr,
        va="bottom",
        ha="left",
        fontsize=AXIS_TICK_FS,
        fontweight="bold",
        clip_on=False,
        zorder=10,
    )


def _compute_multiscale_curves():
    data = load_patient_features("chb01")
    if "features" not in data:
        raise ValueError("Unified feature matrix is required for Fig6-style multiscale stability.")
    feature_matrix = data["features"]
    y = data["labels"]

    n_scales = 10
    dim_per_scale = feature_matrix.shape[1] // n_scales
    scale_order = np.arange(n_scales)[::-1]
    raw_thresholds = _load_threshold_labels()
    plot_thresholds = raw_thresholds[scale_order]

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores_mean, scores_std, cum_mean, cum_std = [], [], [], []
    accumulated_indices = []

    for s in scale_order:
        start = s * dim_per_scale
        end = start + dim_per_scale
        X_sub = feature_matrix[:, start:end]
        sc = cross_val_score(clf, X_sub, y, cv=cv, scoring="accuracy")
        scores_mean.append(np.mean(sc))
        scores_std.append(np.std(sc))

    for s in scale_order:
        accumulated_indices.extend(list(range(s * dim_per_scale, (s + 1) * dim_per_scale)))
        X_sub = feature_matrix[:, accumulated_indices]
        sc = cross_val_score(clf, X_sub, y, cv=cv, scoring="accuracy")
        cum_mean.append(np.mean(sc))
        cum_std.append(np.std(sc))

    return (
        np.asarray(plot_thresholds, dtype=float),
        np.asarray(scores_mean, dtype=float),
        np.asarray(scores_std, dtype=float),
        np.asarray(cum_mean, dtype=float),
        np.asarray(cum_std, dtype=float),
    )


def draw_panel_c(ax):
    """Multiscale stability."""
    colors = get_color_dict()
    thresholds, scores_mean, scores_std, cum_mean, cum_std = _compute_multiscale_curves()
    x = np.arange(1, len(thresholds) + 1)

    blue = colors.get("deep_blue", "#2E5A88")
    red = colors.get("deep_red", "#8B1A1A")

    ax.plot(x, scores_mean, "o-", color=blue, label="Single Scale", lw=2.2, markersize=6)
    ax.fill_between(x, scores_mean - scores_std, scores_mean + scores_std, color=blue, alpha=0.12)
    ax.plot(x, cum_mean, "o-", color=red, label="Cumulative Fusion", lw=2.2, markersize=5)
    ax.fill_between(x, cum_mean - cum_std, cum_mean + cum_std, color=red, alpha=0.12)

    for xi, val_s, val_c in zip(x, scores_mean, cum_mean):
        off_s = 0.006 if val_s >= val_c else -0.006
        off_c = 0.006 if val_c > val_s else -0.006
        ax.text(
            xi,
            val_s + off_s,
            f"{val_s:.3f}",
            ha="center",
            va="bottom" if off_s > 0 else "top",
            fontsize=SMALL_DATA_FS,
            fontweight="bold",
            color=blue,
            bbox=dict(facecolor="white", alpha=0.70, edgecolor="none", pad=1),
        )
        ax.text(
            xi,
            val_c + off_c,
            f"{val_c:.3f}",
            ha="center",
            va="bottom" if off_c > 0 else "top",
            fontsize=SMALL_DATA_FS,
            fontweight="bold",
            color=red,
            bbox=dict(facecolor="white", alpha=0.70, edgecolor="none", pad=1),
        )

    ax.set_xlabel(r"$\epsilon$", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.set_ylabel("Accuracy", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.set_ylim(0.70, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.3f}" for t in thresholds], fontsize=AXIS_TICK_FS, rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=AXIS_TICK_FS)
    _bold_ticks(ax)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=LEGEND_FS,
        prop={"weight": "bold", "size": LEGEND_FS},
    )
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _consensus_color_map():
    return {
        "S+T+D (Mixed)": "#8B1A1A",
        "S+T (Mixed)": "#5B396B",
        "S+D (Mixed)": "#D95F02",
        "T+D (Mixed)": "#2166AC",
    }


def _consensus_label_map():
    return {
        "S+T+D (Mixed)": "G+T+D",
        "S+T (Mixed)": "G+T",
        "S+D (Mixed)": "G+D",
        "T+D (Mixed)": "T+D",
    }


def draw_panel_d(fig, subplot_spec):
    """Consensus curves in a 1x3 row."""
    if not CONSENSUS_CSV.exists():
        raise FileNotFoundError(f"Missing consensus csv: {CONSENSUS_CSV}")
    df = pd.read_csv(CONSENSUS_CSV)
    metrics = ["Accuracy", "Sensitivity", "Specificity"]
    feature_sets = ["S+T+D (Mixed)", "S+T (Mixed)", "S+D (Mixed)", "T+D (Mixed)"]
    colors_map = _consensus_color_map()
    labels_map = _consensus_label_map()

    inner = subplot_spec.subgridspec(1, 3, wspace=0.22)
    axes = []
    for idx, metric in enumerate(metrics):
        ax = fig.add_subplot(inner[0, idx])
        axes.append(ax)
        df_m = df[df["Metric"] == metric]
        y_low = 1.0
        y_high = 0.0
        for fs in feature_sets:
            data = df_m[df_m["Feature Set"] == fs].sort_values("Consensus Size")
            if data.empty:
                continue
            x = data["Consensus Size"].to_numpy()
            y = data["Mean"].to_numpy()
            std = data["Std"].to_numpy()
            y_low = min(y_low, float(np.min(y - std)))
            y_high = max(y_high, float(np.max(y + std)))
            ax.plot(x, y, color=colors_map[fs], linewidth=2.1, label=labels_map[fs])
            ax.fill_between(x, y - std, y + std, color=colors_map[fs], alpha=0.14)

        margin = max(0.01, 0.06 * (y_high - y_low if y_high > y_low else 0.1))
        ax.set_ylim(max(0.40, y_low - margin), min(1.0, y_high + margin))
        ax.set_xlabel("Consensus Size", fontweight="bold", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel(metric, fontweight="bold", fontsize=AXIS_LABEL_FS)
        ax.tick_params(axis="both", labelsize=AXIS_TICK_FS)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        _bold_ticks(ax)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.00, 1.02),
                ncol=4,
                frameon=False,
                fontsize=LEGEND_FS,
                prop={"weight": "bold", "size": LEGEND_FS},
                handlelength=1.8,
                columnspacing=0.9,
                borderaxespad=0.0,
            )
    return axes


def draw_panel_e(ax):
    """Simplicial analysis ranking."""
    colors = get_color_dict()
    bundle = fig13_scale1_scores_from_patient_dir(PATIENT_DIR)
    if bundle is None:
        raise FileNotFoundError(f"Missing simplicial analysis inputs under: {PATIENT_DIR}")

    raw_scale1_scores, normalized_scale1_scores, _meta, state_labels = bundle
    ordered_indices, ordered_scores, ordered_states = fig13_top25_by_scale1_rank(
        raw_scale1_scores,
        normalized_scale1_scores,
        state_labels,
        k=25,
    )
    ordered_labels = [str(idx) for idx in ordered_indices]
    x = np.arange(len(ordered_labels)) * 0.48

    interictal_color = colors.get("deep_blue", "#2E5A88")
    preictal_color = colors.get("deep_red", "#8B1A1A")
    point_colors = [preictal_color if state == 1 else interictal_color for state in ordered_states]

    score_min = float(np.min(ordered_scores))
    score_max = float(np.max(ordered_scores))
    score_span = max(score_max - score_min, 1e-6)
    y_lower = max(0.0, score_min - 0.18 * score_span)
    y_upper = min(1.03, score_max + 0.15 * score_span)
    if y_upper <= y_lower:
        y_upper = min(1.02, y_lower + 0.05)

    for idx, (xi, yi, color, label) in enumerate(zip(x, ordered_scores, point_colors, ordered_labels)):
        ax.vlines(xi, 0, yi, colors=color, linewidth=4.2, alpha=0.98, zorder=1)
        ax.scatter([xi], [yi], c=[color], s=150, edgecolors=color, linewidths=1.3, zorder=3)
        label_offset = 0.08 * score_span + 0.05 * score_span * (idx % 2)
        ax.text(
            xi,
            yi + label_offset,
            label,
            color=color,
            fontsize=E_NODE_FS,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_xlim(-0.45, x[-1] + 0.45)
    ax.set_ylim(y_lower, y_upper)
    ax.set_ylabel("Importance", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.set_xlabel("Nodes", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    yticks = list(ax.get_yticks())
    if y_lower <= 1.0 <= y_upper and all(abs(t - 1.0) > 1e-9 for t in yticks):
        yticks.append(1.0)
        ax.set_yticks(sorted(yticks))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    # 只设置一次 y 刻度样式；不要在加粗之后再调用 tick_params，否则会重建刻度文字并冲掉 bold
    ax.tick_params(axis="y", labelsize=AXIS_TICK_FS, pad=4)
    _bold_ticks(ax)
    for tick_label in ax.yaxis.get_majorticklabels():
        tick_label.set_fontweight("bold")
        tick_label.set_fontsize(AXIS_TICK_FS)
        tick_label.set_clip_on(False)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=preictal_color,
            markeredgecolor=preictal_color,
            markersize=9.0,
            label="Preictal",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=interictal_color,
            markeredgecolor=interictal_color,
            markersize=9.0,
            label="Interictal",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=False,
        fontsize=LEGEND_FS,
        prop={"weight": "bold", "size": LEGEND_FS},
        handletextpad=0.4,
        ncol=2,
        columnspacing=1.0,
    )


def _make_demographic_palette():
    colors = get_color_dict()
    return [
        colors.get("lighter_blue", "#D1E2F1"),
        colors.get("light_blue", "#A3C4E3"),
        colors.get("mid_blue", "#5C8BB8"),
        "#C65A5A",
    ]


def _load_demographic_tables():
    if not BEST_RESULTS_XLSX.exists():
        raise FileNotFoundError(f"Missing performance table: {BEST_RESULTS_XLSX}")
    if not SUBJECT_INFO.exists():
        raise FileNotFoundError(f"Missing subject info: {SUBJECT_INFO}")

    df_perf = pd.read_excel(BEST_RESULTS_XLSX, sheet_name="Absolute_Best")
    df_perf = df_perf[df_perf["Patient ID"] != "AVERAGE"].copy()
    df_demo = parse_subject_info(SUBJECT_INFO)
    df_merged = pd.merge(df_perf, df_demo, on="Patient ID", how="inner")

    bins = [0, 6, 12, 100]
    labels = ["Early Childhood (<6)", "School Age (6-12)", "Teen/Adult (>12)"]
    df_merged["Age Group"] = pd.cut(df_merged["Age"], bins=bins, labels=labels)

    ct_age = pd.crosstab(df_merged["Age Group"], df_merged["Best Feature Set"])
    ct_age_pct = ct_age.div(ct_age.sum(axis=1), axis=0).fillna(0) * 100

    ct_age = rename_feature_columns(ct_age)
    ct_age_pct = rename_feature_columns(ct_age_pct)
    return ct_age, ct_age_pct


def draw_panel_f(ax):
    """Demographic preference horizontal stacked bars."""
    ct_age, ct_age_pct = _load_demographic_tables()
    palette = _make_demographic_palette()[: len(ct_age_pct.columns)]
    age_groups = list(ct_age_pct.index)
    feature_sets = list(ct_age_pct.columns)
    y_pos = np.arange(len(age_groups), dtype=float)
    left = np.zeros(len(age_groups))
    bar_height = 0.62
    narrow_threshold = 22.0

    for col_idx, fname in enumerate(feature_sets):
        widths = ct_age_pct[fname].values
        ax.barh(
            y_pos,
            widths,
            left=left,
            height=bar_height,
            color=palette[col_idx],
            edgecolor="white",
            linewidth=1.2,
            zorder=2,
        )
        for i, (w, lef) in enumerate(zip(widths, left)):
            if w < 1.0:
                continue
            count = int(ct_age.iloc[i, col_idx])
            text = f"{w:.1f}% (n={count})"
            center_x = lef + w / 2
            if w >= narrow_threshold:
                ax.text(
                    center_x,
                    y_pos[i],
                    text,
                    ha="center",
                    va="center",
                    fontsize=F_ANNOT_FS,
                    fontweight="bold",
                    color="black",
                    zorder=3,
                )
            else:
                text_x = min(max(center_x, 10.0), 90.0)
                if i == 0 and fname == "ALL":
                    text_x += 2.0
                ax.annotate(
                    text,
                    xy=(center_x, y_pos[i] - bar_height / 2),
                    xytext=(text_x, y_pos[i] - 0.95),
                    ha="center",
                    va="bottom",
                    fontsize=F_ANNOT_FS,
                    fontweight="bold",
                    color="black",
                    arrowprops=dict(arrowstyle="-", linewidth=0.8, color="#555555"),
                    zorder=4,
                )
        left = left + widths

    ax.set_yticks(y_pos)
    ax.set_yticklabels(age_groups)
    ax.invert_yaxis()
    y_bottom, y_top = ax.get_ylim()
    ax.set_ylim(y_bottom, y_top - 0.8)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.tick_params(axis="y", length=0, labelsize=AXIS_TICK_FS)
    _bold_ticks(ax)
    ax.set_xlabel("Percentage of Patients (%)", fontweight="bold", fontsize=AXIS_LABEL_FS)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    legend_handles = [
        Patch(facecolor=palette[idx], edgecolor="white", label=feature_sets[idx])
        for idx in range(len(feature_sets))
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=len(feature_sets),
        frameon=False,
        fontsize=LEGEND_FS,
        prop={"weight": "bold", "size": LEGEND_FS},
        handlelength=1.6,
        columnspacing=0.8,
    )

    _ = stats.chi2_contingency(ct_age)


def main():
    set_publication_style()

    # 用户要求：整体与各子图横向拓宽，高度保持不变
    fig = plt.figure(figsize=(30, 20.0), facecolor="white")
    outer = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.12, 0.90, 0.62],
        hspace=0.40,
    )

    top = outer[0].subgridspec(1, 3, width_ratios=[1.02, 1.18, 1.28], wspace=0.25)
    bottom = outer[2].subgridspec(1, 1)

    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(top[0, 2])
    axes_d = draw_panel_d(fig, outer[1])
    ax_e = fig.add_subplot(bottom[0, 0])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)
    draw_panel_e(ax_e)

    fig.subplots_adjust(left=0.032, right=0.998, top=0.985, bottom=0.06)
    # 注意：对 GridSpec 轴做位置微调必须放在 subplots_adjust 之后，否则会被覆盖。
    b_shift_right = 0.016  # figure 归一化坐标，建议 0.006~0.016
    b_pos = ax_b.get_position()
    ax_b.set_position([b_pos.x0 + b_shift_right, b_pos.y0, b_pos.width, b_pos.height])
    # 同步右移 b 的 colorbar（seaborn 会创建独立轴，不会自动跟随 ax_b）
    cbar_ax_b = getattr(ax_b, "_fig4_cbar_ax", None)
    if cbar_ax_b is not None:
        cbar_pos = cbar_ax_b.get_position()
        cbar_ax_b.set_position([cbar_pos.x0 + b_shift_right, cbar_pos.y0, cbar_pos.width, cbar_pos.height])

    # Panel labels: enforce figure-wide alignment constraints.
    # 1) a/d/e share the same x
    # 2) a/b/c share the same y
    # 3) e/f share the same y
    left_x = min(ax_a.get_position().x0, axes_d[0].get_position().x0, ax_e.get_position().x0) - 0.020
    top_row_y = max(ax_a.get_position().y1, ax_b.get_position().y1, ax_c.get_position().y1) + 0.002
    bottom_row_y = ax_e.get_position().y1 + 0.002

    top_row_y_aligned = top_row_y + 0.008
    fig.text(left_x, top_row_y_aligned, "a", fontsize=FONT_PANEL, fontweight="bold", ha="right", va="bottom")
    fig.text(ax_b.get_position().x0 - 0.010, top_row_y_aligned, "b", fontsize=FONT_PANEL, fontweight="bold", ha="right", va="bottom")
    fig.text(ax_c.get_position().x0 - 0.010, top_row_y_aligned, "c", fontsize=FONT_PANEL, fontweight="bold", ha="right", va="bottom")

    fig.text(left_x, axes_d[0].get_position().y1 + 0.010, "d", fontsize=FONT_PANEL, fontweight="bold", ha="right", va="bottom")

    fig.text(left_x, bottom_row_y, "e", fontsize=FONT_PANEL, fontweight="bold", ha="right", va="bottom")

    # e 子图：布局与 subplots_adjust 之后刻度 Text 才会最终确定；此前 set_fontweight 可能作用在占位对象上，
    # 导致 PDF 里 y 轴（含 1.00）仍是常规字重，而 d 等子图看起来正常。此处再强制加粗一次。
    fig.canvas.draw()
    plt.setp(
        ax_e.get_yticklabels(),
        fontweight="bold",
        fontsize=AXIS_TICK_FS,
    )
    for _tl in ax_e.get_yticklabels():
        _tl.set_clip_on(False)

    pdf_path = OUT_DIR / "Fig4.pdf"
    tiff_path = OUT_DIR / "Fig4.tiff"
    eps_path = OUT_DIR / "Fig4.eps"
    svg_path = OUT_DIR / "Fig4.svg"
    fig.savefig(pdf_path, dpi=OUTPUT_DPI, facecolor="white")
    fig.savefig(
        tiff_path,
        dpi=OUTPUT_DPI,
        facecolor="white",
        format="tiff",
        pil_kwargs=TIFF_PIL_KWARGS,
    )
    fig.savefig(eps_path, dpi=OUTPUT_DPI, facecolor="white", format="eps")
    fig.savefig(svg_path, dpi=OUTPUT_DPI, facecolor="white", format="svg")
    plt.close(fig)

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved TIFF: {tiff_path}")
    print(f"Saved EPS: {eps_path}")
    print(f"Saved SVG: {svg_path}")


if __name__ == "__main__":
    main()
