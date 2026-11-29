import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from pupilad.adni.loaders import COGNITIVE_SCORES
from pupilad.stats import BOOTSTRAP_SEED

INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
FIT_COLOR = "#0d366b"
DIAGNOSIS_COLORS = {"CN": "#86b6ef", "MCI": "#e0a43a", "Dementia": "#b8473d"}
ANALYSIS_MARKERS = {
    "All participants": ("o", "#0d366b"),
    "Adjusted for age": ("s", "#2a78d6"),
    "Cognitively normal only": ("D", "#86b6ef"),
}
FIT_RESAMPLES = 2_000

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def score_label(score):
    return COGNITIVE_SCORES[score][2]


def plot_correlation_matrix(matrix, path):
    labels = ["pTau217", *matrix.columns[1:]]
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = matrix.iat[row, column]
            if np.isfinite(value):
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > 0.6 else INK,
                )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.8)
    colorbar.set_label("Spearman rho (pairwise complete)")
    axis.set_title("pTau217 and cognitive scores, ADNI", loc="left", fontsize=11, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def plot_forest(analyses, path):
    scores = list(COGNITIVE_SCORES)
    figure, axis = plt.subplots(figsize=(8, 7))
    offsets = np.linspace(-0.25, 0.25, len(analyses))
    for offset, (label, results) in zip(offsets, analyses.items()):
        marker, color = ANALYSIS_MARKERS[label]
        for row, score in enumerate(scores):
            result = results[score]
            low, high = result["rho_ci95"]
            y = row + offset
            axis.plot([low, high], [y, y], color=color, lw=1.5)
            axis.plot(
                result["rho"],
                y,
                marker=marker,
                color=color,
                markerfacecolor=color if result["significant_holm"] else "white",
                markersize=6,
            )
    axis.axvline(0, color=MUTED, lw=0.8)
    axis.set_yticks(
        range(len(scores)),
        [
            f"{score_label(score)}  (n={analyses['All participants'][score]['n']})"
            for score in scores
        ],
    )
    axis.invert_yaxis()
    axis.set_xlabel("Spearman rho with plasma pTau217 (95% bootstrap CI)")
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    handles = [
        Line2D([], [], marker=marker, color=color, label=label, lw=1.5)
        for label, (marker, color) in ANALYSIS_MARKERS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            color=MUTED,
            markerfacecolor="white",
            lw=0,
            label="Not significant after Holm",
        )
    )
    axis.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.4, -0.1),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    axis.set_title(
        "Correlation of each cognitive score with pTau217",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def fit_with_band(log_x, y, grid):
    design = np.column_stack([np.ones_like(log_x), log_x])
    grid_design = np.column_stack([np.ones_like(grid), grid])
    fit = grid_design @ np.linalg.lstsq(design, y, rcond=None)[0]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    curves = np.empty((FIT_RESAMPLES, len(grid)))
    for index in range(FIT_RESAMPLES):
        sample = rng.integers(0, len(y), len(y))
        curves[index] = grid_design @ np.linalg.lstsq(design[sample], y[sample], rcond=None)[0]
    low, high = np.percentile(curves, [2.5, 97.5], axis=0)
    return fit, low, high


def plot_score_scatter(table, results, path):
    scores = list(COGNITIVE_SCORES)
    figure, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for axis, score in zip(axes.flat, scores):
        rows = table.dropna(subset=["ptau217", score])
        for diagnosis, color in DIAGNOSIS_COLORS.items():
            group = rows[rows["diagnosis"] == diagnosis]
            axis.scatter(group["ptau217"], group[score], s=7, alpha=0.5, color=color, lw=0)
        log_x = np.log10(rows["ptau217"].to_numpy())
        y = rows[score].to_numpy(dtype=float)
        grid = np.linspace(log_x.min(), log_x.max(), 100)
        fit, low, high = fit_with_band(log_x, y, grid)
        axis.fill_between(10**grid, low, high, color=FIT_COLOR, alpha=0.25, lw=0)
        axis.plot(10**grid, fit, color=FIT_COLOR, lw=1.5)
        axis.set_xscale("log")
        axis.set_xlabel("Plasma pTau217 (pg/mL, log scale)")
        axis.set_ylabel(score_label(score))
        result = results[score]
        low_rho, high_rho = result["rho_ci95"]
        axis.set_title(
            f"rho = {result['rho']:+.2f} [{low_rho:+.2f}, {high_rho:+.2f}], n = {result['n']}",
            loc="left",
            fontsize=9,
            color=INK,
        )
        axis.grid(color=GRID, lw=0.6)
        axis.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", color=color, lw=0, label=diagnosis)
        for diagnosis, color in DIAGNOSIS_COLORS.items()
    ]
    handles.append(
        Line2D([], [], color=FIT_COLOR, lw=1.5, label="Linear fit on log pTau217, 95% bootstrap CI")
    )
    figure.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    figure.suptitle(
        "Cognitive scores against plasma pTau217 (ADNI, Fujirebio Lumipulse)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.97))
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path
