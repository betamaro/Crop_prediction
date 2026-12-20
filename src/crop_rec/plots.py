"""Charts (Matplotlib). Each function returns a Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to memory/files; no pop-up window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FEATURE_LABELS, TARGET

BLUE, DARK, GREY, ORANGE = "#2b6cb0", "#1a365d", "#9aa5b1", "#dd6b20"


# ---------------------------------------------------------------- the chart the brief asks for
def rainfall_temperature_chart(df: pd.DataFrame):
    """Two side-by-side panels: average rainfall per crop (left), average temperature per crop (right)."""
    # 1. the average of rainfall and temperature for each of the 22 crops
    averages = df.groupby(TARGET)[["rainfall", "temperature"]].mean()

    # 2. two panels next to each other
    n = len(averages)                                  # a bigger dataset may have many crops: make the chart taller
    fig, axes = plt.subplots(1, 2, figsize=(12, max(7, 0.3 * n + 1.5)))
    panels = [("rainfall", "Average rainfall (mm)", "Rainfall by crop", BLUE),
              ("temperature", "Average temperature (\u00b0C)", "Temperature by crop", ORANGE)]
    for ax, (column, label, title, color) in zip(axes, panels):
        ordered = averages[column].sort_values()      # sorted bars show the pattern at a glance
        ax.barh(ordered.index, ordered.values, color=color)
        ax.set_xlabel(label)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(axis="y", labelsize=8 if n > 30 else 10)

    fig.suptitle("Rainfall and temperature differ a lot between crops", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))     # leave room so the big title does not touch the panel titles
    return fig


# ---------------------------------------------------------------- GIVEN: read, do not change
def model_comparison(summary: pd.DataFrame):
    """Dot = mean score over the runs, whiskers = standard deviation. The axis is zoomed in
    (it does not start at 0), which is fine for dots but would exaggerate differences in bars."""
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]
    colors = [BLUE, "#2f855a", ORANGE]
    offsets = np.linspace(-0.2, 0.2, len(summary))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    lows = []
    for j, model in enumerate(summary.index):
        means = np.array([summary.loc[model, f"{k}_mean"] for k, _ in metrics])
        stds = np.array([summary.loc[model, f"{k}_std"] for k, _ in metrics])
        lows.append((means - stds).min())
        ax.errorbar(np.arange(len(metrics)) + offsets[j], means, yerr=stds, fmt="o", capsize=4,
                    markersize=7, color=colors[j % len(colors)], label=model)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(max(0.0, min(lows) - 0.02), 1.005)
    ax.set_ylabel("Score (mean ± std over 5 runs)")
    ax.set_title("Model comparison on the hidden test rows", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def confusion_matrix_figure(matrix: np.ndarray, labels: list[str], title: str):
    """Rows = the real crop, columns = the crop the model predicted. A perfect model has
    numbers only on the diagonal."""
    n = len(labels)
    side = max(9, 0.25 * n + 2)                        # bigger picture when there are many crops
    fig, ax = plt.subplots(figsize=(side + 1, side))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=8 if n <= 30 else 6)
    ax.set_yticklabels(labels, fontsize=8 if n <= 30 else 6)
    ax.set_xlabel("Predicted crop")
    ax.set_ylabel("Real crop")
    ax.set_title(title, fontweight="bold")
    threshold = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j] > 0 and n <= 30:            # numbers inside the cells only when there is room
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > threshold else "black")
    fig.tight_layout()
    return fig


def probability_bars(recommendations):
    """Horizontal bars for the top options (best at the top)."""
    crops = [r.crop for r in recommendations][::-1]
    values = [r.probability * 100 for r in recommendations][::-1]
    fig, ax = plt.subplots(figsize=(6, 1.2 + 0.5 * len(crops)))
    bars = ax.barh(crops, values, color=[BLUE if i == len(crops) - 1 else GREY for i in range(len(crops))])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)")
    for bar, value in zip(bars, values):
        ax.text(min(value + 1.5, 88), bar.get_y() + bar.get_height() / 2, f"{value:.0f}%", va="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
