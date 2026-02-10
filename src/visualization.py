"""
Visualization utilities for EEG Signature Classification results.

Generates publication-quality figures:
  - Results comparison bar chart
  - Per-fold AUC breakdown
  - Sensitivity analysis
  - Ablation study charts
  - ROC curves
  - Sample EEG signal plot

Author: KHOUAJA Ahmed
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from .config import FIGURES_DIR


# ─────────────────────────────────────────────
# Color palette & style
# ─────────────────────────────────────────────

# Modern color palette inspired by scientific publications
COLORS = {
    "Base10": "#5B8DEE",   # blue
    "Sig10":  "#FF6B6B",   # coral
    "Base64": "#51CF66",   # green
    "Sig64":  "#FCC419",   # gold
}

STYLE_DEFAULTS = {
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def _apply_style():
    plt.rcParams.update(STYLE_DEFAULTS)


def _save_fig(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white", edgecolor="none")
    print(f"  Saved: {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Results comparison chart
# ─────────────────────────────────────────────

def plot_results_comparison(results_all: dict, save: bool = True):
    """
    Bar chart comparing AUC across all methods with error bars.

    Args:
        results_all: dict mapping method name → (results_df, y_true, y_pred)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    methods = list(results_all.keys())
    means = [results_all[m][0]["AUC"].mean() for m in methods]
    stds = [results_all[m][0]["AUC"].std() for m in methods]
    colors = [COLORS.get(m, "#888888") for m in methods]

    bars = ax.bar(methods, means, yerr=stds, capsize=8, color=colors,
                  edgecolor="white", linewidth=1.5, alpha=0.9)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{mean:.3f}", ha="center", va="bottom", fontweight="bold")

    ax.set_ylabel("AUC (subject-level)")
    ax.set_title("Classification Performance: Baseline vs Path Signatures")
    ax.set_ylim(0.5, 1.0)

    if save:
        _save_fig(fig, "results_comparison.png")
    return fig


# ─────────────────────────────────────────────
# Per-fold AUC breakdown
# ─────────────────────────────────────────────

def plot_per_fold_auc(results_all: dict, save: bool = True):
    """Grouped bar chart showing AUC per fold for each method."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    methods = list(results_all.keys())
    n_folds = len(results_all[methods[0]][0])
    x = np.arange(n_folds)
    width = 0.18

    for i, m in enumerate(methods):
        aucs = results_all[m][0]["AUC"].values
        offset = (i - len(methods) / 2 + 0.5) * width
        ax.bar(x + offset, aucs, width, label=m,
               color=COLORS.get(m, "#888888"), alpha=0.85,
               edgecolor="white", linewidth=1)

    ax.set_xlabel("Fold")
    ax.set_ylabel("AUC")
    ax.set_title("AUC Stability Across Folds")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i + 1}" for i in range(n_folds)])
    ax.legend(loc="lower right")
    ax.set_ylim(0.4, 1.0)

    if save:
        _save_fig(fig, "per_fold_auc.png")
    return fig


# ─────────────────────────────────────────────
# ROC curves
# ─────────────────────────────────────────────

def plot_roc_curves(results_all: dict, save: bool = True):
    """Plot ROC curves for all methods on the same axes."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    for m, (df, y_true, y_pred) in results_all.items():
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auc_val = df["AUC"].mean()
        ax.plot(fpr, tpr, label=f"{m} (AUC={auc_val:.3f})",
                color=COLORS.get(m, "#888888"), linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Subject-Level Classification")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    if save:
        _save_fig(fig, "roc_curves.png")
    return fig


# ─────────────────────────────────────────────
# Sensitivity analysis
# ─────────────────────────────────────────────

def plot_sensitivity(sensitivity_data: list, save: bool = True):
    """
    Plot sensitivity analysis: AUC vs number of trials per subject.

    Args:
        sensitivity_data: list of dicts with keys 'Trials', 'AUC', 'std'
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    df = pd.DataFrame(sensitivity_data)
    ax.bar(df["Trials"].astype(str), df["AUC"], yerr=df["std"],
           capsize=8, color=["#5B8DEE", "#FF6B6B"], alpha=0.85,
           edgecolor="white", linewidth=1.5)

    for i, row in df.iterrows():
        ax.text(i, row["AUC"] + 0.02, f"{row['AUC']:.3f}",
                ha="center", va="bottom", fontweight="bold")

    ax.set_xlabel("Trials per Subject")
    ax.set_ylabel("AUC (subject-level)")
    ax.set_title("Sensitivity Analysis: Effect of Sub-Sampling")
    ax.set_ylim(0.5, 1.0)

    if save:
        _save_fig(fig, "sensitivity_analysis.png")
    return fig


# ─────────────────────────────────────────────
# Ablation study
# ─────────────────────────────────────────────

def plot_ablation(ablation_data: list, save: bool = True):
    """
    Plot ablation study results for signature variants.

    Args:
        ablation_data: list of dicts with keys 'Config', 'AUC', 'std'
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    df = pd.DataFrame(ablation_data)
    colors_abl = ["#51CF66", "#FF6B6B", "#FCC419"]
    ax.bar(range(len(df)), df["AUC"], yerr=df["std"], capsize=8,
           color=colors_abl[:len(df)], alpha=0.85,
           edgecolor="white", linewidth=1.5)

    for i, row in df.iterrows():
        ax.text(i, row["AUC"] + 0.02, f"{row['AUC']:.3f}",
                ha="center", va="bottom", fontweight="bold")

    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Config"], rotation=15, ha="right")
    ax.set_ylabel("AUC (subject-level)")
    ax.set_title("Ablation Study: Signature Components")
    ax.set_ylim(0.5, 1.0)

    if save:
        _save_fig(fig, "ablation_study.png")
    return fig
