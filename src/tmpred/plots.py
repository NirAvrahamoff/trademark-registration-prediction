"""Plot helpers shared by the notebooks. Each returns the matplotlib Axes / Figure."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .config import FIGURES

FAIL_COLOR = "#c0392b"
OK_COLOR = "#2e86c1"


def setup():
    """Common style for every notebook."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 120, "axes.titleweight": "bold"})
    FIGURES.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    """Save a figure under figures/<name>.png."""
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")


def rate_bar(rates, base_rate, ax=None, title=None, xlabel=None, color="slateblue", horizontal=False):
    """Bar chart of failure rates with the overall rate as a dashed line."""
    ax = ax or plt.subplots(figsize=(10, 4))[1]
    if horizontal:
        rates.plot.barh(ax=ax, color=color)
        ax.axvline(base_rate, color=FAIL_COLOR, ls="--", label=f"overall {base_rate:.1%}")
        ax.set_xlabel("failure rate")
    else:
        rates.plot.bar(ax=ax, color=color)
        ax.axhline(base_rate, color=FAIL_COLOR, ls="--", label=f"overall {base_rate:.1%}")
        ax.set_ylabel("failure rate")
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.legend()
    return ax


def pr_roc_curves(y_true, probas, scores=None, title_suffix=""):
    """Precision-recall and ROC curves for several models side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        fpr, tpr, _ = roc_curve(y_true, p)
        lab = name if scores is None else f"{name} ({scores[name][0]:.3f})"
        axes[0].plot(rec, prec, label=lab)
        lab = name if scores is None else f"{name} ({scores[name][1]:.3f})"
        axes[1].plot(fpr, tpr, label=lab)
    axes[0].axhline(np.mean(y_true), color="grey", ls="--", label="no-skill")
    axes[0].set(xlabel="recall", ylabel="precision", title=f"Precision-recall{title_suffix}")
    axes[1].plot([0, 1], [0, 1], color="grey", ls="--")
    axes[1].set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC{title_suffix}")
    for ax in axes:
        ax.legend(fontsize=8)
    return fig


def confusion(y_true, pred, ax=None, title=None):
    """Confusion matrix with counts and row percentages."""
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    cm = confusion_matrix(y_true, pred)
    pct = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array([[f"{c:,}\n({p:.0%})" for c, p in zip(r1, r2)] for r1, r2 in zip(cm, pct)])
    sns.heatmap(pct, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=["registered", "failed"], yticklabels=["registered", "failed"])
    ax.set(xlabel="predicted", ylabel="actual", title=title)
    return ax


def calibration(tables, ax=None):
    """Reliability diagram: mean predicted probability vs observed failure rate."""
    ax = ax or plt.subplots(figsize=(5.5, 5))[1]
    for name, t in tables.items():
        ax.plot(t["mean_predicted"], t["observed"], marker="o", label=name)
    lim = max(max(t[["mean_predicted", "observed"]].max().max() for t in tables.values()), 0.1) * 1.05
    ax.plot([0, lim], [0, lim], color="grey", ls="--", label="perfect")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="mean predicted probability", ylabel="observed failure rate",
           title="Calibration (test)")
    ax.legend(fontsize=8)
    return ax


def gains(gain_tables, ax=None):
    """Cumulative gains curve: share of failures found vs share of applications checked."""
    ax = ax or plt.subplots(figsize=(5.5, 5))[1]
    for name, t in gain_tables.items():
        ax.plot(np.r_[0, t["cum_share_checked"]], np.r_[0, t["cum_share_of_failures"]], marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="grey", ls="--", label="random")
    ax.set(xlabel="share of applications checked (highest risk first)", ylabel="share of failures found",
           title="Cumulative gains (test)")
    ax.legend(fontsize=8)
    return ax


def importance_bar(imp, ax=None, title=None, color="teal", err=None):
    """Horizontal bar chart of an importance Series (largest on top)."""
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    imp[::-1].plot.barh(ax=ax, color=color, xerr=None if err is None else err[::-1])
    ax.set_title(title)
    return ax


def metric_table_heatmap(table, ax=None, title=None, fmt=".3f", cmap="YlGn"):
    """Heatmap of a model x metric table, colored per column."""
    ax = ax or plt.subplots(figsize=(1.3 * table.shape[1] + 2, 0.5 * table.shape[0] + 1.5))[1]
    norm = (table - table.min()) / (table.max() - table.min()).replace(0, 1)
    sns.heatmap(norm, annot=table, fmt=fmt, cmap=cmap, cbar=False, ax=ax, linewidths=0.5)
    ax.set_title(title)
    ax.set_ylabel("")
    return ax


def distribution_by_target(df, col, ax=None, clip_quantile=0.99, bins=40):
    """Overlaid density histograms of a numeric column for failed vs registered."""
    ax = ax or plt.subplots(figsize=(5, 3.5))[1]
    hi = df[col].quantile(clip_quantile)
    for val, color, lab in [(0, OK_COLOR, "registered"), (1, FAIL_COLOR, "failed")]:
        ax.hist(df.loc[df["failed"] == val, col].clip(upper=hi), bins=bins, density=True, alpha=0.5,
                color=color, label=lab)
    ax.set_title(col)
    ax.legend(fontsize=8)
    return ax


def yearly_lines(df, x, ys, ax=None, title=None, ylabel=None):
    """Line plot of several columns of `df` against `x`."""
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    for y in ys:
        ax.plot(df[x], df[y], marker="o", label=y)
    ax.set(xlabel=x, ylabel=ylabel, title=title)
    ax.legend()
    return ax


