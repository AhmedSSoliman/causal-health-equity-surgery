"""Figure helpers. All functions save a PNG to ``out_dir`` and return the path."""
import os

import matplotlib
matplotlib.use("Agg")  # headless — no display on compute nodes
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

CRIMSON = "#A6192E"
NAVY = "#003087"


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_decomposition(result, out_dir, name, title=None):
    """Bar chart of TV / DE / -IE / -CE (pp) with optional CI error bars."""
    d = result.as_dict(pp=True)
    labels = list(d.keys())
    vals = list(d.values())
    colors = [NAVY if v >= 0 else CRIMSON for v in vals]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    if result.ci:
        for i, k in enumerate(labels):
            if k in result.ci:
                lo, hi = result.ci[k]
                ax.plot([i, i], [lo, hi], color="black", lw=1.4)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Effect (percentage points)")
    ax.set_title(title or f"SFM decomposition — {result.outcome}")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    return _save(fig, out_dir, name)


def plot_heterogeneous(het_df, out_dir, name, title=None):
    """Heatmap of DE (pp) across age stratum x admission type."""
    pivot = het_df.pivot(index="age_stratum", columns="admission_type", values="DE_pp")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, cmap="RdBu_r", aspect="auto",
                   vmin=-np.nanmax(np.abs(pivot.values)), vmax=np.nanmax(np.abs(pivot.values)))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="DE (pp)")
    ax.set_title(title or "Heterogeneous direct effects")
    return _save(fig, out_dir, name)


def plot_tipping_over(rr_df, out_dir, name, title=None):
    """Bar chart of log risk ratios by admission type."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [NAVY if v <= 0 else CRIMSON for v in rr_df["log_RR"]]
    ax.bar(rr_df["admission_type"], rr_df["log_RR"], color=colors, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("log Risk Ratio (minority / majority)")
    ax.set_title(title or "Tipping-over: ICU admission risk ratios")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, out_dir, name)


def plot_love(love_df, out_dir, name, title=None, top=20):
    """Love plot: |SMD| before vs after IPW for the top imbalanced covariates."""
    d = love_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, len(d) * 0.3)))
    y = range(len(d))
    ax.scatter(d["smd_before"], y, color=CRIMSON, label="Before IPW", zorder=3)
    ax.scatter(d["smd_after"], y, color=NAVY, label="After IPW", zorder=3)
    for i, (_, row) in enumerate(d.iterrows()):
        ax.plot([row["smd_after"], row["smd_before"]], [i, i], color="gray", lw=0.6, zorder=1)
    ax.axvline(0.1, color="black", ls="--", lw=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(d["feature"], fontsize=8)
    ax.set_xlabel("|Standardized Mean Difference|")
    ax.set_title(title or "Covariate balance (love plot)")
    ax.legend()
    return _save(fig, out_dir, name)
