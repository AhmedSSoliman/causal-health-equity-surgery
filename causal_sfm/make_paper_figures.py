"""Publication-quality figure generation for the Florida Causal Health Equity paper.

Reads ONLY the committed analysis outputs (results.json, *.csv under
``causal_sfm/outputs/<cohort>/`` and ``outputs/cross_registry_comparison.csv``)
so it is fast and reproducible without rebuilding either cohort. Produces a
consistent, high-resolution figure set (PNG at 300 dpi + vector PDF) under
``causal_sfm/outputs/figures/`` for both the manuscript and the progress report.

    python -m causal_sfm.make_paper_figures

Figures (manuscript figure number = file number + 1; the DAG is manuscript Figure 1)
  fig_dag_sfm                  Standard Fairness Model causal diagram (X, Z, W, Y)
  fig1_cohort_characteristics  Grouped bars: outcome rates by race, both cohorts
  fig2_decomposition_grid      SFM waterfall-style bars for every outcome/cohort
  fig3_heterogeneous           Direct-effect heatmaps (admission type x age)
  fig4_tipping_over            Admission risk ratios (log scale) by admission type
  fig5_love_plots              Covariate balance before/after IPW, both cohorts
  fig6_cross_registry          Cross-registry component comparison (incl. Plecko)
  fig7_indirect_effect         The -IE estimate for every outcome, against the Plecko range
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless compute node
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_BASE = os.path.join(HERE, "outputs")
FIG_DIR = os.path.join(OUT_BASE, "figures")

# UF-aligned, colorblind-safe palette
NAVY = "#003087"       # positive / direct
CRIMSON = "#A6192E"    # negative
TEAL = "#008577"       # confounded
AMBER = "#E8A33D"      # indirect / accent
GREY = "#6B7280"
WHITE_GRP = "#4C72B0"  # majority group
AA_GRP = "#DD8452"     # minority group

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 9,
})

COMPONENTS = ["TV", "DE", "-IE", "-CE"]
COMP_COLORS = {"TV": GREY, "DE": NAVY, "-IE": AMBER, "-CE": TEAL}

OUTCOME_LABELS = {
    "mortality": "In-hospital\nmortality",
    "icu_postop": "ICU post-op\nadmission",
    "icu_readmit_30d": "ICU readmission\n(30-day)",
    "icu_any_30d": "Any ICU stay\n(30-day)",
    "aki_postop": "AKI\n(surg-disch)",
    "aki_postop_adm": "AKI\n(adm-disch)",
    "aki_kdigo": "AKI\n(coarse KDIGO)",
}


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _load_json(cohort):
    with open(os.path.join(OUT_BASE, cohort, "results.json")) as f:
        return json.load(f)


def _load_csv(cohort, name):
    path = os.path.join(OUT_BASE, cohort, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _save(fig, stem):
    os.makedirs(FIG_DIR, exist_ok=True)
    png = os.path.join(FIG_DIR, stem + ".png")
    pdf = os.path.join(FIG_DIR, stem + ".pdf")
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {png}")
    return png


def _annotate_bars(ax, bars, vals, fmt="{:+.2f}", dy=0.0, fs=8):
    for b, v in zip(bars, vals):
        ax.annotate(fmt.format(v),
                    (b.get_x() + b.get_width() / 2,
                     b.get_height() + (dy if v >= 0 else -dy)),
                    ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=fs, color="black")


# ---------------------------------------------------------------------------
# Figure 1 — Outcome rates by race
# ---------------------------------------------------------------------------
def fig1_cohort_characteristics():
    rows = {
        "IDEALIST": ("White", "AA", _load_csv("idealist", "descriptives.csv")),
        "MIMIC-IV": ("White", "Black", _load_csv("mimic", "descriptives.csv")),
    }
    pct_rows = ["mortality", "ICU post-op admission", "ICU readmission",
                "AKI"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (cohort, (maj, mino, desc)) in zip(axes, rows.items()):
        labels, maj_v, min_v = [], [], []
        for d in desc:
            var = d["Variable"]
            if "%" not in var:
                continue
            if not any(k.lower() in var.lower() for k in
                       ["mortality", "icu", "aki"]):
                continue
            labels.append(var.replace(", %", "").replace("admission", "adm.")
                          .replace("surgery-to-discharge", "surg-disch")
                          .replace("admission-to-discharge", "adm-disch")
                          .replace("(coarse KDIGO)", "KDIGO"))
            maj_v.append(float(d[maj].rstrip("%")))
            min_v.append(float(d[mino].rstrip("%")))
        x = np.arange(len(labels))
        w = 0.38
        b1 = ax.bar(x - w / 2, maj_v, w, label=maj, color=WHITE_GRP)
        b2 = ax.bar(x + w / 2, min_v, w, label=mino, color=AA_GRP)
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{b.get_height():.1f}",
                            (b.get_x() + b.get_width() / 2, b.get_height()),
                            ha="center", va="bottom", fontsize=7.5)
        ax.set_title(f"{cohort}")
        ax.set_ylabel("Outcome rate (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
        ax.legend(title="Race")
        ax.margins(y=0.18)
    fig.suptitle("Figure 1. Outcome rates by race and cohort",
                 fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, "fig1_cohort_characteristics")


# ---------------------------------------------------------------------------
# Figure 2 — SFM decomposition grid
# ---------------------------------------------------------------------------
def _decomp_panel(ax, o, title):
    vals = [o["TV"], o["DE"], o["-IE"], o["-CE"]]
    ci = o.get("ci", {})
    colors = [COMP_COLORS[c] for c in COMPONENTS]
    bars = ax.bar(COMPONENTS, vals, color=colors, alpha=0.9, zorder=3)
    for i, c in enumerate(COMPONENTS):
        if c in ci:
            lo, hi = ci[c]
            ax.plot([i, i], [lo, hi], color="black", lw=1.3, zorder=4)
            ax.plot([i - 0.08, i + 0.08], [lo, lo], color="black", lw=1.1)
            ax.plot([i - 0.08, i + 0.08], [hi, hi], color="black", lw=1.1)
    ax.axhline(0, color="black", lw=0.9, zorder=2)
    _annotate_bars(ax, bars, vals, fs=7.5, dy=0.01)
    ax.set_title(title, fontsize=10)
    ax.margins(y=0.25)


def fig2_decomposition_grid():
    panels = []
    idj, mij = _load_json("idealist"), _load_json("mimic")
    order_id = ["icu_postop", "icu_any_30d", "mortality",
                "aki_postop", "aki_postop_adm"]
    for k in order_id:
        panels.append(("IDEALIST", k, idj["outcomes"][k]))
    for k in ["mortality", "icu_readmit_30d", "aki_kdigo"]:
        panels.append(("MIMIC-IV", k, mij["outcomes"][k]))

    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow))
    axes = axes.ravel()
    for ax, (cohort, k, o) in zip(axes, panels):
        lbl = OUTCOME_LABELS.get(k, k).replace("\n", " ")
        _decomp_panel(ax, o, f"{cohort}\n{lbl}")
        ax.set_ylabel("Effect (pp)", fontsize=8)
    for ax in axes[len(panels):]:
        ax.axis("off")
    handles = [Patch(color=COMP_COLORS[c], label=c) for c in COMPONENTS]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), fontsize=10)
    fig.suptitle("Figure 2. SFM decomposition across all outcomes "
                 "(Majority − Minority; bars are 95% bootstrap CIs)",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    return _save(fig, "fig2_decomposition_grid")


# ---------------------------------------------------------------------------
# Figure 3 — Heterogeneous direct-effect heatmaps
# ---------------------------------------------------------------------------
def _het_matrix(rows):
    adm = []
    strat = []
    for r in rows:
        if r["admission_type"] not in adm:
            adm.append(r["admission_type"])
        if r["age_stratum"] not in strat:
            strat.append(r["age_stratum"])
    M = np.full((len(adm), len(strat)), np.nan)
    for r in rows:
        M[adm.index(r["admission_type"]), strat.index(r["age_stratum"])] = \
            float(r["DE_pp"])
    return adm, strat, M


def fig3_heterogeneous():
    specs = [("IDEALIST", "ICU post-op direct effect"),
             ("MIMIC-IV", "Mortality direct effect")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (cohort, sub) in zip(axes, specs):
        rows = _load_csv(cohort.split("-")[0].lower().replace("idealist", "idealist")
                         if "IDEAL" in cohort else "mimic",
                         "heterogeneous_effects.csv")
        adm, strat, M = _het_matrix(rows)
        vmax = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(strat)))
        ax.set_xticklabels(strat)
        ax.set_yticks(range(len(adm)))
        ax.set_yticklabels(adm)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center",
                            fontsize=8,
                            color="white" if abs(M[i, j]) > 0.6 * vmax else "black")
        ax.set_title(f"{cohort}\n{sub} (pp)", fontsize=10.5)
        ax.set_xlabel("Age stratum")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="DE (pp)")
    fig.suptitle("Figure 3. Heterogeneous direct effects by admission type "
                 "× age", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save(fig, "fig3_heterogeneous")


# ---------------------------------------------------------------------------
# Figure 4 — Tipping-over risk ratios
# ---------------------------------------------------------------------------
def fig4_tipping_over():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=False)
    for ax, (cohort, key, mino) in zip(
            axes, [("IDEALIST", "idealist", "AA"), ("MIMIC-IV", "mimic", "Black")]):
        rows = _load_csv(key, "tipping_over.csv")
        adm = [r["admission_type"] for r in rows]
        rr = [float(r["RR"]) for r in rows]
        y = np.arange(len(adm))
        colors = [CRIMSON if v > 1 else NAVY for v in rr]
        ax.barh(y, rr, color=colors, alpha=0.9, zorder=3)
        ax.axvline(1.0, color="black", lw=1.0, ls="--", zorder=2)
        for yi, v in zip(y, rr):
            ax.text(v, yi, f"  {v:.2f}", va="center",
                    ha="left" if v >= 1 else "left", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(adm)
        ax.set_xscale("log")
        ax.set_xlim(0.25, 2.0)
        ax.set_xticks([0.3, 0.5, 0.75, 1.0, 1.5, 2.0])
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(f"Risk ratio ({mino} / White), log scale")
        ax.set_title(cohort, fontsize=11)
    # shared caption-style legend
    handles = [Patch(color=CRIMSON, label="Over-representation (RR > 1)"),
               Patch(color=NAVY, label="Under-representation (RR < 1)")]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Figure 4. Tipping-over: admission risk ratios by admission type",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _save(fig, "fig4_tipping_over")


# ---------------------------------------------------------------------------
# Figure 5 — Love plots
# ---------------------------------------------------------------------------
def fig5_love_plots():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (cohort, key) in zip(axes, [("IDEALIST", "idealist"),
                                        ("MIMIC-IV", "mimic")]):
        rows = _load_csv(key, "love_plot.csv")
        rows = sorted(rows, key=lambda r: float(r["smd_before"]))
        feats = [r["feature"] for r in rows]
        before = [abs(float(r["smd_before"])) for r in rows]
        after = [abs(float(r["smd_after"])) for r in rows]
        y = np.arange(len(feats))
        ax.scatter(before, y, color=CRIMSON, label="Before IPW", zorder=3, s=34)
        ax.scatter(after, y, color=NAVY, label="After IPW", zorder=3, s=34)
        for yi, b, a in zip(y, before, after):
            ax.plot([a, b], [yi, yi], color=GREY, lw=0.8, zorder=2)
        ax.axvline(0.1, color="black", ls="--", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(feats, fontsize=7.5)
        ax.set_xlabel("|Standardized mean difference|")
        ax.set_title(cohort, fontsize=11)
        ax.legend(loc="lower right")
    fig.suptitle("Figure 5. Covariate balance before and after IPW "
                 "(dashed line = 0.10 threshold)",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, "fig5_love_plots")


# ---------------------------------------------------------------------------
# Figure 6 — Cross-registry comparison
# ---------------------------------------------------------------------------
def fig6_cross_registry():
    path = os.path.join(OUT_BASE, "cross_registry_comparison.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    # Keep mortality rows across registries for a like-for-like comparison,
    # plus the two headline IDEALIST perioperative outcomes.
    wanted = [
        ("ANZICS APD (Plecko)", "mortality", "ANZICS APD (Plecko)\nmortality"),
        ("MIMIC-IV (Plecko)", "mortality", "MIMIC-IV (Plecko)\nmortality"),
        ("MIMIC-IV (this work)", "mortality", "MIMIC-IV (this work)\nmortality"),
        ("IDEALIST (this work)", "mortality", "IDEALIST\nmortality"),
        ("IDEALIST (this work)", "icu_postop", "IDEALIST\nICU post-op"),
        ("IDEALIST (this work)", "icu_any_30d", "IDEALIST\nany ICU 30d"),
        ("eICU (this work)", "mortality", "eICU\nmortality"),
        ("eICU South (this work)", "mortality", "eICU South\nmortality"),
    ]
    lookup = {(r["cohort"], r["outcome"]): r for r in rows}
    labels, data = [], {c: [] for c in COMPONENTS}
    for cohort, outcome, lbl in wanted:
        r = lookup.get((cohort, outcome))
        if not r:
            continue
        labels.append(lbl)
        for c in COMPONENTS:
            data[c].append(float(r[c]))

    x = np.arange(len(labels))
    w = 0.2
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, c in enumerate(COMPONENTS):
        off = (i - 1.5) * w
        ax.bar(x + off, data[c], w, label=c, color=COMP_COLORS[c], alpha=0.9)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Effect (pp)")
    ax.legend(ncol=4, loc="upper left")
    ax.set_title("Figure 6. Cross-registry SFM comparison: the indirect effect "
                 "(−IE) is negative\nin every cohort, as in Plečko et al.'s ICU cohorts",
                 fontsize=12, fontweight="bold")
    ax.margins(y=0.15)
    fig.tight_layout()
    return _save(fig, "fig6_cross_registry")


# ---------------------------------------------------------------------------
# Figure 7: the indirect effect across outcomes
# ---------------------------------------------------------------------------
def fig7_indirect_effect():
    idj, mij = _load_json("idealist"), _load_json("mimic")
    items = []
    for k, o in idj["outcomes"].items():
        items.append((f"IDEALIST {OUTCOME_LABELS.get(k, k).replace(chr(10), ' ')}",
                      o["-IE"], o.get("ci", {}).get("-IE")))
    for k, o in mij["outcomes"].items():
        items.append((f"MIMIC-IV {OUTCOME_LABELS.get(k, k).replace(chr(10), ' ')}",
                      o["-IE"], o.get("ci", {}).get("-IE")))
    if os.path.exists(os.path.join(OUT_BASE, "eicu", "results.json")):
        ej = _load_json("eicu")
        for key, name in [("outcomes", "eICU"), ("outcomes_south", "eICU South")]:
            for k, o in ej[key].items():
                items.append((f"{name} {OUTCOME_LABELS.get(k, k).replace(chr(10), ' ')}",
                              o["-IE"], o.get("ci", {}).get("-IE")))
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    cis = [i[2] for i in items]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    ax.scatter(vals, y, color=AMBER, s=55, zorder=4, edgecolor="black", lw=0.6)
    for yi, v, ci in zip(y, vals, cis):
        if ci:
            ax.plot([ci[0], ci[1]], [yi, yi], color=GREY, lw=2.0, zorder=3)
    # reference band for Plecko's mediated effects
    ax.axvspan(-2.7, -1.3, color=CRIMSON, alpha=0.08, zorder=1)
    ax.axvline(0, color="black", lw=1.0, zorder=2)
    ax.text(-2.0, -0.45,
            "Plečko ICU −IE range", color=CRIMSON, fontsize=8,
            ha="center", va="top")
    ax.set_ylim(-0.9, len(labels) - 0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Indirect effect −IE (pp), with 95% bootstrap CI")
    ax.set_xlim(-4.5, 0.5)
    ax.set_title("Figure 7. The mediated (indirect) effect is negative for "
                 "every outcome\nin all three cohorts, offsetting part of the "
                 "direct effect",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig7_indirect_effect")


# ---------------------------------------------------------------------------
# Manuscript Figure 1: Standard Fairness Model causal diagram
# ---------------------------------------------------------------------------
def fig_dag_sfm():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.set_xlim(0, 6.3)
    ax.set_ylim(3.75, 0)
    ax.axis("off")
    nodes = {
        "X": ((0.05, 1.45, 1.75, 0.8), "#FDF0DC", AMBER,
              "X: Race (exposure)\nWhite vs.\nAfrican American/Black"),
        "Z": ((2.2, 0.05, 1.9, 0.85), "#E3ECF7", NAVY,
              "Z: Confounders\nAge, sex\nSVI RPL Theme 1 (IDEALIST)"),
        "W": ((2.05, 2.75, 2.2, 0.85), "#DDF1EE", TEAL,
              "W: Mediators\nAdmission type, SOFA, CCI,\nDRG group (13 categories)"),
        "Y": ((4.5, 1.45, 1.75, 0.8), "#F6E0E4", CRIMSON,
              "Y: Outcomes\nMortality, ICU post-op admission,\n30-day ICU readmission, AKI"),
    }
    for (x, y, w, h), fc, ec, text in nodes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=fc, ec=ec, lw=2))
        head, rest = text.split("\n", 1)
        ax.text(x + w / 2, y + h / 2 - 0.17, head, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 + 0.12, rest, ha="center", va="center", fontsize=7.5)

    def arrow(p, q, color="#333F48", style="-|>", ls="-", lw=1.6):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color,
                                     linestyle=ls, lw=lw))
    arrow((1.8, 1.85), (4.5, 1.85), NAVY, lw=2)            # X -> Y
    arrow((1.35, 2.25), (2.05, 3.17), AMBER, lw=2)         # X -> W
    arrow((4.25, 3.17), (4.95, 2.25), AMBER, lw=2)         # W -> Y
    arrow((3.15, 0.9), (3.15, 2.75))                       # Z -> W
    arrow((4.1, 0.65), (5.4, 1.45))                        # Z -> Y
    arrow((0.95, 1.45), (2.2, 0.65), TEAL, "<|-|>", "--")  # X <-> Z
    ax.text(2.52, 1.65, "DE", color=NAVY, fontweight="bold", ha="center")
    ax.text(0.78, 3.07, "IE: X → W → Y", color=AMBER, fontweight="bold", ha="center")
    ax.text(0.92, 0.67, "CE: X ↔ Z → Y", color=TEAL, fontweight="bold", ha="center")
    return _save(fig, "fig_dag_sfm")


def main():
    print(f"Writing figures to {FIG_DIR}")
    fig_dag_sfm()
    fig1_cohort_characteristics()
    fig2_decomposition_grid()
    fig3_heterogeneous()
    fig4_tipping_over()
    fig5_love_plots()
    fig6_cross_registry()
    fig7_indirect_effect()
    print("Done. 8 figures (PNG@300dpi + PDF) in outputs/figures/")


if __name__ == "__main__":
    main()
