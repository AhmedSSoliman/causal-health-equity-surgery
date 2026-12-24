"""Full MIMIC-IV SFM pipeline. Run standalone or imported by main.py.

    python -m causal_sfm.run_mimic [--no-cache] [--bootstrap N]

Writes decomposition tables, figures, and a results dict for the MIMIC-IV
benchmark replication (mortality outcome).
"""
import argparse
import json
import os

from .pipeline import (balance, config, decomposition, heterogeneous,
                       interaction, plotting, tipping_over)
from .pipeline import cohort_mimic as coh

OUTCOMES = {
    "mortality": "In-Hospital Mortality",
    "icu_readmit_30d": "ICU Readmission (30-day)",
    "aki_kdigo": "AKI (coarse KDIGO, creatinine)",
}


def run(use_cache=True, n_bootstrap=config.N_BOOTSTRAP, out_dir=None):
    out_dir = out_dir or os.path.join(config.OUTPUT_DIR, "mimic")
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 70)
    print("MIMIC-IV — building cohort")
    print("=" * 70)
    df = coh.build_cohort(use_cache=use_cache)
    print(f"Cohort: {len(df):,} ICU stays | "
          f"White={int((df['race_majority']==1).sum()):,} "
          f"Black={int((df['race_majority']==0).sum()):,}")

    ZW = decomposition.build_ZW(df, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)

    results = {"cohort": "MIMIC-IV", "n": len(df), "outcomes": {}}
    for col, label in OUTCOMES.items():
        print(f"\n--- {label} ---")
        res = decomposition.decompose_with_ci(
            df, col, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL, n_bootstrap=n_bootstrap)
        print(res)
        plotting.plot_decomposition(res, out_dir, f"decomp_{col}.png", title=f"MIMIC-IV — {label}")
        results["outcomes"][col] = {"label": label, **res.as_dict(pp=True), "ci": res.ci, "n": res.n}

    print("\n--- Heterogeneous direct effects ---")
    het = heterogeneous.compute_heterogeneous_effects(
        df, "mortality", coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL,
        age_bins=[18, 50, 65, 75, 200], age_labels=["18-50", "51-65", "66-75", "76+"])
    het.to_csv(os.path.join(out_dir, "heterogeneous_effects.csv"), index=False)
    plotting.plot_heterogeneous(het, out_dir, "heterogeneous.png", "MIMIC-IV — Heterogeneous DE (mortality)")

    print("--- Tipping-over ---")
    rr = tipping_over.admission_risk_ratios(df)
    rr.to_csv(os.path.join(out_dir, "tipping_over.csv"), index=False)
    plotting.plot_tipping_over(rr, out_dir, "tipping_over.png", "MIMIC-IV — ICU admission risk ratios")
    results["tipping_over"] = rr.to_dict(orient="records")

    print("--- Covariate balance (IPW) ---")
    love, ps_auc, _ = balance.propensity_and_balance(df, ZW)
    love.to_csv(os.path.join(out_dir, "love_plot.csv"), index=False)
    plotting.plot_love(love, out_dir, "love_plot.png", f"MIMIC-IV — Covariate balance (PS AUC={ps_auc:.3f})")
    nb, na = balance.imbalance_counts(love)
    results["balance"] = {"ps_auc": ps_auc, "imbalanced_before": nb, "imbalanced_after": na}

    print("--- Interaction / additivity ---")
    results["interaction"] = interaction.interaction_test(
        df, "mortality", coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nMIMIC-IV outputs written to {out_dir}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="re-read sources, refresh caches")
    ap.add_argument("--bootstrap", type=int, default=config.N_BOOTSTRAP)
    args = ap.parse_args()
    run(use_cache=not args.no_cache, n_bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()
