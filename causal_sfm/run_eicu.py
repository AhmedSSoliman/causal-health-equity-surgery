"""eICU-CRD SFM pipeline (multi-center US ICU cohort). Run standalone or from main.py.

    python -m causal_sfm.run_eicu [--no-cache] [--bootstrap N]

Runs the decomposition on all eICU hospitals and, separately, on hospitals in the
US South region, so the ICU results can be compared with the Florida registry.
"""
import argparse
import json
import os

from .pipeline import (balance, config, decomposition, heterogeneous,
                       interaction, plotting, tipping_over)
from .pipeline import cohort_eicu as coh

OUTCOMES = {
    "mortality": "In-Hospital Mortality",
    "icu_readmit_30d": "ICU Readmission (30-day, same hospitalization)",
    "aki_kdigo": "AKI (coarse KDIGO, creatinine)",
}


def _decompose_all(df, n_bootstrap, out_dir, tag, label_prefix):
    res_out = {}
    for col, label in OUTCOMES.items():
        print(f"\n--- {label_prefix}: {label} ---")
        res = decomposition.decompose_with_ci(
            df, col, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL, n_bootstrap=n_bootstrap)
        print(res)
        plotting.plot_decomposition(res, out_dir, f"decomp_{tag}{col}.png",
                                    title=f"{label_prefix} — {label}")
        res_out[col] = {"label": label, **res.as_dict(pp=True), "ci": res.ci, "n": res.n}
    return res_out


def run(use_cache=True, n_bootstrap=config.N_BOOTSTRAP, out_dir=None):
    out_dir = out_dir or os.path.join(config.OUTPUT_DIR, "eicu")
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 70)
    print("eICU-CRD — building cohort")
    print("=" * 70)
    df = coh.build_cohort(use_cache=use_cache)
    south = df[df["region"] == "South"].reset_index(drop=True)
    print(f"Cohort: {len(df):,} ICU stays | White={int((df['race_majority']==1).sum()):,} "
          f"African-American={int((df['race_majority']==0).sum()):,} | South: {len(south):,}")

    results = {"cohort": "eICU-CRD", "n": len(df), "n_south": len(south),
               "outcomes": _decompose_all(df, n_bootstrap, out_dir, "", "eICU"),
               "outcomes_south": _decompose_all(south, n_bootstrap, out_dir, "south_", "eICU South")}

    print("\n--- Heterogeneous direct effects (mortality) ---")
    het = heterogeneous.compute_heterogeneous_effects(
        df, "mortality", coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL,
        age_bins=[18, 50, 65, 75, 200], age_labels=["18-50", "51-65", "66-75", "76+"])
    het.to_csv(os.path.join(out_dir, "heterogeneous_effects.csv"), index=False)
    plotting.plot_heterogeneous(het, out_dir, "heterogeneous.png", "eICU — Heterogeneous DE (mortality)")

    print("--- Tipping-over ---")
    rr = tipping_over.admission_risk_ratios(df)
    rr.to_csv(os.path.join(out_dir, "tipping_over.csv"), index=False)
    rr_s = tipping_over.admission_risk_ratios(south)
    rr_s.to_csv(os.path.join(out_dir, "tipping_over_south.csv"), index=False)
    plotting.plot_tipping_over(rr, out_dir, "tipping_over.png", "eICU — ICU admission risk ratios")
    results["tipping_over"] = rr.to_dict(orient="records")
    results["tipping_over_south"] = rr_s.to_dict(orient="records")

    print("--- Covariate balance (IPW) ---")
    ZW = decomposition.build_ZW(df, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)
    love, ps_auc, _ = balance.propensity_and_balance(df, ZW)
    love.to_csv(os.path.join(out_dir, "love_plot.csv"), index=False)
    plotting.plot_love(love, out_dir, "love_plot.png", f"eICU — Covariate balance (PS AUC={ps_auc:.3f})")
    nb, na = balance.imbalance_counts(love)
    results["balance"] = {"ps_auc": ps_auc, "imbalanced_before": nb, "imbalanced_after": na}

    print("--- Interaction / additivity ---")
    results["interaction"] = interaction.interaction_test(
        df, "mortality", coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)

    # Descriptives by race for Table 1
    desc = df.groupby("race_majority").agg(
        n=("patientunitstayid", "size"), age_median=("age", "median"),
        male=("sex_male", "mean"), cci_median=("cci", "median"), aps_median=("aps_apache", "median"),
        mortality=("mortality", "mean"), readmit=("icu_readmit_30d", "mean"),
        aki=("aki_kdigo", "mean"), south=("region_south", "mean"))
    desc.to_csv(os.path.join(out_dir, "descriptives.csv"))

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\neICU outputs written to {out_dir}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="re-read sources, refresh caches")
    ap.add_argument("--bootstrap", type=int, default=config.N_BOOTSTRAP)
    args = ap.parse_args()
    run(use_cache=not args.no_cache, n_bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()
