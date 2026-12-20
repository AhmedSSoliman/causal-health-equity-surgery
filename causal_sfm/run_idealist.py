"""Full IDEALIST SFM pipeline. Run standalone or imported by main.py.

    python -m causal_sfm.run_idealist [--no-cache] [--bootstrap N]

Writes decomposition tables, figures, and a results dict for all IDEALIST
outcomes (mortality, ICU post-op, AKI surgery-to-discharge, AKI adm-to-disch).
"""
import argparse
import json
import os

import pandas as pd

from .pipeline import (balance, config, decomposition, heterogeneous,
                       interaction, plotting, tipping_over)
from .pipeline import cohort_idealist as coh

OUTCOMES = {
    "mortality": "In-Hospital Mortality",
    "icu_postop": "ICU Post-Operative Admission",
    "icu_any_30d": "Any ICU Stay Within 30 Days of Admission",
    "aki_postop": "AKI Surgery-to-Discharge (RQ3)",
    "aki_postop_adm": "AKI Admission-to-Discharge",
}

# Sensitivity of the direct effect to where (site) and what kind (specialty) of
# surgery. Whether these are confounders or mediators is a modelling decision, so both
# are reported: (confounders, mediators, confounder categoricals, mediator categoricals).
NO_SVI = [c for c in coh.CONFOUNDERS if "svi" not in c]
SENSITIVITY = {
    "site_Z": ("Site as confounder", coh.CONFOUNDERS, coh.MEDIATORS, ["site"], coh.CATEGORICAL),
    "site_specialty_Z": ("Site and specialty as confounders",
                         coh.CONFOUNDERS, coh.MEDIATORS, coh.CARE_SETTING, coh.CATEGORICAL),
    "site_specialty_W": ("Site and specialty as mediators",
                         coh.CONFOUNDERS, coh.MEDIATORS, [], coh.CATEGORICAL + coh.CARE_SETTING),
    "no_svi": ("Without neighborhood SVI", NO_SVI, coh.MEDIATORS, [], coh.CATEGORICAL),
}


def run_sensitivity(df, out_dir, n_bootstrap, outcomes=OUTCOMES):
    """Decompose each outcome under each alternative specification; save after each run."""
    out = {}
    for spec, (label, conf, med, conf_cat, med_cat) in SENSITIVITY.items():
        for col in outcomes:
            res = decomposition.decompose_with_ci(
                df, col, conf, med, med_cat, n_bootstrap=n_bootstrap,
                confounder_categorical=conf_cat, cluster_col=config.IDEALIST_PATIENT_KEY)
            print(f"[{label}] {res}")
            out.setdefault(spec, {"label": label, "outcomes": {}})["outcomes"][col] = {
                **res.as_dict(pp=True), "ci": res.ci, "n": res.n}
            with open(os.path.join(out_dir, "sensitivity.json"), "w") as f:
                json.dump(out, f, indent=2, default=float)
    return out


# ---------------------------------------------------------------------------
# Split run (2026-12-18). The single job ran out of memory, so the work is split:
#   1. --stage build   builds the cohort once and caches only the needed columns
#   2. --stage task    one Slurm array task per primary outcome, sensitivity run,
#                      or the secondary analyses; each saves its own file in parts/
#   3. --stage merge   combines the parts into results.json and sensitivity.json
# ---------------------------------------------------------------------------
SLIM_CACHE = "causal_sfm_idealist_cohort_slim.pkl"
SLIM_COLUMNS = list(dict.fromkeys(
    ["race_majority", config.IDEALIST_PATIENT_KEY, "age", *OUTCOMES, *coh.CONFOUNDERS,
     *coh.MEDIATORS, *coh.CATEGORICAL, *coh.CARE_SETTING]))
TASKS = ([("primary", col) for col in OUTCOMES]
         + [("sensitivity", spec, col) for spec in SENSITIVITY for col in OUTCOMES]
         + [("secondary",)])


def _slim_path():
    return os.path.join(config.CACHE_DIR, SLIM_CACHE)


def build_slim(use_cache=True):
    """Build the cohort once and keep only the analysis columns (patient-level: cache only)."""
    df = coh.build_cohort(use_cache=use_cache)
    df = df[[c for c in SLIM_COLUMNS if c in df.columns]].copy()
    df.to_pickle(_slim_path())
    print(f"Saved {len(df):,} encounters x {df.shape[1]} columns to {_slim_path()}")


def _parts_dir(out_dir):
    d = os.path.join(out_dir, "parts")
    os.makedirs(d, exist_ok=True)
    return d


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def _descriptives(df):
    from .run_descriptives import _describe
    return _describe(
        df,
        cont={"age_z": "Age, median [IQR]", "cci": "CCI, median [IQR]",
              "sofa_periop": "SOFA before surgery, median [IQR]",
              "ses_svi_theme1": "SVI RPL Theme 1, median [IQR]"},
        binary={"sex_male": "Male, %", "sofa_miss": "No SOFA before surgery, %"},
        pct_outcomes={"mortality": "In-hospital mortality, %",
                      "icu_postop": "ICU post-op admission, %",
                      "icu_any_30d": "Any ICU stay within 30d of admission, %",
                      "aki_postop": "AKI surgery-to-discharge, %",
                      "aki_postop_adm": "AKI admission-to-discharge, %"})


def run_task(task_id, n_bootstrap=config.N_BOOTSTRAP, out_dir=None):
    out_dir = out_dir or os.path.join(config.OUTPUT_DIR, "idealist")
    parts = _parts_dir(out_dir)
    task = TASKS[task_id]
    print(f"Task {task_id}: {task}", flush=True)
    df = pd.read_pickle(_slim_path())
    P = config.IDEALIST_PATIENT_KEY

    if task[0] == "primary":
        col = task[1]
        res = decomposition.decompose_with_ci(
            df, col, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL,
            n_bootstrap=n_bootstrap, cluster_col=P)
        print(res, flush=True)
        _dump({"label": OUTCOMES[col], **res.as_dict(pp=True), "ci": res.ci, "n": res.n},
              os.path.join(parts, f"primary_{col}.json"))
    elif task[0] == "sensitivity":
        spec, col = task[1], task[2]
        label, conf, med, conf_cat, med_cat = SENSITIVITY[spec]
        res = decomposition.decompose_with_ci(
            df, col, conf, med, med_cat, n_bootstrap=max(2, min(n_bootstrap, 200)),
            confounder_categorical=conf_cat, cluster_col=P)
        print(f"[{label}] {res}", flush=True)
        _dump({"spec": spec, "label": label, "outcome": col, **res.as_dict(pp=True),
               "ci": res.ci, "n": res.n},
              os.path.join(parts, f"sensitivity_{spec}_{col}.json"))
    else:
        primary = "icu_postop"
        out = {}
        desc = _descriptives(df)
        pd.DataFrame([{"Variable": k, "White": v["maj"], "AA": v["min"]} for k, v in desc.items()]
                     ).to_csv(os.path.join(out_dir, "descriptives.csv"), index=False)
        het = heterogeneous.compute_heterogeneous_effects(
            df, primary, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)
        het.to_csv(os.path.join(out_dir, "heterogeneous_effects.csv"), index=False)
        plotting.plot_heterogeneous(het, out_dir, "heterogeneous.png",
                                    "IDEALIST — Heterogeneous DE (ICU post-op)")
        rr = tipping_over.admission_risk_ratios(df)
        rr.to_csv(os.path.join(out_dir, "tipping_over.csv"), index=False)
        plotting.plot_tipping_over(rr, out_dir, "tipping_over.png", "IDEALIST — ICU admission risk ratios")
        out["tipping_over"] = rr.to_dict(orient="records")
        ZW = decomposition.build_ZW(df, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)
        love, ps_auc, _ = balance.propensity_and_balance(df, ZW)
        love.to_csv(os.path.join(out_dir, "love_plot.csv"), index=False)
        plotting.plot_love(love, out_dir, "love_plot.png",
                           f"IDEALIST — Covariate balance (PS AUC={ps_auc:.3f})")
        nb, na = balance.imbalance_counts(love)
        out["balance"] = {"ps_auc": ps_auc, "imbalanced_before": nb, "imbalanced_after": na}
        out["interaction"] = interaction.interaction_test(
            df, primary, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)
        _dump(out, os.path.join(parts, "secondary.json"))
    print(f"Task {task_id} done", flush=True)


def merge(out_dir=None):
    """Combine the per-task files; fail loudly if any part is missing."""
    out_dir = out_dir or os.path.join(config.OUTPUT_DIR, "idealist")
    parts = _parts_dir(out_dir)
    n = int(pd.read_pickle(_slim_path()).shape[0])
    load = lambda name: json.load(open(os.path.join(parts, name)))
    missing = [t for t in TASKS if not os.path.exists(os.path.join(parts, (
        f"primary_{t[1]}.json" if t[0] == "primary" else
        f"sensitivity_{t[1]}_{t[2]}.json" if t[0] == "sensitivity" else "secondary.json")))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} parts missing: {missing}")
    results = {"cohort": "IDEALIST", "n": n, "outcomes": {}}
    for col, label in OUTCOMES.items():
        o = load(f"primary_{col}.json")
        results["outcomes"][col] = o
        res = decomposition.DecompositionResult(outcome=col, TV=o["TV"] / 100, DE=o["DE"] / 100,
                                                neg_IE=o["-IE"] / 100, neg_CE=o["-CE"] / 100, n=o["n"])
        res.ci = o["ci"]
        plotting.plot_decomposition(res, out_dir, f"decomp_{col}.png", title=f"IDEALIST — {label}")
    sens = {}
    for spec, (label, *_rest) in SENSITIVITY.items():
        sens[spec] = {"label": label, "outcomes": {}}
        for col in OUTCOMES:
            o = load(f"sensitivity_{spec}_{col}.json")
            sens[spec]["outcomes"][col] = {k: o[k] for k in ("TV", "DE", "-IE", "-CE", "ci", "n")}
    _dump(sens, os.path.join(out_dir, "sensitivity.json"))
    results["sensitivity"] = sens
    results.update(load("secondary.json"))
    _dump(results, os.path.join(out_dir, "results.json"))
    print(f"Merged {len(TASKS)} parts into {out_dir}/results.json and sensitivity.json")
    return results


def run(use_cache=True, n_bootstrap=config.N_BOOTSTRAP, out_dir=None):
    out_dir = out_dir or os.path.join(config.OUTPUT_DIR, "idealist")
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 70)
    print("IDEALIST — building cohort")
    print("=" * 70)
    df = coh.build_cohort(use_cache=use_cache)
    print(f"Cohort: {len(df):,} encounters | "
          f"White={int((df['race_majority']==1).sum()):,} "
          f"AA={int((df['race_majority']==0).sum()):,}")

    ZW = decomposition.build_ZW(df, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)

    results = {"cohort": "IDEALIST", "n": len(df), "outcomes": {}}
    for col, label in OUTCOMES.items():
        if col not in df.columns:
            continue
        print(f"\n--- {label} ---")
        res = decomposition.decompose_with_ci(
            df, col, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL, n_bootstrap=n_bootstrap,
            cluster_col=config.IDEALIST_PATIENT_KEY)
        print(res)
        plotting.plot_decomposition(res, out_dir, f"decomp_{col}.png", title=f"IDEALIST — {label}")
        results["outcomes"][col] = {"label": label, **res.as_dict(pp=True), "ci": res.ci, "n": res.n}

    # Checkpoint: the primary results survive if a later step fails.
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    print("\n--- Sensitivity: site, specialty, SVI ---")
    results["sensitivity"] = run_sensitivity(df, out_dir, max(2, min(n_bootstrap, 200)))

    # Primary outcome: heterogeneous effects, tipping-over, balance, interaction
    primary = "icu_postop"
    print("\n--- Heterogeneous direct effects (primary outcome) ---")
    het = heterogeneous.compute_heterogeneous_effects(
        df, primary, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)
    het.to_csv(os.path.join(out_dir, "heterogeneous_effects.csv"), index=False)
    plotting.plot_heterogeneous(het, out_dir, "heterogeneous.png", "IDEALIST — Heterogeneous DE (ICU post-op)")

    print("--- Tipping-over ---")
    rr = tipping_over.admission_risk_ratios(df)
    rr.to_csv(os.path.join(out_dir, "tipping_over.csv"), index=False)
    plotting.plot_tipping_over(rr, out_dir, "tipping_over.png", "IDEALIST — ICU admission risk ratios")
    results["tipping_over"] = rr.to_dict(orient="records")

    print("--- Covariate balance (IPW) ---")
    love, ps_auc, _ = balance.propensity_and_balance(df, ZW)
    love.to_csv(os.path.join(out_dir, "love_plot.csv"), index=False)
    plotting.plot_love(love, out_dir, "love_plot.png", f"IDEALIST — Covariate balance (PS AUC={ps_auc:.3f})")
    nb, na = balance.imbalance_counts(love)
    results["balance"] = {"ps_auc": ps_auc, "imbalanced_before": nb, "imbalanced_after": na}

    print("--- Interaction / additivity ---")
    results["interaction"] = interaction.interaction_test(
        df, primary, coh.CONFOUNDERS, coh.MEDIATORS, coh.CATEGORICAL)

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nIDEALIST outputs written to {out_dir}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="re-read sources, refresh caches")
    ap.add_argument("--bootstrap", type=int, default=config.N_BOOTSTRAP)
    ap.add_argument("--stage", choices=["all", "build", "task", "merge"], default="all",
                    help="all = single job (old behaviour); build/task/merge = split run")
    ap.add_argument("--task-id", type=int, default=None,
                    help=f"0 to {len(TASKS) - 1}; defaults to SLURM_ARRAY_TASK_ID")
    args = ap.parse_args()
    if args.stage == "build":
        build_slim(use_cache=not args.no_cache)
    elif args.stage == "task":
        tid = args.task_id if args.task_id is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        run_task(tid, n_bootstrap=args.bootstrap)
    elif args.stage == "merge":
        merge()
    else:
        run(use_cache=not args.no_cache, n_bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()
