"""Tipping-over analysis: population-level ICU admission risk ratios.

Compares the per-capita rate of ICU admission for minority vs majority
patients, by admission type. A risk ratio < 1 means minority patients are
under-represented relative to population share (the access-barrier / survival
paradox mechanism); > 1 means over-represented.

In IDEALIST the novel finding is RR > 1 for surgical emergencies (AA patients
over-represented), reversing the medical-ICU pattern in Plecko et al.
"""
import numpy as np
import pandas as pd


def admission_risk_ratios(df, admission_col="admission_type_sfm",
                          denominators=None):
    """Compute RR (minority/majority) of ICU admission by admission type.

    Args:
        df: cohort with ``race_majority`` and ``admission_col``.
        admission_col: column holding admission-type category.
        denominators: optional {"majority": N_maj, "minority": N_min} population
            counts for a per-capita rate. If None, within-cohort counts are used
            (interpretable as composition ratios rather than true per-capita RR).

    Returns:
        DataFrame with columns: admission_type, n_maj, n_min, RR, log_RR.
    """
    if denominators is None:
        denominators = {
            "majority": int((df["race_majority"] == 1).sum()),
            "minority": int((df["race_majority"] == 0).sum()),
        }

    rows = []
    for adm in sorted(df[admission_col].dropna().unique()):
        sub = df[df[admission_col] == adm]
        n_maj = int((sub["race_majority"] == 1).sum())
        n_min = int((sub["race_majority"] == 0).sum())
        rate_maj = n_maj / denominators["majority"] if denominators["majority"] else np.nan
        rate_min = n_min / denominators["minority"] if denominators["minority"] else np.nan
        rr = (rate_min / rate_maj) if rate_maj else np.nan
        rows.append({
            "admission_type": adm, "n_maj": n_maj, "n_min": n_min,
            "RR": rr, "log_RR": np.log(rr) if rr and rr > 0 else np.nan,
        })
    return pd.DataFrame(rows)
