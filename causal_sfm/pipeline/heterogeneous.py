"""Heterogeneous direct effects by age stratum x admission type.

Estimates the direct effect of race within age-by-admission-type subgroups,
reproducing the analysis behind Plecko et al. Fig. 4.
"""
import numpy as np
import pandas as pd

from . import config
from .decomposition import decompose_spec


# Strata with fewer minority patients than this are reported as missing.
MIN_MINORITY = 20


def compute_heterogeneous_effects(df, outcome_col, confounder_cols, mediator_cols,
                                  categorical_cols, age_col="age", admission_col="admission_type_sfm",
                                  age_bins=None, age_labels=None):
    """Return a tidy DataFrame of direct effects per (age stratum x admission type).

    Each cell runs the full SFM decomposition on that subgroup and reports DE (pp).
    Subgroups with too few patients or only one race group are skipped.
    """
    if age_bins is None:
        # Default: quartiles of age
        qs = df[age_col].quantile([0, 0.25, 0.5, 0.75, 1.0]).values
        age_bins = list(np.unique(qs))
        age_labels = [f"Q{i+1}" for i in range(len(age_bins) - 1)]

    df = df.copy()
    df["_age_stratum"] = pd.cut(df[age_col], bins=age_bins, labels=age_labels, include_lowest=True)

    rows = []
    for adm in sorted(df[admission_col].dropna().unique()):
        for stratum in age_labels:
            sub = df[(df[admission_col] == adm) & (df["_age_stratum"] == stratum)]
            sub = sub.dropna(subset=[outcome_col])
            if len(sub) < 50 or (sub["race_majority"] == 1).sum() == 0 or (sub["race_majority"] == 0).sum() < MIN_MINORITY:
                rows.append({"admission_type": adm, "age_stratum": stratum,
                             "n": len(sub), "DE_pp": np.nan})
                continue
            try:
                res = decompose_spec(sub, outcome_col, confounder_cols,
                                     mediator_cols, categorical_cols, n_splits=3)
                rows.append({"admission_type": adm, "age_stratum": stratum,
                             "n": len(sub), "DE_pp": res.DE * 100})
            except Exception:
                rows.append({"admission_type": adm, "age_stratum": stratum,
                             "n": len(sub), "DE_pp": np.nan})
    return pd.DataFrame(rows)
