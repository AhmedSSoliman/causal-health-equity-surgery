"""IPW propensity model and covariate balance (love plot data).

Fits a propensity-for-race model, computes standardized mean differences
(SMD) for each covariate before and after inverse-probability weighting, and
reports how many covariates remain imbalanced (|SMD| > 0.1).
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def _smd(values, weights, group):
    """Standardized mean difference between majority (1) and minority (0)."""
    maj = group == 1
    mn = group == 0

    def wmean(v, w, m):
        w = w[m]
        return np.sum(v[m] * w) / np.sum(w)

    def wvar(v, w, m, mu):
        w = w[m]
        return np.sum(w * (v[m] - mu) ** 2) / np.sum(w)

    mu_maj = wmean(values, weights, maj)
    mu_min = wmean(values, weights, mn)
    var_maj = wvar(values, weights, maj, mu_maj)
    var_min = wvar(values, weights, mn, mu_min)
    pooled = np.sqrt((var_maj + var_min) / 2)
    return 0.0 if pooled == 0 else (mu_maj - mu_min) / pooled


def propensity_and_balance(df, ZW, random_state=config.RANDOM_STATE):
    """Fit race propensity model, compute IPW, and return (love_df, ps_auc, weights).

    love_df columns: feature, smd_before, smd_after.
    """
    race = df["race_majority"].values.astype(int)
    X = ZW.values

    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])
    model.fit(X, race)
    ps = model.predict_proba(X)[:, 1]
    ps_auc = roc_auc_score(race, ps)

    # Stabilized IPW
    eps = 1e-6
    ps = np.clip(ps, eps, 1 - eps)
    p_treat = race.mean()
    weights = np.where(race == 1, p_treat / ps, (1 - p_treat) / (1 - ps))

    unit_w = np.ones(len(df))
    rows = []
    for j, feat in enumerate(ZW.columns):
        col = pd.to_numeric(ZW.iloc[:, j], errors="coerce").fillna(0).values
        rows.append({
            "feature": feat,
            "smd_before": abs(_smd(col, unit_w, race)),
            "smd_after": abs(_smd(col, weights, race)),
        })
    love_df = pd.DataFrame(rows).sort_values("smd_before", ascending=False).reset_index(drop=True)
    return love_df, float(ps_auc), weights


def imbalance_counts(love_df, threshold=0.1):
    """Return (n_before, n_after) covariates with |SMD| > threshold."""
    return (
        int((love_df["smd_before"] > threshold).sum()),
        int((love_df["smd_after"] > threshold).sum()),
    )
