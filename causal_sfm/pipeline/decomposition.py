"""Standard Fairness Model decomposition: TV = DE + (-IE) + (-CE).

Cross-fit G-computation estimator. Plecko et al. (2024) use causal forests in
R; we use gradient-boosted regression as the nuisance model. The additive
identity holds exactly under this estimator (interaction residuals ~ 0), which
is reported as an estimator sensitivity note in the manuscript.

Notation (X = race, Z = confounders, W = mediators, Y = outcome):
    TV   = E[Y | X=maj] - E[Y | X=min]            (raw observed disparity)
    DE   = direct effect  (race effect not through W)
    -IE  = indirect effect (mediated through W)
    -CE  = confounded effect (spurious via Z)
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold

from . import config


@dataclass
class DecompositionResult:
    """SFM decomposition in proportion units (multiply by 100 for pp)."""
    outcome: str
    TV: float
    DE: float
    neg_IE: float
    neg_CE: float
    n: int
    ci: dict = field(default_factory=dict)  # {'TV': (lo, hi), ...}

    def as_dict(self, pp: bool = True):
        s = 100.0 if pp else 1.0
        return {"TV": self.TV * s, "DE": self.DE * s, "-IE": self.neg_IE * s, "-CE": self.neg_CE * s}

    def __str__(self):
        d = self.as_dict(pp=True)
        parts = [f"{k}={v:+.3f}" for k, v in d.items()]
        return f"[{self.outcome}, n={self.n}] " + "  ".join(parts) + " (pp)"


def build_ZW(df: pd.DataFrame, confounder_cols, mediator_cols, categorical_cols=None) -> pd.DataFrame:
    """Assemble the numeric Z+W feature matrix.

    Continuous/binary columns are coerced to numeric; each categorical column is
    one-hot encoded (drop_first). Missing values are filled with 0 after coercion.
    """
    categorical_cols = categorical_cols or []
    numeric = [c for c in (confounder_cols + mediator_cols) if c in df.columns]
    blocks = [df[numeric].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)]
    for c in categorical_cols:
        if c in df.columns:
            dummies = pd.get_dummies(df[c], prefix=c[:8], drop_first=True).astype(float)
            blocks.append(dummies.reset_index(drop=True))
    ZW = pd.concat(blocks, axis=1).fillna(0.0).astype(float)
    return ZW


def _nuisance_predictions(work, Z, W, Y, race, n_splits, random_state, groups=None):
    """Cross-fit the nuisances needed for a 3-way (DE / IE / CE) decomposition.

    Fits, per fold:
      - outcome models mu_x(Z, W) for each race x in {0, 1}
      - mediator-mean models E[mu_1(Z, W) | X=x0, Z] via regressing the majority
        model's predictions on Z within the minority group (the W-distribution
        contrast that isolates the indirect path)

    Returns arrays aligned to ``work``:
      mu1    = mu_1(Z_i, W_i)                      (majority outcome at own W)
      mu0    = mu_0(Z_i, W_i)                      (minority outcome at own W)
      m1_Wx0 = E_{W|X=0,Z_i}[ mu_1(Z_i, W) ]       (majority outcome, minority's W | Z)
      m1_Wx1 = E_{W|X=1,Z_i}[ mu_1(Z_i, W) ]       (majority outcome, majority's W | Z)

    Fix 2026-12-09: the indirect effect needs m1_Wx1. The earlier version compared
    m1_Wx0 with mu1 at the minority's own W, which is the same W distribution, so
    the indirect effect was zero by construction.
    """
    n = len(work)
    mu1 = np.zeros(n)
    mu0 = np.zeros(n)
    m1_Wx0 = np.zeros(n)
    m1_Wx1 = np.zeros(n)
    ZW = pd.concat([Z.reset_index(drop=True), W.reset_index(drop=True)], axis=1)

    if groups is None:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(work)
    else:
        # Keep all rows of a patient (and their bootstrap copies) in one fold.
        splits = GroupKFold(n_splits=n_splits).split(work, groups=groups)
    for tr, te in splits:
        maj = race[tr] == 1
        mn = race[tr] == 0
        if maj.sum() < 10 or mn.sum() < 10:
            continue
        # Outcome models per race
        o1 = HistGradientBoostingRegressor(max_depth=3, random_state=random_state)
        o0 = HistGradientBoostingRegressor(max_depth=3, random_state=random_state)
        o1.fit(ZW.iloc[tr][maj], Y[tr][maj])
        o0.fit(ZW.iloc[tr][mn], Y[tr][mn])
        mu1[te] = o1.predict(ZW.iloc[te])
        mu0[te] = o0.predict(ZW.iloc[te])

        # Mediator-distribution model: regress mu_1(Z,W) on Z within the MINORITY
        # training rows, giving E[ mu_1(Z,W) | X=0, Z ]. Evaluated at Z of test rows.
        pred_maj_on_min = o1.predict(ZW.iloc[tr][mn])
        w_model = HistGradientBoostingRegressor(max_depth=3, random_state=random_state)
        w_model.fit(Z.iloc[tr][mn], pred_maj_on_min)
        m1_Wx0[te] = w_model.predict(Z.iloc[te])

        # Same regression within the MAJORITY training rows: E[ mu_1(Z,W) | X=1, Z ].
        pred_maj_on_maj = o1.predict(ZW.iloc[tr][maj])
        w1_model = HistGradientBoostingRegressor(max_depth=3, random_state=random_state)
        w1_model.fit(Z.iloc[tr][maj], pred_maj_on_maj)
        m1_Wx1[te] = w1_model.predict(Z.iloc[te])
    return mu1, mu0, m1_Wx0, m1_Wx1


def decompose(df, ZW_unused, outcome_col, confounder_cols=None, mediator_cols=None,
              categorical_cols=None, n_splits=config.N_SPLITS,
              random_state=config.RANDOM_STATE, Z=None, W=None,
              confounder_categorical=None, cluster_col=None) -> DecompositionResult:
    """Run one SFM decomposition with a true 3-way (DE / IE / CE) split.

    Z (confounders) and W (mediators) must be separable for the indirect effect
    to be identified. Pass either the pre-split ``Z`` and ``W`` matrices, or the
    column specs (confounder_cols, mediator_cols, categorical_cols) to build them.
    The second positional arg is kept for backward compatibility and ignored when
    Z/W (or the specs) are provided.
    """
    work = df.dropna(subset=[outcome_col]).reset_index(drop=True)
    Y = work[outcome_col].values.astype(float)
    race = work["race_majority"].values
    groups = work[cluster_col].values if cluster_col else None

    if Z is None or W is None:
        if confounder_cols is None:
            # Backward-compat fallback: treat the whole ZW as W, empty Z (no IE).
            Z = pd.DataFrame(index=work.index)
            W = (ZW_unused.loc[work.index].reset_index(drop=True)
                 if len(ZW_unused) == len(df) else ZW_unused.reset_index(drop=True))
        else:
            Z = build_ZW(work, confounder_cols, [], confounder_categorical or [])
            W = build_ZW(work, [], mediator_cols or [], categorical_cols or [])
    else:
        Z = Z.loc[work.index].reset_index(drop=True) if len(Z) == len(df) else Z.reset_index(drop=True)
        W = W.loc[work.index].reset_index(drop=True) if len(W) == len(df) else W.reset_index(drop=True)

    maj_idx = np.where(race == 1)[0]
    min_idx = np.where(race == 0)[0]

    if len(Z.columns) == 0:
        # No confounders to separate -> fall back to 2-way (IE folded into identity)
        mu1, mu0, _, _ = _nuisance_predictions(work, pd.DataFrame(np.zeros((len(work), 1)),
                                                               columns=["_c"]), W, Y, race, n_splits, random_state, groups)
        tv = np.mean(Y[maj_idx]) - np.mean(Y[min_idx])
        de = np.mean(mu1[min_idx] - Y[min_idx])
        ce = np.mean(mu1[min_idx]) - np.mean(Y[maj_idx])
        neg_ie = tv - de - (-ce)
        return DecompositionResult(outcome=outcome_col, TV=tv, DE=de, neg_IE=neg_ie,
                                   neg_CE=-ce, n=len(work))

    mu1, mu0, m1_Wx0, m1_Wx1 = _nuisance_predictions(work, Z, W, Y, race, n_splits, random_state, groups)

    # Nested-counterfactual means evaluated on the minority population:
    #   E[Y_{x0}]            ~ observed minority outcome
    #   E[Y_{x1, W_{x0}}]    ~ m1_Wx0 : majority outcome model, minority W | Z
    #   E[Y_{x1}]            ~ m1_Wx1 : majority outcome model, majority W | Z
    y_x0 = np.mean(Y[min_idx])
    y_x1_Wx0 = np.mean(m1_Wx0[min_idx])
    y_x1 = np.mean(m1_Wx1[min_idx])

    tv = np.mean(Y[maj_idx]) - np.mean(Y[min_idx])
    # Direct: flip race holding W at the minority distribution
    de = y_x1_Wx0 - y_x0
    # Indirect (mediated through W): shift W from minority to majority distribution
    neg_ie = y_x1 - y_x1_Wx0
    # Confounded: residual via Z (shared causes of race and outcome)
    neg_ce = tv - de - neg_ie

    return DecompositionResult(
        outcome=outcome_col, TV=tv, DE=de, neg_IE=neg_ie, neg_CE=neg_ce, n=len(work)
    )


def decompose_spec(df, outcome_col, confounder_cols, mediator_cols, categorical_cols,
                   n_splits=config.N_SPLITS, random_state=config.RANDOM_STATE,
                   confounder_categorical=None, cluster_col=None):
    """Convenience wrapper: 3-way decomposition from column specs."""
    return decompose(df, None, outcome_col, confounder_cols=confounder_cols,
                     mediator_cols=mediator_cols, categorical_cols=categorical_cols,
                     n_splits=n_splits, random_state=random_state,
                     confounder_categorical=confounder_categorical, cluster_col=cluster_col)


# The gradient-boosting fits leak native memory on every replicate (gc does not
# recover it), so replicates run in short-lived processes of this many each.
BOOT_BATCH = 25


def _bootstrap_batch(start, stop, work, outcome_col, confounder_cols, mediator_cols,
                     categorical_cols, random_state, spec):
    """Run replicates start..stop-1; None marks a failed replicate.

    The random stream is replayed from the seed, so results do not depend on batching.
    """
    rng = np.random.default_rng(random_state)
    cluster_col = spec["cluster_col"]
    if cluster_col:
        codes = pd.factorize(work[cluster_col])[0]
        n_cl = codes.max() + 1
    out = []
    for i in range(stop):
        if cluster_col:
            # times each patient is drawn -> repeat all of that patient's rows
            draws = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)
        else:
            idx = rng.integers(0, len(work), len(work))
        if i < start:
            continue
        if cluster_col:
            idx = np.repeat(np.arange(len(work)), draws[codes])
        bs = work.iloc[idx].reset_index(drop=True)
        try:
            r = decompose_spec(bs, outcome_col, confounder_cols, mediator_cols,
                               categorical_cols, n_splits=3, random_state=random_state, **spec)
            out.append(r.as_dict(pp=False))
        except Exception as e:
            print(f"  replicate {i} failed: {e!r}", flush=True)
            out.append(None)
    return out


def decompose_with_ci(df, outcome_col, confounder_cols, mediator_cols, categorical_cols,
                      n_bootstrap=config.N_BOOTSTRAP, n_splits=config.N_SPLITS,
                      random_state=config.RANDOM_STATE, alpha=0.05,
                      confounder_categorical=None, cluster_col=None) -> DecompositionResult:
    """3-way decomposition with a bootstrap percentile CI on each component.

    With ``cluster_col`` (patient id), whole patients are resampled and kept in one
    cross-fitting fold, so CIs account for repeat encounters.
    """
    spec = dict(confounder_categorical=confounder_categorical, cluster_col=cluster_col)
    point = decompose_spec(df, outcome_col, confounder_cols, mediator_cols,
                           categorical_cols, n_splits, random_state, **spec)

    boot = {"TV": [], "DE": [], "-IE": [], "-CE": []}
    # Resample only the columns the decomposition uses: copying the full cohort frame
    # on every replicate ran a 500-replicate IDEALIST job out of memory (2026-12-18).
    needed = [outcome_col, "race_majority", *confounder_cols, *mediator_cols,
              *(categorical_cols or []), *(confounder_categorical or [])]
    if cluster_col:
        needed.append(cluster_col)
    needed = list(dict.fromkeys(c for c in needed if c in df.columns))
    work = df[needed].dropna(subset=[outcome_col]).reset_index(drop=True)

    if cluster_col and work[cluster_col].isna().any():
        raise ValueError(f"missing {cluster_col}")
    args = (work, outcome_col, confounder_cols, mediator_cols, categorical_cols,
            random_state, spec)
    failed = 0
    for start in range(0, n_bootstrap, BOOT_BATCH):
        stop = min(start + BOOT_BATCH, n_bootstrap)
        if n_bootstrap <= BOOT_BATCH:
            reps = _bootstrap_batch(start, stop, *args)
        else:
            # A new process per batch, so leaked memory returns to the system. An
            # out-of-memory kill raises BrokenProcessPool here instead of hanging.
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as ex:
                reps = ex.submit(_bootstrap_batch, start, stop, *args).result()
        for d in reps:
            if d is None:
                failed += 1
                continue
            for k in boot:
                boot[k].append(d[k])
        print(f"  bootstrap {stop}/{n_bootstrap}", flush=True)
    if failed:
        print(f"  WARNING: {failed}/{n_bootstrap} bootstrap replicates failed", flush=True)

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    point.ci = {
        k: (float(np.percentile(v, lo)) * 100, float(np.percentile(v, hi)) * 100)
        for k, v in boot.items() if v
    }
    return point
