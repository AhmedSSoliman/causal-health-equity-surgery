"""Florida Causal Health Equity — Standard Fairness Model pipeline.

Consolidated implementation of the four analysis notebooks
(IDEALIST, MIMIC, PRISMAp, combined) as a reusable Python package.

Modules:
    config          Data paths, column names, reference results, constants.
    io_utils        Cached loaders for the large /orange parquet sources.
    drg_mapper      Plecko 13-category ICD -> diagnosis group mapper.
    cohort_idealist IDEALIST cohort build (pre-op + outcomes + SOFA + DRG + SES).
    cohort_mimic    MIMIC-IV cohort build (first ICU stay + SOFA + DRG + CCI).
    decomposition   Cross-fit G-computation SFM estimator (TV = DE + -IE + -CE).
    heterogeneous   Heterogeneous direct effects by age x admission type.
    tipping_over    Population-level ICU admission risk ratios.
    balance         IPW propensity model and covariate balance (love plot).
    interaction     Bootstrap interaction / additivity tests.
    plotting        Figure helpers (all saved to disk).
"""

__version__ = "1.0.0"
