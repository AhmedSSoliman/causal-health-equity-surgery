# causal-health-equity-surgery

Code for a causal decomposition of racial differences in surgical and intensive care unit (ICU) outcomes, using the Standard Fairness Model (SFM) of Plecko et al. (2024).

> **Status:** work in progress. The manuscript is in preparation, and results are not yet published. This repository contains code only; it contains no patient data and no results.

## What the analysis does

For each outcome, the difference in outcome rates between White and African-American/Black patients (the total variation, TV) is split into three parts:

**TV = DE + (−IE) + (−CE)**

| Part | Meaning |
|---|---|
| DE, direct effect | The difference that remains among patients with similar background and clinical factors |
| −IE, indirect effect | The part that runs through clinical factors (comorbidity, illness severity score, admission type and diagnosis group, together) |
| −CE, confounded effect | The part explained by background factors (age, sex and, where available, neighborhood socioeconomic status) |

All values are White minus African-American/Black, in percentage points. −CE is computed as TV − DE − (−IE), so the parts always add up to TV.

Estimation uses cross-fit nested-counterfactual G-computation with gradient-boosted trees, 5-fold cross-fitting and bootstrap confidence intervals. For cohorts with repeat patients, whole patients are resampled.

## Cohorts

| Cohort | Description | Access |
|---|---|---|
| IDEALIST | UF Health perioperative surgical registry | Restricted to approved UF Health investigators under IRB; not shared |
| MIMIC-IV v3.1 | ICU stays, Beth Israel Deaconess Medical Center, Boston | Credentialed access through PhysioNet |
| eICU-CRD v2.0 | ICU stays, 208 US hospitals | Credentialed access through PhysioNet |

## Repository layout

```
causal_sfm/
  pipeline/
    config.py            Data paths (from environment variables), column names, constants
    cohort_idealist.py   IDEALIST cohort builder
    cohort_mimic.py      MIMIC-IV cohort builder
    cohort_eicu.py       eICU-CRD cohort builder (all hospitals and a Southern subset)
    decomposition.py     SFM estimator and bootstrap
    heterogeneous.py     Direct effects by admission type and age
    tipping_over.py      Admission risk ratios by admission type
    balance.py           Propensity scores, weighting and balance (standardized mean differences)
    interaction.py       Additivity check (zero by construction)
    drg_mapper.py        ICD-9/ICD-10 codes to diagnosis groups
    io_utils.py          Cached loaders
    plotting.py          Plot helpers
  run_idealist.py        IDEALIST analysis, including site, specialty and SVI sensitivity analyses
  run_mimic.py           MIMIC-IV analysis
  run_eicu.py            eICU analysis
  main.py                Runs one or all cohorts and combines the results
  run_descriptives.py    Characteristics by race
  make_paper_figures.py  Figures as PNG and PDF
  word_native_figures.py Replaces figure pictures in a Word file with editable Word charts
scripts/
  run_slurm.sh           Slurm template for the full pipeline
  run_idealist_split.sh  Slurm template for the IDEALIST run in three stages
  run_mimic.sh           Slurm template for the MIMIC-IV run
```

## Setup

Python 3.11 or later:

```
pip install -r requirements.txt
```

Set the data locations as environment variables:

```
export MIMIC_ROOT=/path/to/mimiciv/3.1
export EICU_ROOT=/path/to/eicu-crd/2.0
export IDEALIST_ROOT=/path/to/idealist/cleaned     # approved UF Health users only
export CAUSAL_SFM_CACHE=/path/to/private/cache     # holds patient-level data: keep private
```

## Running

From the repository root:

```
python -m causal_sfm.main --cohort mimic --bootstrap 500
python -m causal_sfm.main --cohort eicu --bootstrap 500
```

IDEALIST needs about 128 GB of memory to build the cohort. Run it in three stages on a Slurm cluster (see `scripts/run_idealist_split.sh`): build the cohort once, run 26 tasks (5 main outcomes, 20 sensitivity analyses and the secondary analyses), then merge the results.

Results are written to `causal_sfm/outputs/`, which is excluded from version control.

## Data protection

Do not commit data or caches. The cache folder and run outputs contain or derive from patient-level data and are excluded by `.gitignore`. Follow the PhysioNet data use agreements for MIMIC-IV and eICU and the UF Health IRB terms for IDEALIST.

## Reference

Plecko D, Secombe P, Clarke A, et al. An algorithmic approach for causal health equity: a look at race differentials in intensive care unit (ICU) outcomes. 2024.

## Authors

Ahmed Soliman, Tezcan Ozrazgat-Baslanti, Drago Plecko, Azra Bihorac. University of Florida, and University of California, Los Angeles.

## License

MIT. See [LICENSE](LICENSE).
