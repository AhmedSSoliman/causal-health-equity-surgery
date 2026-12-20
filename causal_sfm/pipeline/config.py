"""Central configuration: data paths, column names, constants.

Data locations come from environment variables (see the repository README):
IDEALIST_ROOT, MIMIC_ROOT, EICU_ROOT and CAUSAL_SFM_CACHE.
"""
import os

# ──────────────────────────────────────────────────────────────────────────────
# Data roots
# ──────────────────────────────────────────────────────────────────────────────
MIMIC_ROOT = os.environ.get("MIMIC_ROOT", "")            # MIMIC-IV v3.1 folder (hosp/, icu/)
IDEALIST_CLEANED_ROOT = os.environ.get("IDEALIST_ROOT", "")  # IDEALIST cleaned 2025 extract

# ──────────────────────────────────────────────────────────────────────────────
# IDEALIST file glob patterns (60 batches each)
# ──────────────────────────────────────────────────────────────────────────────
VARS_PATTERN = os.path.join(
    IDEALIST_CLEANED_ROOT, "Variable_Generation/output/all_generated_variables_*.parquet"
)
OUTCOMES_PATTERN = os.path.join(
    IDEALIST_CLEANED_ROOT, "Outcome_Generation/output/outcome_final_*.parquet"
)
ICU_INTERVALS_PATTERN = os.path.join(
    IDEALIST_CLEANED_ROOT,
    "Outcome_Generation/intermediate/icu_intervals/icu_intervals_*.parquet",
)
SDOH_PATTERN = os.path.join(
    IDEALIST_CLEANED_ROOT,
    "Geocoded_SDOH_Linkage/linked_clinical_encounters_cleaned_*.parquet",
)
SOFA_PATTERN = os.path.join(IDEALIST_CLEANED_ROOT, "Sepsis/intermediate/sofa/sofa_*.csv")
DIAG_PATTERN = os.path.join(IDEALIST_CLEANED_ROOT, "diagnoses_cleaned_*.parquet")

# Join key: encounter_deiden_id_primary (NOT encounter_deiden_id — unreliable).
IDEALIST_ENCOUNTER_KEY = "encounter_deiden_id_primary"
IDEALIST_PATIENT_KEY = "patient_deiden_id"

# ──────────────────────────────────────────────────────────────────────────────
# MIMIC-IV table paths
# ──────────────────────────────────────────────────────────────────────────────
MIMIC_HOSP = os.path.join(MIMIC_ROOT, "hosp")
MIMIC_ICU = os.path.join(MIMIC_ROOT, "icu")

# ──────────────────────────────────────────────────────────────────────────────
# Cache directory for intermediate files. It holds patient-level data: keep it private.
# ──────────────────────────────────────────────────────────────────────────────
CACHE_DIR = os.environ.get("CAUSAL_SFM_CACHE", "/tmp")

# ──────────────────────────────────────────────────────────────────────────────
# AKI columns in the IDEALIST outcome files
#   - Race-corrected variant does NOT exist in any IDEALIST output.
#   - Primary RQ3 outcome: aki_surgery_disch_without_race_correction (~11%).
# ──────────────────────────────────────────────────────────────────────────────
AKI_PRIMARY = "aki_surgery_disch_without_race_correction"
AKI_SECONDARY = "aki_adm_disch_without_race_correction"
AKI_FLAG = "aki_flag"

# NOTE: icu_surgery_disch / mv_surgery_disch are CONTINUOUS (ICU/MV duration),
# not binary. The binary "post-op ICU admission" indicator is postop_icu_yn.
# icu_adm_30d is ALSO continuous: ICU DAYS within 30 days of hospital admission
# (icu_adm_30d_cal + icu_free_adm_30d_cal = 30 in every row). (icu_adm_30d > 0) is
# therefore "any ICU stay within 30 days of admission", NOT an ICU readmission.
IDEALIST_OUTCOME_FLAGS = [
    "hospital_mortality",
    "postop_icu_yn",
    "icu_adm_30d",          # ICU days -> binary icu_any_30d
    AKI_PRIMARY,
    AKI_SECONDARY,
    AKI_FLAG,
]

# ──────────────────────────────────────────────────────────────────────────────
# Race groups
# ──────────────────────────────────────────────────────────────────────────────
# Majority = White (1), Minority = African-American / Black (0)
# IDEALIST codes the minority group as "BLACK" (confirmed from pre-op, 2026-11-13).
IDEALIST_RACE_MAP = {"WHITE": 1, "BLACK": 0, "AA": 0}

# ──────────────────────────────────────────────────────────────────────────────
# Confounders / comorbidities
# ──────────────────────────────────────────────────────────────────────────────
IDEALIST_COMORBIDITIES = [
    "diabetes", "ichf", "icancer", "imcancer", "coag", "htn_c",
    "icvd", "icpd", "anemia", "obese", "lytes", "liverd", "alc_drug",
]

# ──────────────────────────────────────────────────────────────────────────────
# Reference results from Plecko et al. 2024 (r16), in proportion units
# ──────────────────────────────────────────────────────────────────────────────
PLECKO_REFERENCE = {
    "ANZICS_AU": {"TV": -0.004, "DE": 0.004, "-IE": -0.027, "-CE": 0.019},
    "MIMIC_IV_US": {"TV": 0.008, "DE": 0.010, "-IE": -0.013, "-CE": 0.011},
}

# ──────────────────────────────────────────────────────────────────────────────
# Estimation defaults
# ──────────────────────────────────────────────────────────────────────────────
N_SPLITS = 5
N_BOOTSTRAP = 500
RANDOM_STATE = 42

# ──────────────────────────────────────────────────────────────────────────────
# Output directory
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "causal_sfm", "outputs")
