"""IDEALIST cohort construction (UF Health perioperative registry).

Builds the SFM analysis frame from the 2025 cleaned parquets:
  pre-op variables + outcomes + SOFA (periop) + DRG group + SES (SVI).

Join key: encounter_deiden_id_primary for outcomes and SOFA; patient + discharge date
for the primary diagnosis.

Fix 2026-12-14: outcomes used to be joined by patient_deiden_id after a per-patient
max, which copied a patient's worst outcome to all of their encounters. They are now
aggregated and joined per encounter. Also fixed: icu_adm_30d was mislabeled as an ICU
readmission (it is ICU days within 30 days of admission), and SOFA could be taken from
after surgery, and the diagnosis join matched no encounters.
"""
import gc
import glob
import os

import numpy as np
import pandas as pd

from . import config, io_utils
from .drg_mapper import map_icd_to_group


def _map_emergent(e):
    e = str(e).upper()
    if "ELECTIVE" in e:
        return "Elective Surgery"
    if any(k in e for k in ["EMERGENT", "TRAUMA", "URGENT"]):
        return "Emergency"
    return "Medical"


def load_sources(use_cache=True):
    """Load pre-op, outcomes, SDOH, and SOFA sources (cached)."""
    preop = io_utils.load_concat_parquet(config.VARS_PATTERN, "idealist_preop", use_cache=use_cache)
    io_utils.strip_str_cols(preop, ["encounter_deiden_id", config.IDEALIST_ENCOUNTER_KEY,
                                    config.IDEALIST_PATIENT_KEY])
    preop["surgery_start_datetime"] = pd.to_datetime(preop.get("surgery_start_datetime"), errors="coerce")

    outcomes = io_utils.load_concat_parquet(config.OUTCOMES_PATTERN, "idealist_outcomes", use_cache=use_cache)
    io_utils.strip_str_cols(outcomes, [config.IDEALIST_PATIENT_KEY, config.IDEALIST_ENCOUNTER_KEY])

    sdoh = None
    if sorted(glob.glob(config.SDOH_PATTERN)):
        # Read only the geo/SES columns we use. The full SDOH frame is ~19 GB;
        # pruning at read time (distinct cache name) keeps peak memory well down.
        sdoh_cols = ["encounter_deiden_id", "zip", "fips11", "svi_rpl_theme1",
                     "adi_natrank", "sdi_sdi_score"]
        sdoh = io_utils.load_concat_parquet(
            config.SDOH_PATTERN, "idealist_sdoh_slim", columns=sdoh_cols, use_cache=use_cache)
        io_utils.strip_str_cols(sdoh, ["encounter_deiden_id"])

    return preop, outcomes, sdoh


def _attach_sofa(df, use_cache=True):
    """Merge the last SOFA at or before surgery start (within 48h) by encounter key.

    Post-surgery scores are excluded: they can be a consequence of the outcome.
    """
    if not sorted(glob.glob(config.SOFA_PATTERN)):
        df["sofa_periop"] = np.nan
        return df
    # Read only the 3 columns we use (the full SOFA CSV has 25 cols -> ~20 GB
    # cache; pruning at read time with a distinct cache name keeps it small).
    sofa = io_utils.load_concat_csv(
        config.SOFA_PATTERN, "idealist_sofa_slim",
        dtype={config.IDEALIST_ENCOUNTER_KEY: str}, use_cache=use_cache,
        columns=[config.IDEALIST_ENCOUNTER_KEY, "time", "sofa_score"],
    )
    sofa[config.IDEALIST_ENCOUNTER_KEY] = sofa[config.IDEALIST_ENCOUNTER_KEY].astype(str).str.strip()
    sofa["time"] = pd.to_datetime(sofa["time"], errors="coerce").astype("datetime64[ns]")
    # merge_asof requires both frames sorted by the `on` key globally.
    sofa = sofa.dropna(subset=["time", "sofa_score"]).sort_values("time")

    if config.IDEALIST_ENCOUNTER_KEY not in df.columns:
        df["sofa_periop"] = np.nan
        return df

    surgery_times = (
        df[[config.IDEALIST_ENCOUNTER_KEY, "surgery_start_datetime"]]
        .dropna(subset=["surgery_start_datetime"])
        .drop_duplicates(config.IDEALIST_ENCOUNTER_KEY)
        .sort_values("surgery_start_datetime")
        .rename(columns={"surgery_start_datetime": "time"})
    )
    surgery_times["time"] = surgery_times["time"].astype("datetime64[ns]")
    sofa = sofa[[config.IDEALIST_ENCOUNTER_KEY, "time", "sofa_score"]]
    matched = pd.merge_asof(
        surgery_times, sofa,
        on="time", by=config.IDEALIST_ENCOUNTER_KEY,
        direction="backward", tolerance=pd.Timedelta("48h"),
    ).rename(columns={"sofa_score": "sofa_periop"})
    del sofa, surgery_times
    gc.collect()
    out = df.merge(matched[[config.IDEALIST_ENCOUNTER_KEY, "sofa_periop"]],
                   on=config.IDEALIST_ENCOUNTER_KEY, how="left")
    del matched
    gc.collect()
    return out


def _attach_drg(df, use_cache=True):
    """Merge Plecko-taxonomy diagnosis group from the primary hospital diagnosis.

    Rows flagged primary_diagnosis == "1" carry no usable encounter key, so a join on
    it matches nothing (before 2026-12-14 every encounter was "Undefined/Unknown").
    They are dated on the discharge day, so they are linked by patient + discharge date.
    """
    diag = io_utils.load_concat_parquet(
        config.DIAG_PATTERN, "idealist_diag_primary",
        columns=[config.IDEALIST_PATIENT_KEY, "diagnosis_start_date", "diag_source_code",
                 "diag_source_code_vocabulary"],
        filters=[("primary_diagnosis", "==", "1")], use_cache=use_cache,
    )
    io_utils.strip_str_cols(diag, [config.IDEALIST_PATIENT_KEY])
    diag = diag[diag[config.IDEALIST_PATIENT_KEY].isin(set(df[config.IDEALIST_PATIENT_KEY]))].copy()
    diag["discharge_day"] = pd.to_datetime(
        diag["diagnosis_start_date"], errors="coerce").astype("datetime64[ns]").dt.normalize()

    # Map once over the unique (code, vocab) pairs rather than per-row (millions).
    codes = ["diag_source_code", "diag_source_code_vocabulary"]
    pairs = diag[codes].drop_duplicates()
    pairs["drg_group_plecko"] = [
        map_icd_to_group(code, icd_version=9 if str(v).upper().startswith("ICD9") else 10)
        for code, v in zip(pairs[codes[0]], pairs[codes[1]])]
    link = [config.IDEALIST_PATIENT_KEY, "discharge_day"]
    grp = (diag.merge(pairs, on=codes, how="left").dropna(subset=["discharge_day"])
           .sort_values("drg_group_plecko").drop_duplicates(link)[link + ["drg_group_plecko"]])
    del diag, pairs
    gc.collect()

    df = df.copy()
    df["discharge_day"] = df["discharge_day"].astype("datetime64[ns]")
    df = df.merge(grp, on=link, how="left", validate="many_to_one")
    linked = df["drg_group_plecko"].notna().mean()
    print(f"  primary diagnosis linked: {linked:.1%} of encounters")
    if linked < 0.95:
        raise ValueError(f"primary diagnosis linked for only {linked:.1%} of encounters")
    df["drg_group_plecko"] = df["drg_group_plecko"].fillna("Undefined/Unknown")
    return df.drop(columns="discharge_day")


def build_cohort(use_cache=True):
    """Build and return the IDEALIST SFM analysis DataFrame."""
    preop, outcomes, sdoh = load_sources(use_cache=use_cache)

    covariate_candidates = [
        "sex", "emergent", "postop_loc", *config.IDEALIST_COMORBIDITIES,
        "age", "bmi", "cci", "surgery_type", "specialty", "specialty_group", "site", "race",
        config.IDEALIST_PATIENT_KEY, "encounter_deiden_id",
        config.IDEALIST_ENCOUNTER_KEY, "surgery_start_datetime",
    ]
    avail = [c for c in covariate_candidates if c in preop.columns]
    df = preop[avail].copy()
    del preop
    gc.collect()

    # Deduplicate to one row per surgical encounter (pre-op has duplicate rows:
    # ~293k rows across ~247k unique encounters). Keep the earliest surgery.
    if config.IDEALIST_ENCOUNTER_KEY in df.columns:
        n_before = len(df)
        df = (df.sort_values("surgery_start_datetime", kind="stable")
              .drop_duplicates(subset=config.IDEALIST_ENCOUNTER_KEY).reset_index(drop=True))
        print(f"  dedup encounters: {n_before:,} -> {len(df):,} rows")

    flags = [c for c in config.IDEALIST_OUTCOME_FLAGS if c in outcomes.columns]
    # icu_adm_30d is ICU days within 30 days of admission (0 = no ICU stay).
    if "icu_adm_30d" in flags:
        outcomes["icu_any_30d"] = (
            pd.to_numeric(outcomes["icu_adm_30d"], errors="coerce").fillna(0) > 0).astype(int)
        flags = [c for c in flags if c != "icu_adm_30d"] + ["icu_any_30d"]
    for c in flags:
        outcomes[c] = pd.to_numeric(outcomes[c], errors="coerce").fillna(0).astype(int)
    # An encounter can contain several surgeries: 1 = outcome after any of them.
    outcomes["discharge_day"] = pd.to_datetime(
        outcomes["discharge_datetime"], errors="coerce").dt.normalize()
    out_by_enc = outcomes.groupby(
        config.IDEALIST_ENCOUNTER_KEY, as_index=False)[flags + ["discharge_day"]].max()
    del outcomes
    gc.collect()
    n_before = len(df)
    df = df.merge(out_by_enc, on=config.IDEALIST_ENCOUNTER_KEY, how="left",
                  validate="one_to_one", indicator="_outcome_link")
    n_unlinked = int((df["_outcome_link"] != "both").sum())
    if len(df) != n_before or n_unlinked:
        raise ValueError(f"{n_unlinked:,} encounters have no outcome record")
    df = df.drop(columns="_outcome_link")

    if sdoh is not None:
        keep = [c for c in ["encounter_deiden_id", "zip", "fips11", "svi_rpl_theme1",
                            "adi_natrank", "sdi_sdi_score"] if c in sdoh.columns]
        sdoh_small = sdoh[keep].drop_duplicates("encounter_deiden_id")
        del sdoh
        gc.collect()
        df = df.merge(sdoh_small, on="encounter_deiden_id", how="left")
        del sdoh_small
        gc.collect()

    # Race / confounders / admission type
    df["race_majority"] = df["race"].map(config.IDEALIST_RACE_MAP)
    df = df[df["race_majority"].notna()].copy()
    df["race_majority"] = df["race_majority"].astype(int)
    df["sex_male"] = (df["sex"].astype(str).str.upper() == "MALE").astype(int)
    df["age_z"] = pd.to_numeric(df["age"], errors="coerce")
    df["admission_type_sfm"] = df["emergent"].apply(_map_emergent)

    # SES confounder (SVI RPL Theme 1, socioeconomic). Mean-impute missing and
    # carry a missingness indicator so "no SVI link" is not conflated with
    # "lowest vulnerability" (fillna(0) in build_ZW would do exactly that).
    svi = pd.to_numeric(df.get("svi_rpl_theme1"), errors="coerce")
    df["svi_theme1_miss"] = svi.isna().astype(int)
    df["ses_svi_theme1"] = svi.fillna(svi.mean())

    # Outcomes of interest as 0/1 (missing source column -> all zeros)
    def _as_binary(col):
        s = df[col] if col in df.columns else pd.Series(0, index=df.index)
        return pd.to_numeric(s, errors="coerce").fillna(0).astype(int)

    df["mortality"] = _as_binary("hospital_mortality")
    df["icu_postop"] = _as_binary("postop_icu_yn")
    df["icu_any_30d"] = _as_binary("icu_any_30d")
    df["aki_postop"] = _as_binary(config.AKI_PRIMARY)
    df["aki_postop_adm"] = _as_binary(config.AKI_SECONDARY)

    df = _attach_sofa(df, use_cache=use_cache)
    # No SOFA before surgery is common in elective cases; flag it so that the zero
    # fill in build_ZW is not read as a measured score of 0.
    df["sofa_miss"] = df["sofa_periop"].isna().astype(int)
    for c in ["site", "specialty"]:
        df[c] = df[c].astype("string").str.strip().fillna("Unknown").astype(str)
    df = _attach_drg(df, use_cache=use_cache)
    return df.reset_index(drop=True)


# Column specifications for the decomposition on the IDEALIST cohort.
# SES (SVI RPL Theme 1) enters Z as a confounder per the agreed variable list;
# its missingness indicator rides along so imputation is not silently informative.
CONFOUNDERS = ["age_z", "sex_male", "ses_svi_theme1", "svi_theme1_miss"]
MEDIATORS = ["cci", "sofa_periop", "sofa_miss"]
CATEGORICAL = ["admission_type_sfm", "drg_group_plecko"]

# Where and what kind of surgery. Not in the primary specification; run_idealist
# reports them as confounders and as mediators in the sensitivity analysis.
CARE_SETTING = ["site", "specialty"]
