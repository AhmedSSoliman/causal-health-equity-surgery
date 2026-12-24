"""MIMIC-IV cohort construction (Beth Israel Deaconess medical ICU).

Builds the first-adult-ICU-stay SFM frame from the MIMIC-IV v3.1 CSVs:
  patients + admissions + icustays + CCI (from diagnoses_icd) + SOFA (derived
  in-notebook from chartevents) + DRG group (Plecko taxonomy).

SOFA is derived from chartevents.csv (41.9 GB). To avoid repeated slow Lustre
reads the raw file is copied once to local NVMe (CACHE_DIR), SOFA is scored
over the first 24h, and the per-stay result is cached as parquet.
"""
import os
import shutil

import numpy as np
import pandas as pd

from . import config
from .drg_mapper import map_icd_to_group

# ──────────────────────────────────────────────────────────────────────────────
# Charlson Comorbidity Index mapping (ICD-9 / ICD-10 prefixes)
# ──────────────────────────────────────────────────────────────────────────────
CCI_MAP = {
    "MI": {"icd9": ["410", "412"], "icd10": ["I21", "I22", "I25.2"]},
    "CHF": {"icd9": ["428"], "icd10": ["I50"]},
    "PVD": {"icd9": ["440", "441"], "icd10": ["I70", "I71"]},
    "CVD": {"icd9": ["430", "431", "432", "433", "434", "435", "436", "437", "438"],
            "icd10": ["G45", "G46", "I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"]},
    "Dementia": {"icd9": ["290"], "icd10": ["F00", "F01", "F02", "F03", "G30"]},
    "COPD": {"icd9": ["490", "491", "492", "493", "494", "495", "496"],
             "icd10": ["J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47"]},
    "Rheum": {"icd9": ["710", "714", "725"], "icd10": ["M05", "M06", "M32", "M33", "M34", "M35", "M36"]},
    "PUD": {"icd9": ["531", "532", "533", "534"], "icd10": ["K25", "K26", "K27", "K28"]},
    "LiverMild": {"icd9": ["571"], "icd10": ["B18", "K70", "K73", "K74"]},
    "Diabetes": {"icd9": ["250"], "icd10": ["E10", "E11", "E12", "E13", "E14"]},
    "DiabComp": {"icd9": ["250.4", "250.5", "250.6", "250.7"], "icd10": ["E10.2", "E11.2", "E13.2"]},
    "Hemiplegia": {"icd9": ["342", "343"], "icd10": ["G81", "G82"]},
    "Renal": {"icd9": ["582", "583", "585", "586"], "icd10": ["N03", "N05", "N18", "N19"]},
    "Cancer": {"icd9": ["14", "15", "16", "17"], "icd10": ["C0", "C1", "C2", "C3", "C4"]},
    "LiverSevere": {"icd9": ["572", "456"], "icd10": ["K72", "K76", "I85"]},
    "MetCancer": {"icd9": ["196", "197", "198", "199"], "icd10": ["C77", "C78", "C79", "C80"]},
    "AIDS": {"icd9": ["042", "043", "044"], "icd10": ["B20", "B21", "B22", "B23", "B24"]},
}
CCI_WEIGHTS = {
    "MI": 1, "CHF": 1, "PVD": 1, "CVD": 1, "Dementia": 1, "COPD": 1, "Rheum": 1, "PUD": 1,
    "LiverMild": 1, "Diabetes": 1, "DiabComp": 2, "Hemiplegia": 2, "Renal": 2,
    "Cancer": 2, "LiverSevere": 3, "MetCancer": 6, "AIDS": 6,
}

RACE_MAP = {
    "WHITE": 1, "WHITE - RUSSIAN": 1, "WHITE - OTHER EUROPEAN": 1,
    "WHITE - BRAZILIAN": 1, "WHITE - EASTERN EUROPEAN": 1,
    "BLACK/AFRICAN AMERICAN": 0, "BLACK/CAPE VERDEAN": 0,
    "BLACK/HAITIAN": 0, "BLACK/AFRICAN": 0,
}

SOFA_ITEM_IDS = [220615, 225690, 225651, 227457, 225678, 220739, 223900,
                 223901, 220052, 220181, 220277, 220210, 223835]
VASOP_IDS = [221906, 221289, 221662, 222315]

# Blood creatinine itemids in labevents (hosp/d_labitems.csv).
CREATININE_LAB_IDS = [50912, 52546, 52024]


def _mimic_read(path, **kwargs):
    if os.path.exists(path):
        return pd.read_csv(path, **kwargs)
    if os.path.exists(path + ".gz"):
        return pd.read_csv(path + ".gz", **kwargs)
    raise FileNotFoundError(f"Neither {path} nor {path}.gz found")


def _compute_cci(diag):
    flags = {}
    for cond, codes in CCI_MAP.items():
        d9 = diag[diag["icd_version"] == 9]
        d10 = diag[diag["icd_version"] == 10]
        m9 = d9["icd_code"].astype(str).str.startswith(tuple(codes["icd9"]))
        m10 = d10["icd_code"].astype(str).str.startswith(tuple(codes["icd10"]))
        combined = pd.concat([d9[m9][["hadm_id"]], d10[m10][["hadm_id"]]]).drop_duplicates().copy()
        combined[cond] = 1
        flags[cond] = combined.set_index("hadm_id")[cond]
    flag_df = pd.DataFrame(flags).fillna(0).astype(int)
    cci = sum(flag_df.get(c, pd.Series(0, index=flag_df.index)) * w for c, w in CCI_WEIGHTS.items())
    out = cci.reset_index()
    out.columns = ["hadm_id", "cci"]
    return out


def _derive_sofa(icu_path, use_cache=True):
    cache = os.path.join(icu_path, "sofa_derived_cache.parquet")
    if use_cache and os.path.exists(cache):
        sofa = pd.read_parquet(cache)
        print(f"  SOFA from cache: {len(sofa):,} stays (mean={sofa['sofa_24h'].mean():.1f})")
        return sofa

    # The 41.9 GB chartevents copy stays on node-local /tmp (fast NVMe), even when
    # the small pickle caches live on shared /blue scratch.
    bigfile_dir = os.environ.get("SLURM_TMPDIR", "/tmp")
    ce_local = os.path.join(bigfile_dir, "mimic_chartevents.csv")
    in_local = os.path.join(bigfile_dir, "mimic_inputevents.csv")
    for src, dst in [(os.path.join(icu_path, "chartevents.csv"), ce_local),
                     (os.path.join(icu_path, "inputevents.csv"), in_local)]:
        if not os.path.exists(dst):
            print(f"  copying {os.path.basename(src)} to {config.CACHE_DIR} (one-time)...")
            shutil.copy2(src, dst)

    icu = pd.read_csv(os.path.join(icu_path, "icustays.csv"),
                      usecols=["stay_id", "intime"], parse_dates=["intime"])

    ce_chunks = []
    for chunk in pd.read_csv(ce_local, usecols=["stay_id", "charttime", "itemid", "valuenum"],
                             dtype={"stay_id": "Int64", "itemid": "Int64"},
                             parse_dates=["charttime"], chunksize=5_000_000):
        ce_chunks.append(chunk[chunk["itemid"].isin(SOFA_ITEM_IDS) & chunk["valuenum"].notna()])
    ce = pd.concat(ce_chunks, ignore_index=True).merge(icu, on="stay_id", how="inner")
    ce = ce[(ce["charttime"] >= ce["intime"]) & (ce["charttime"] < ce["intime"] + pd.Timedelta(hours=24))]

    def worst(ids, agg="min"):
        s = ce[ce["itemid"].isin(ids)].groupby("stay_id")["valuenum"]
        return s.min() if agg == "min" else s.max()

    creat = worst([220615], "max")
    bili = worst([225690, 225651], "max")
    plt_ = worst([227457, 225678], "min")
    gcs = (worst([220739], "min").fillna(4) + worst([223900], "min").fillna(5)
           + worst([223901], "min").fillna(6)).clip(3, 15)
    map_ = worst([220052, 220181], "min")
    spo2 = worst([220277], "min")
    fio2 = worst([220210, 223835], "max").clip(21, 100) / 100.0

    inp = pd.read_csv(in_local, usecols=["stay_id", "starttime", "itemid", "rate"],
                      dtype={"stay_id": "Int64", "itemid": "Int64"}, parse_dates=["starttime"])
    inp = inp[inp["itemid"].isin(VASOP_IDS) & inp["rate"].notna()].merge(icu, on="stay_id", how="inner")
    inp = inp[(inp["starttime"] >= inp["intime"]) & (inp["starttime"] < inp["intime"] + pd.Timedelta(hours=24))]
    vaso = inp.groupby("stay_id")["rate"].max()

    idx = icu.set_index("stay_id").index

    def r(ser, fill):
        return ser.reindex(idx).fillna(fill)

    s_renal = np.select([r(creat, 0) < 1.2, r(creat, 0) < 2.0, r(creat, 0) < 3.5, r(creat, 0) < 5.0], [0, 1, 2, 3], 4)
    s_hep = np.select([r(bili, 0) < 1.2, r(bili, 0) < 2.0, r(bili, 0) < 6.0, r(bili, 0) < 12.0], [0, 1, 2, 3], 4)
    s_hem = np.select([r(plt_, 150) >= 150, r(plt_, 150) >= 100, r(plt_, 150) >= 50, r(plt_, 150) >= 20], [0, 1, 2, 3], 4)
    s_neuro = np.select([r(gcs, 15) >= 15, r(gcs, 15) >= 13, r(gcs, 15) >= 10, r(gcs, 15) >= 6], [0, 1, 2, 3], 4)
    s_cardio = np.where(r(map_, 80).values >= 70, 0, np.where(r(vaso, 0).values > 0, 2, 1))
    ratio = r(spo2, 98).values / r(fio2, 0.21).values
    s_resp = np.select([ratio >= 400, ratio >= 300, ratio >= 200, ratio >= 100], [0, 1, 2, 3], 4)

    sofa = pd.DataFrame({"stay_id": idx,
                         "sofa_24h": s_renal + s_hep + s_hem + s_neuro + s_cardio + s_resp})
    sofa.to_parquet(cache, index=False)
    print(f"  SOFA derived and cached: {len(sofa):,} stays (mean={sofa['sofa_24h'].mean():.1f})")
    return sofa


def _derive_aki(hosp_path, icu_path, use_cache=True):
    """Coarse KDIGO creatinine AKI over the first 48h of the index ICU stay.

    AKI (binary) if peak serum creatinine within 48h of ICU intime is >= 1.5x
    the baseline, where baseline is the lowest creatinine from 7 days before
    admission through the first measurement (per-stay). This is the coarse,
    creatinine-only KDIGO rule the variable sheet asks to run on both cohorts
    (urine-output criteria are intentionally omitted for comparability).

    Returns a DataFrame [stay_id, aki_kdigo].
    """
    cache = os.path.join(icu_path, "aki_derived_cache.parquet")
    if use_cache and os.path.exists(cache):
        aki = pd.read_parquet(cache)
        print(f"  AKI from cache: {len(aki):,} stays (rate={aki['aki_kdigo'].mean():.3f})")
        return aki

    icu = pd.read_csv(os.path.join(icu_path, "icustays.csv"),
                      usecols=["subject_id", "stay_id", "intime"], parse_dates=["intime"])
    icu = icu.sort_values("intime").groupby("subject_id").first().reset_index()  # index stay

    bigfile_dir = os.environ.get("SLURM_TMPDIR", "/tmp")
    le_local = os.path.join(bigfile_dir, "mimic_labevents.csv")
    src = os.path.join(hosp_path, "labevents.csv")
    if not os.path.exists(le_local):
        print(f"  copying labevents.csv to {bigfile_dir} (one-time)...")
        shutil.copy2(src if os.path.exists(src) else src + ".gz", le_local)

    # Reduce each chunk to in-window creatinine rows for index stays immediately,
    # so only the tiny windowed slice accumulates (labevents is ~18 GB; the full
    # creatinine history would otherwise be held alongside the chartevents frames).
    icu_idx = icu[["subject_id", "stay_id", "intime"]]
    cr_chunks = []
    for chunk in pd.read_csv(le_local,
                             usecols=["subject_id", "itemid", "charttime", "valuenum"],
                             dtype={"subject_id": "Int64", "itemid": "Int64"},
                             parse_dates=["charttime"], chunksize=5_000_000):
        c = chunk[chunk["itemid"].isin(CREATININE_LAB_IDS) & chunk["valuenum"].notna()]
        c = c.merge(icu_idx, on="subject_id", how="inner")
        c = c[(c["charttime"] >= c["intime"] - pd.Timedelta(days=7)) &
              (c["charttime"] < c["intime"] + pd.Timedelta(hours=48))]
        if len(c):
            cr_chunks.append(c[["stay_id", "charttime", "intime", "valuenum"]])
    window = pd.concat(cr_chunks, ignore_index=True)
    baseline = window.groupby("stay_id")["valuenum"].min()
    peak48 = window[window["charttime"] >= window["intime"]].groupby("stay_id")["valuenum"].max()

    aki = pd.DataFrame({"baseline": baseline, "peak48": peak48}).dropna()
    aki["aki_kdigo"] = (aki["peak48"] >= 1.5 * aki["baseline"]).astype(int)
    aki = aki.reset_index()[["stay_id", "aki_kdigo"]]
    aki.to_parquet(cache, index=False)
    print(f"  AKI derived and cached: {len(aki):,} stays (rate={aki['aki_kdigo'].mean():.3f})")
    return aki


def _attach_readmission(mimic, icu_path):
    """30-day ICU readmission: a second ICU stay whose intime is within 30 days
    of the index (first) ICU stay's outtime, for the same subject."""
    allstays = pd.read_csv(os.path.join(icu_path, "icustays.csv"),
                           usecols=["subject_id", "stay_id", "intime", "outtime"],
                           parse_dates=["intime", "outtime"])
    idx = (mimic[["subject_id", "stay_id"]]
           .merge(allstays, on=["subject_id", "stay_id"], how="left")
           .rename(columns={"outtime": "index_outtime"})[["subject_id", "stay_id", "index_outtime"]])
    later = allstays.merge(idx[["subject_id", "stay_id", "index_outtime"]],
                           on="subject_id", suffixes=("", "_index"))
    later = later[later["stay_id"] != later["stay_id_index"]]
    later = later[(later["intime"] > later["index_outtime"]) &
                  (later["intime"] <= later["index_outtime"] + pd.Timedelta(days=30))]
    readmit_ids = set(later["stay_id_index"].unique())
    mimic["icu_readmit_30d"] = mimic["stay_id"].isin(readmit_ids).astype(int)
    return mimic


def _attach_drg(df, hosp_path):
    diag = _mimic_read(os.path.join(hosp_path, "diagnoses_icd.csv"),
                       usecols=["subject_id", "hadm_id", "icd_code", "icd_version", "seq_num"],
                       dtype={"hadm_id": str})
    primary = diag[diag["seq_num"] == 1].copy()
    primary["drg_group_plecko"] = primary.apply(
        lambda r: map_icd_to_group(r["icd_code"], icd_version=int(r["icd_version"])), axis=1)
    grp = primary.groupby("hadm_id")["drg_group_plecko"].first().reset_index()
    grp["hadm_id"] = pd.to_numeric(grp["hadm_id"], errors="coerce").astype("Int64")
    df = df.merge(grp, on="hadm_id", how="left")
    df["drg_group_plecko"] = df["drg_group_plecko"].fillna("Undefined/Unknown")
    return df


# Every MIMIC-IV v3.1 admission_type, mapped explicitly. Fix 2026-12-21: the earlier
# substring match on "EMERGENCY" missed "EW EMER." and "DIRECT EMER.", so emergency
# and same-day surgical admissions were counted as Medical.
ADMISSION_TYPE_MAP = {
    "ELECTIVE": "Elective Surgery",
    "SURGICAL SAME DAY ADMISSION": "Elective Surgery",
    "EW EMER.": "Emergency",
    "DIRECT EMER.": "Emergency",
    "URGENT": "Emergency",
    "OBSERVATION ADMIT": "Medical",
    "EU OBSERVATION": "Medical",
    "DIRECT OBSERVATION": "Medical",
    "AMBULATORY OBSERVATION": "Medical",
}


def _adm_type_sfm(s):
    return ADMISSION_TYPE_MAP[str(s).strip().upper()]  # KeyError on an unknown type


def build_cohort(use_cache=True):
    """Build and return the MIMIC-IV SFM analysis DataFrame."""
    patients = _mimic_read(os.path.join(config.MIMIC_HOSP, "patients.csv"),
                           usecols=["subject_id", "gender", "anchor_age", "dod"])
    admissions = _mimic_read(os.path.join(config.MIMIC_HOSP, "admissions.csv"),
                             usecols=["subject_id", "hadm_id", "race", "hospital_expire_flag",
                                      "admission_type", "admittime", "dischtime"])
    icustays = _mimic_read(os.path.join(config.MIMIC_ICU, "icustays.csv"),
                           usecols=["subject_id", "hadm_id", "stay_id", "first_careunit",
                                    "intime", "outtime", "los"])
    diag = _mimic_read(os.path.join(config.MIMIC_HOSP, "diagnoses_icd.csv"),
                       usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])

    cci_df = _compute_cci(diag)

    first_icu = icustays.sort_values("intime").groupby("subject_id").first().reset_index()
    mimic = (first_icu.merge(admissions, on=["subject_id", "hadm_id"])
             .merge(patients, on="subject_id")
             .merge(cci_df, on="hadm_id", how="left"))

    mimic = mimic[mimic["anchor_age"] >= 18].copy()
    mimic["age"] = mimic["anchor_age"]
    mimic["sex_male"] = (mimic["gender"] == "M").astype(int)
    mimic["cci"] = mimic["cci"].fillna(0)
    mimic["race_majority"] = mimic["race"].map(RACE_MAP)
    mimic = mimic[mimic["race_majority"].notna()].copy()
    mimic["race_majority"] = mimic["race_majority"].astype(int)
    mimic["admission_type_sfm"] = mimic["admission_type"].apply(_adm_type_sfm)
    mimic["mortality"] = mimic["hospital_expire_flag"].astype(int)

    sofa = _derive_sofa(config.MIMIC_ICU, use_cache=use_cache)
    mimic = mimic.merge(sofa, on="stay_id", how="left")

    aki = _derive_aki(config.MIMIC_HOSP, config.MIMIC_ICU, use_cache=use_cache)
    mimic = mimic.merge(aki, on="stay_id", how="left")
    mimic["aki_kdigo"] = mimic["aki_kdigo"].fillna(0).astype(int)

    mimic = _attach_readmission(mimic, config.MIMIC_ICU)

    mimic = _attach_drg(mimic, config.MIMIC_HOSP)
    return mimic.reset_index(drop=True)


# Column specifications for the decomposition on the MIMIC cohort
CONFOUNDERS = ["age", "sex_male"]
MEDIATORS = ["cci", "sofa_24h"]
CATEGORICAL = ["admission_type_sfm", "drg_group_plecko"]
