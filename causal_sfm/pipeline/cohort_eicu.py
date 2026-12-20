"""eICU-CRD v2.0 cohort construction (208 US hospitals, 2014-2015).

Builds the first-ICU-stay SFM frame for White vs. African-American patients:
  patient + hospital (region) + APACHE IV acute physiology score (severity)
  + CCI (from the ICU diagnosis table's ICD codes)
  + admission type and diagnosis group (from the APACHE admission diagnosis)
  + outcomes: in-hospital mortality, ICU readmission within 30 days in the same
    hospitalization, coarse KDIGO creatinine AKI within 48 h.

Why eICU: it is multi-center and records each hospital's US region, so it gives
a Southern-US ICU cohort beyond a single health system.

Differences from the MIMIC-IV cohort, stated in the methods:
  - Severity mediator is the APACHE IV acute physiology score, not SOFA
    (eICU has no ready SOFA; Plecko et al. also used an APACHE score in ANZICS).
  - ICU readmission can only be seen within the same hospitalization, because
    eICU does not give dates linking separate hospital stays.
  - Admission type follows Plecko et al.'s three ANZICS categories.
"""
import os

import numpy as np
import pandas as pd

from . import config
from .cohort_mimic import CCI_MAP, CCI_WEIGHTS
from .drg_mapper import map_icd_to_group

EICU_ROOT = os.environ.get("EICU_ROOT", "")  # eICU-CRD v2.0 folder (*.csv.gz)

RACE_MAP = {"Caucasian": 1, "African American": 0}


def _read(name, **kw):
    return pd.read_csv(os.path.join(EICU_ROOT, f"{name}.csv.gz"), **kw)


def _cache(name):
    return os.path.join(config.CACHE_DIR, f"eicu_{name}.parquet")


def _age(a):
    a = str(a).strip()
    if a.startswith(">"):
        return 90.0
    try:
        return float(a)
    except ValueError:
        return np.nan


def _split_codes(s):
    if not isinstance(s, str) or not s.strip():
        return []
    return [c.strip() for c in s.split(",") if c.strip()]


def _version(code):
    return 10 if code[:1].isalpha() and not code.upper().startswith(("V", "E")) else 9


def _diag_features(stays, use_cache=True):
    """CCI and primary diagnosis group per unit stay from diagnosis.csv."""
    path = _cache("diag")
    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)
    dx = _read("diagnosis", usecols=["patientunitstayid", "icd9code", "diagnosispriority",
                                     "diagnosisoffset"])
    dx = dx[dx["patientunitstayid"].isin(stays)]
    rows = []
    for sid, code_str in zip(dx["patientunitstayid"].values, dx["icd9code"].values):
        for c in _split_codes(code_str):
            rows.append((sid, c, _version(c)))
    codes = pd.DataFrame(rows, columns=["patientunitstayid", "code", "ver"]).drop_duplicates()

    flags = pd.DataFrame(index=pd.Index(sorted(set(stays)), name="patientunitstayid"))
    for cond, m in CCI_MAP.items():
        hit9 = codes[(codes["ver"] == 9) & codes["code"].str.startswith(tuple(m["icd9"]))]
        hit10 = codes[(codes["ver"] == 10) & codes["code"].str.startswith(tuple(m["icd10"]))]
        ids = set(hit9["patientunitstayid"]) | set(hit10["patientunitstayid"])
        flags[cond] = flags.index.isin(ids).astype(int)
    cci = sum(flags[c] * w for c, w in CCI_WEIGHTS.items())

    # Diagnosis group: first coded diagnosis flagged Primary, else the earliest coded one.
    dxc = dx.dropna(subset=["icd9code"]).copy()
    dxc = dxc[dxc["icd9code"].str.strip() != ""]
    dxc["is_primary"] = (dxc["diagnosispriority"] == "Primary").astype(int)
    dxc = dxc.sort_values(["patientunitstayid", "is_primary", "diagnosisoffset"],
                          ascending=[True, False, True])
    first = dxc.groupby("patientunitstayid")["icd9code"].first()
    grp = first.apply(lambda s: (lambda c: map_icd_to_group(c, icd_version=_version(c)))(
        _split_codes(s)[0]))

    out = pd.DataFrame({"cci": cci}).join(grp.rename("drg_group_plecko"), how="left").reset_index()
    out["drg_group_plecko"] = out["drg_group_plecko"].fillna("Undefined/Unknown")
    out.to_parquet(path, index=False)
    return out


SYSTEM_TO_GROUP = {
    "Cardiovascular": "Cardiovascular", "Neurology": "Neurological",
    "Respiratory": "Respiratory", "Gastrointestinal": "Gastrointestinal",
    "Metabolic/Endocrine": "Metabolic", "Trauma": "Trauma",
    "Genitourinary": "Renal/Genitourinary", "Musculoskeletal/Skin": "Musculoskeletal",
    "Hematology": "Haematological", "Transplant": "Undefined/Unknown",
}


def _admission_type(stays, use_cache=True):
    """Admission type and diagnosis group from the APACHE admission diagnosis.

    Admission type (Plecko et al. ANZICS categories): Medical (non-operative),
    Elective Surgery (operative, elective = Yes), Emergency Surgery (operative,
    elective = No or not recorded).
    Diagnosis group: the APACHE organ system of the admission diagnosis, mapped to
    the 13-group taxonomy used for MIMIC-IV and IDEALIST; any diagnosis whose
    name contains "Sepsis" is grouped as Sepsis, as in Plecko et al.
    """
    path = _cache("admtype")
    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)
    adx = _read("admissionDx", usecols=["patientunitstayid", "admitdxpath"])
    adx = adx[adx["patientunitstayid"].isin(stays)]
    p = adx["admitdxpath"].fillna("")
    operative = set(adx.loc[p.str.endswith("within 4 hours of admission?|Yes"), "patientunitstayid"])
    elective = set(adx.loc[p == "admission diagnosis|Elective|Yes", "patientunitstayid"])
    dx = adx[p.str.startswith("admission diagnosis|All Diagnosis|")].copy()
    seg = dx["admitdxpath"].str.split("|")
    dx["system"] = seg.str[4]
    dx["name"] = seg.str[5].fillna("")
    dx["dx_group"] = np.where(dx["name"].str.contains("Sepsis", case=False), "Sepsis",
                              dx["system"].map(SYSTEM_TO_GROUP).fillna("Undefined/Unknown"))
    grp = dx.groupby("patientunitstayid")["dx_group"].first()

    out = pd.DataFrame({"patientunitstayid": sorted(set(stays))})
    is_op = out["patientunitstayid"].isin(operative)
    is_el = out["patientunitstayid"].isin(elective)
    out["admission_type_sfm"] = np.where(is_op & is_el, "Elective Surgery",
                                         np.where(is_op, "Emergency Surgery", "Medical"))
    out["drg_group_plecko"] = out["patientunitstayid"].map(grp).fillna("Undefined/Unknown")
    out.to_parquet(path, index=False)
    return out


def _aki(stays, use_cache=True):
    """Coarse KDIGO creatinine AKI: peak creatinine in the first 48 h of the ICU
    stay >= 1.5 x the lowest value from 7 days before ICU admission through 48 h.
    Same rule as the MIMIC-IV cohort (urine output not used)."""
    path = _cache("aki")
    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)
    keep = set(stays)
    parts = []
    for ch in _read("lab", usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
                    chunksize=5_000_000):
        c = ch[(ch["labname"] == "creatinine") & ch["labresult"].notna()
               & ch["patientunitstayid"].isin(keep)]
        c = c[(c["labresultoffset"] >= -7 * 1440) & (c["labresultoffset"] < 48 * 60)]
        if len(c):
            parts.append(c[["patientunitstayid", "labresultoffset", "labresult"]])
    cr = pd.concat(parts, ignore_index=True)
    base = cr.groupby("patientunitstayid")["labresult"].min()
    peak = cr[cr["labresultoffset"] >= 0].groupby("patientunitstayid")["labresult"].max()
    out = pd.DataFrame({"baseline": base, "peak48": peak}).dropna()
    out["aki_kdigo"] = (out["peak48"] >= 1.5 * out["baseline"]).astype(int)
    out = out.reset_index()[["patientunitstayid", "aki_kdigo"]]
    out.to_parquet(path, index=False)
    return out


def _readmission(pat, index_ids):
    """ICU readmission within 30 days of the index unit discharge, within the same
    hospitalization. Unit admission time = -hospitaladmitoffset (minutes from
    hospital admission)."""
    p = pat[["patientunitstayid", "patienthealthsystemstayid", "hospitaladmitoffset",
             "unitdischargeoffset"]].copy()
    p["unit_in"] = -p["hospitaladmitoffset"]
    p["unit_out"] = p["unit_in"] + p["unitdischargeoffset"]
    idx = p[p["patientunitstayid"].isin(index_ids)][["patientunitstayid", "patienthealthsystemstayid",
                                                     "unit_out"]]
    later = p.merge(idx, on="patienthealthsystemstayid", suffixes=("", "_idx"))
    later = later[(later["patientunitstayid"] != later["patientunitstayid_idx"])
                  & (later["unit_in"] > later["unit_out_idx"])
                  & (later["unit_in"] <= later["unit_out_idx"] + 30 * 1440)]
    return set(later["patientunitstayid_idx"])


def build_cohort(use_cache=True):
    """Build and return the eICU SFM analysis DataFrame."""
    path = _cache("cohort")
    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)

    pat = _read("patient", usecols=["patientunitstayid", "patienthealthsystemstayid", "uniquepid",
                                    "gender", "age", "ethnicity", "hospitalid",
                                    "hospitaladmitoffset", "hospitaldischargeyear",
                                    "hospitaldischargestatus", "unitvisitnumber",
                                    "unitdischargeoffset"])
    hosp = _read("hospital")

    # Index stay: first ICU stay of the first hospitalization per patient.
    first = (pat.sort_values(["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid",
                              "unitvisitnumber"])
             .groupby("uniquepid").first().reset_index())
    df = first.merge(hosp[["hospitalid", "region", "teachingstatus", "numbedscategory"]],
                     on="hospitalid", how="left")
    df["age"] = df["age"].apply(_age)
    df = df[(df["age"] >= 18) & df["gender"].isin(["Male", "Female"])].copy()
    df["race_majority"] = df["ethnicity"].map(RACE_MAP)
    df = df[df["race_majority"].notna()].copy()
    df["race_majority"] = df["race_majority"].astype(int)
    df["sex_male"] = (df["gender"] == "Male").astype(int)
    df = df[df["hospitaldischargestatus"].isin(["Alive", "Expired"])].copy()
    df["mortality"] = (df["hospitaldischargestatus"] == "Expired").astype(int)

    # Severity: APACHE IV acute physiology score (stays without a valid score are excluded).
    apr = _read("apachePatientResult", usecols=["patientunitstayid", "apacheversion",
                                                "acutephysiologyscore"])
    apr = apr[(apr["apacheversion"] == "IV") & (apr["acutephysiologyscore"] >= 0)]
    apr = apr.groupby("patientunitstayid")["acutephysiologyscore"].first().rename("aps_apache")
    df = df.merge(apr, on="patientunitstayid", how="inner")

    stays = df["patientunitstayid"].tolist()
    df = df.merge(_diag_features(stays, use_cache)[["patientunitstayid", "cci"]],
                  on="patientunitstayid", how="left")
    df["cci"] = df["cci"].fillna(0)
    df = df.merge(_admission_type(stays, use_cache), on="patientunitstayid", how="left")
    df = df.merge(_aki(stays, use_cache), on="patientunitstayid", how="left")
    df["aki_measured"] = df["aki_kdigo"].notna().astype(int)
    df["aki_kdigo"] = df["aki_kdigo"].fillna(0).astype(int)
    df["icu_readmit_30d"] = df["patientunitstayid"].isin(
        _readmission(pat, set(stays))).astype(int)
    df["region_south"] = (df["region"] == "South").astype(int)

    df = df.reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


# Column specifications for the decomposition on the eICU cohort
CONFOUNDERS = ["age", "sex_male"]
MEDIATORS = ["cci", "aps_apache"]
CATEGORICAL = ["admission_type_sfm", "drg_group_plecko"]
