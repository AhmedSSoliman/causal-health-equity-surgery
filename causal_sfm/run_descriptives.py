"""Descriptive pass: per-race group characteristics for §1 of the results file.

Rebuilds each cohort (hitting the same caches as the main run) and writes a
group-wise descriptive table (medians/IQR for continuous, % for binary) to
causal_sfm/outputs/<cohort>/descriptives.csv, plus a combined markdown block.

    python -m causal_sfm.run_descriptives
"""
import os

import numpy as np
import pandas as pd

from .pipeline import config
from .pipeline import cohort_idealist as ci
from .pipeline import cohort_mimic as cm


def _med_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return "n/a"
    return f"{s.median():.1f} [{s.quantile(.25):.1f}, {s.quantile(.75):.1f}]"


def _pct(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{100 * s.mean():.2f}%" if len(s) else "n/a"


def _describe(df, cont, binary, pct_outcomes):
    """Return a {label: {group: value}} table split by race_majority (1=maj,0=min)."""
    maj, mino = df[df.race_majority == 1], df[df.race_majority == 0]
    rows = {}
    rows["N"] = {"maj": f"{len(maj):,}", "min": f"{len(mino):,}"}
    for col, label in cont.items():
        if col in df.columns:
            rows[label] = {"maj": _med_iqr(maj[col]), "min": _med_iqr(mino[col])}
    for col, label in binary.items():
        if col in df.columns:
            rows[label] = {"maj": _pct(maj[col]), "min": _pct(mino[col])}
    for col, label in pct_outcomes.items():
        if col in df.columns:
            rows[label] = {"maj": _pct(maj[col]), "min": _pct(mino[col])}
    return rows


def _write(rows, out_dir, maj_name, min_name):
    df = pd.DataFrame(
        [{"Variable": k, maj_name: v["maj"], min_name: v["min"]} for k, v in rows.items()])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "descriptives.csv")
    df.to_csv(path, index=False)
    print(f"  wrote {path}")
    return df


def main():
    print("=" * 70, "\nIDEALIST descriptives\n", "=" * 70, sep="")
    di = ci.build_cohort(use_cache=True)
    ri = _describe(
        di,
        cont={"age_z": "Age, median [IQR]", "cci": "CCI, median [IQR]",
              "sofa_periop": "SOFA (periop), median [IQR]",
              "ses_svi_theme1": "SVI RPL Theme 1, median [IQR]"},
        binary={"sex_male": "Male, %"},
        pct_outcomes={"mortality": "In-hospital mortality, %",
                      "icu_postop": "ICU post-op admission, %",
                      "icu_any_30d": "Any ICU stay within 30d of admission, %",
                      "aki_postop": "AKI surgery-to-discharge, %",
                      "aki_postop_adm": "AKI admission-to-discharge, %"})
    _write(ri, os.path.join(config.OUTPUT_DIR, "idealist"), "White", "AA")

    print("=" * 70, "\nMIMIC-IV descriptives\n", "=" * 70, sep="")
    dm = cm.build_cohort(use_cache=True)
    rm = _describe(
        dm,
        cont={"age": "Age, median [IQR]", "cci": "CCI, median [IQR]",
              "sofa_24h": "SOFA (24h), median [IQR]"},
        binary={"sex_male": "Male, %"},
        pct_outcomes={"mortality": "In-hospital mortality, %",
                      "icu_readmit_30d": "ICU readmission 30d, %",
                      "aki_kdigo": "AKI (coarse KDIGO), %"})
    _write(rm, os.path.join(config.OUTPUT_DIR, "mimic"), "White", "Black")

    print("\nDone. Group descriptives written to outputs/<cohort>/descriptives.csv")


if __name__ == "__main__":
    main()
