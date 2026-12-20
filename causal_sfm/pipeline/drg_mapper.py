"""
ICD-10-CM / ICD-9-CM → Plečko et al. diagnosis_group mapper.

The target taxonomy is the 13-category system from d_diagnoses.csv
(github.com/dplecko/RaceMortalityICU/blob/main/data/d_diagnoses.csv).
MIMIC-IV uses ICD-9-CM for stays before 2015-10-01 and ICD-10-CM after.
IDEALIST uses ICD-10-CM throughout.

Usage
-----
    from drg_mapper import map_icd_to_group, map_dataframe

    # single code
    group = map_icd_to_group("I214", icd_version=10)  # → "Cardiovascular"

    # apply to a DataFrame that has columns 'icd_code' and 'icd_version'
    df["diagnosis_group"] = map_dataframe(df)

The 13 target groups (after consolidation of the two Musculoskeletal variants):
    Cardiovascular, Respiratory, Gastrointestinal, Neurological,
    Sepsis, Trauma, Haematological, Renal/Genitourinary,
    Musculoskeletal, Gynaecological, Metabolic, Undefined/Unknown
"""

from __future__ import annotations
import re
import pandas as pd

# ---------------------------------------------------------------------------
# ICD-10-CM prefix rules
# Each tuple: (prefix_or_tuple_of_prefixes, diagnosis_group)
# Rules are tested in order; first match wins.
# ---------------------------------------------------------------------------

_ICD10_RULES: list[tuple[tuple[str, ...] | str, str]] = [
    # ---- Sepsis (always check before Respiratory/Renal/Cardiovascular) ----
    (("A40", "A41", "A021", "B377"),                    "Sepsis"),
    # R65 = SIRS/sepsis response codes
    (("R652", "R651"),                                  "Sepsis"),

    # ---- Pulmonary embolism — Respiratory (ANZICS code 207, before broad CV sweep) ----
    (("I26",),                                          "Respiratory"),     # PE

    # ---- Cardiovascular ----
    (("I21", "I22"),                                    "Cardiovascular"),  # AMI
    (("I20",),                                          "Cardiovascular"),  # Unstable angina
    (("I50",),                                          "Cardiovascular"),  # CHF
    (("I10", "I11", "I12", "I13", "I15"),               "Cardiovascular"),  # Hypertension
    (("I42", "I43"),                                    "Cardiovascular"),  # Cardiomyopathy
    (("I44", "I45", "I46", "I47", "I48", "I49"),        "Cardiovascular"),  # Rhythm
    (("I46",),                                          "Cardiovascular"),  # Cardiac arrest
    (("I710", "I711", "I712", "I713",
      "I714", "I715", "I716", "I717",
      "I718", "I719"),                                  "Cardiovascular"),  # Aortic aneurysm
    (("I71",),                                          "Cardiovascular"),  # Aortic (broader)
    (("I70", "I72", "I73", "I74", "I77", "I79"),        "Cardiovascular"),  # Peripheral vasc
    (("I00", "I01", "I02", "I05", "I06", "I07", "I08",
      "I09", "I23", "I24", "I25", "I27", "I28",
      "I30", "I31", "I32", "I33", "I34", "I35", "I36",
      "I37", "I38", "I39", "I51", "I52"),               "Cardiovascular"),
    # Surgical cardiovascular procedures (Z codes / procedure codes via DRG)
    (("Z951", "Z952", "Z953", "Z954", "Z955"),          "Cardiovascular"),

    # ---- Respiratory ----
    (("J18", "J15", "J14", "J13", "J12",
      "J16", "J17"),                                    "Respiratory"),     # Pneumonia
    (("J69",),                                          "Respiratory"),     # Aspiration pneumonia
    (("J40", "J41", "J42", "J43", "J44"),               "Respiratory"),     # COPD
    (("J45", "J46"),                                    "Respiratory"),     # Asthma
    (("J80", "J81"),                                    "Respiratory"),     # Pulmonary oedema/ARDS
    (("J96", "J98", "J93", "J94", "J95"),               "Respiratory"),
    (("C33", "C34"),                                    "Respiratory"),     # Respiratory neoplasm
    (("J00", "J01", "J02", "J03", "J04", "J05",
      "J06", "J20", "J21", "J22"),                      "Respiratory"),
    (("R09",),                                          "Respiratory"),     # Respiratory arrest

    # ---- Gastrointestinal ----
    (("K70", "K71", "K72", "K73", "K74"),               "Gastrointestinal"),  # Hepatic failure/disease
    (("K57",),                                          "Gastrointestinal"),  # Diverticulosis bleed
    (("K25", "K26", "K27", "K28"),                      "Gastrointestinal"),  # Peptic ulcer bleed
    (("I850", "I864"),                                  "Gastrointestinal"),  # Varices
    (("K92",),                                          "Gastrointestinal"),  # GI bleed NOS
    (("K31", "K55", "K56"),                             "Gastrointestinal"),  # Obstruction/vascular
    (("K35", "K36", "K37", "K38", "K63", "K65"),        "Gastrointestinal"),  # Perforation/peritonitis
    (("K85", "K86"),                                    "Gastrointestinal"),  # Pancreatitis
    (("K80", "K81", "K82", "K83"),                      "Gastrointestinal"),  # Cholecystitis/cholangitis
    (("C15", "C16", "C17", "C18", "C19", "C20",
      "C21", "C22", "C23", "C24", "C25"),               "Gastrointestinal"),  # GI cancer
    (("K50", "K51", "K52", "K58", "K59"),               "Gastrointestinal"),  # Inflammatory GI
    (("K00", "K01", "K02", "K03", "K04", "K05",
      "K06", "K07", "K08", "K09", "K10", "K11",
      "K20", "K21", "K22", "K23", "K29", "K30",
      "K40", "K41", "K42", "K43", "K44", "K45",
      "K46", "K60", "K61", "K62", "K64", "K66",
      "K67", "K75", "K76", "K77", "K87", "K90",
      "K91"),                                           "Gastrointestinal"),

    # ---- Neurological ----
    (("I60",),                                          "Neurological"),    # Subarachnoid haem
    (("I61",),                                          "Neurological"),    # Intracerebral haem
    (("I62",),                                          "Neurological"),    # Subdural/epidural
    (("I63", "I64", "I65", "I66", "I67", "I68", "I69"), "Neurological"),   # Stroke/TIA
    (("G00", "G01", "G02", "G03", "G04", "G05"),        "Neurological"),    # Neuro infection
    (("C70", "C71", "C72"),                             "Neurological"),    # Neuro neoplasm
    (("G10", "G11", "G12", "G13", "G20", "G21", "G22",
      "G23", "G24", "G25", "G30", "G31", "G35", "G36",
      "G37", "G40", "G41"),                             "Neurological"),    # Neuromuscular/seizure
    (("G40", "G41"),                                    "Neurological"),    # Seizure
    (("R40",),                                          "Neurological"),    # Coma
    (("G80", "G81", "G82", "G83", "G89", "G90",
      "G91", "G92", "G93", "G94", "G95", "G96",
      "G97", "G98", "G99"),                             "Neurological"),

    # ---- Trauma ----
    (("S00", "S01", "S02", "S03", "S04", "S05",
      "S06", "S07", "S08", "S09"),                      "Trauma"),          # Head injury
    (("T00", "T01", "T02", "T03", "T04", "T05",
      "T06", "T07"),                                    "Trauma"),          # Multiple trauma
    (("T20", "T21", "T22", "T23", "T24", "T25",
      "T26", "T27", "T28", "T29", "T30", "T31",
      "T32"),                                           "Trauma"),          # Burns
    (("S10", "S11", "S12", "S13", "S14", "S15",
      "S16", "S17", "S18", "S19"),                      "Trauma"),          # Cervical/spinal

    # ---- Sepsis/Metabolic overlap: drug overdose & metabolic (Trauma group in CSV) ----
    (("T36", "T37", "T38", "T39", "T40", "T41",
      "T42", "T43", "T44", "T45", "T46", "T47",
      "T48", "T49", "T50", "T51", "T52", "T53",
      "T54", "T55", "T56", "T57", "T58", "T59",
      "T60", "T61", "T62", "T63", "T64", "T65"),        "Metabolic"),       # Drug OD/poisoning

    # ---- Haematological ----
    (("D50", "D51", "D52", "D53", "D55", "D56",
      "D57", "D58", "D59", "D60", "D61", "D62",
      "D63", "D64", "D65", "D66", "D67", "D68",
      "D69", "D70", "D71", "D72", "D73", "D74",
      "D75", "D76", "D77"),                             "Haematological"),
    (("C81", "C82", "C83", "C84", "C85", "C86",
      "C87", "C88", "C89", "C90", "C91", "C92",
      "C93", "C94", "C95", "C96"),                      "Haematological"),  # Haem neoplasm

    # ---- Renal / Genitourinary ----
    (("N17", "N18", "N19"),                             "Renal/Genitourinary"),  # AKI/CKD
    (("N00", "N01", "N02", "N03", "N04", "N05",
      "N06", "N07", "N08", "N10", "N11", "N12",
      "N13", "N14", "N15", "N16"),                      "Renal/Genitourinary"),
    (("O10", "O11", "O12", "O13", "O14", "O15",
      "O16"),                                           "Renal/Genitourinary"),  # Pre-eclampsia
    (("O67", "O72"),                                    "Renal/Genitourinary"),  # PPH
    (("C64", "C65", "C66", "C67", "C68"),               "Renal/Genitourinary"),  # Renal neoplasm
    (("N20", "N21", "N22", "N23", "N25", "N26",
      "N27", "N28", "N29", "N30", "N31", "N32",
      "N33", "N34", "N35", "N36", "N37", "N38",
      "N39", "N40", "N41", "N42", "N43", "N44",
      "N45", "N46", "N47", "N48", "N49", "N50",
      "N51", "N52", "N53"),                             "Renal/Genitourinary"),

    # ---- Gynaecological ----
    (("O00", "O01", "O02", "O03", "O04", "O05",
      "O06", "O07", "O08", "O09",
      "O20", "O21", "O22", "O23", "O24", "O25",
      "O26", "O28", "O29",
      "O30", "O31", "O32", "O33", "O34", "O35",
      "O36", "O40", "O41", "O42", "O43", "O44",
      "O45", "O46", "O47", "O48",
      "O60", "O61", "O62", "O63", "O64", "O65",
      "O66", "O68", "O69", "O70", "O71",
      "O73", "O74", "O75", "O80", "O82", "O85",
      "O86", "O87", "O88", "O89", "O90", "O91",
      "O92", "O94", "O95", "O96", "O97", "O98",
      "O99"),                                           "Gynaecological"),
    (("N60", "N61", "N62", "N63", "N64", "N70",
      "N71", "N72", "N73", "N74", "N75", "N76",
      "N77", "N80", "N81", "N82", "N83", "N84",
      "N85", "N86", "N87", "N88", "N89", "N90",
      "N91", "N92", "N93", "N94", "N95", "N96",
      "N97", "N98", "N99"),                             "Gynaecological"),

    # ---- Metabolic (non-drug) ----
    (("E10", "E11", "E12", "E13", "E14"),               "Metabolic"),       # Diabetes/DKA
    (("E00", "E01", "E02", "E03", "E04", "E05",
      "E06", "E07", "E15", "E16", "E20", "E21",
      "E22", "E23", "E24", "E25", "E26", "E27",
      "E28", "E29", "E30", "E31", "E32", "E34",
      "E35", "E40", "E41", "E42", "E43", "E44",
      "E45", "E46", "E50", "E51", "E52", "E53",
      "E54", "E55", "E56", "E58", "E59", "E60",
      "E61", "E63", "E64", "E65", "E66", "E67",
      "E68", "E70", "E71", "E72", "E73", "E74",
      "E75", "E76", "E77", "E78", "E79", "E80",
      "E83", "E84", "E85", "E86", "E87", "E88",
      "E89", "E90"),                                    "Metabolic"),

    # ---- Musculoskeletal (consolidates both Musculoskeletal variants) ----
    (("M00", "M01", "M02", "M03", "M04", "M05",
      "M06", "M07", "M08", "M09", "M10", "M11",
      "M12", "M13", "M14", "M15", "M16", "M17",
      "M18", "M19", "M20", "M21", "M22", "M23",
      "M24", "M25", "M30", "M31", "M32", "M33",
      "M34", "M35", "M36", "M40", "M41", "M42",
      "M43", "M45", "M46", "M47", "M48", "M49",
      "M50", "M51", "M53", "M54", "M60", "M61",
      "M62", "M63", "M65", "M66", "M67", "M70",
      "M71", "M72", "M75", "M76", "M77", "M79",
      "M80", "M81", "M82", "M83", "M84", "M85",
      "M86", "M87", "M88", "M89", "M90", "M91",
      "M92", "M93", "M94", "M95", "M96", "M99"),        "Musculoskeletal"),
    (("L00", "L01", "L02", "L03", "L04", "L05",
      "L08"),                                           "Musculoskeletal"),  # Cellulitis/skin infection
    (("L10", "L11", "L12", "L13", "L14", "L20",
      "L21", "L22", "L23", "L24", "L25", "L26",
      "L27", "L28", "L29", "L30", "L40", "L41",
      "L42", "L43", "L44", "L45", "L50", "L51",
      "L52", "L53", "L54", "L55", "L56", "L57",
      "L58", "L59", "L60", "L62", "L63", "L64",
      "L65", "L66", "L67", "L68", "L70", "L71",
      "L72", "L73", "L74", "L75", "L80", "L81",
      "L82", "L83", "L84", "L85", "L86", "L87",
      "L88", "L89", "L90", "L91", "L92", "L93",
      "L94", "L95", "L97", "L98", "L99"),               "Musculoskeletal"),
]

# ---------------------------------------------------------------------------
# ICD-9-CM prefix rules (for MIMIC-IV stays before 2015-10-01)
# ---------------------------------------------------------------------------

_ICD9_RULES: list[tuple[tuple[str, ...] | str, str]] = [
    # Sepsis
    (("038", "0038", "9959", "99591", "99592"),         "Sepsis"),

    # Cardiovascular
    (("410", "411"),                                    "Cardiovascular"),  # AMI
    (("412", "413", "414"),                             "Cardiovascular"),  # CAD/angina
    (("428",),                                          "Cardiovascular"),  # CHF
    (("401", "402", "403", "404", "405"),               "Cardiovascular"),  # HTN
    (("425",),                                          "Cardiovascular"),  # Cardiomyopathy
    (("426", "427"),                                    "Cardiovascular"),  # Rhythm
    (("427.5",),                                        "Cardiovascular"),  # Cardiac arrest
    (("441",),                                          "Cardiovascular"),  # Aortic aneurysm
    (("440", "442", "443", "444", "447"),               "Cardiovascular"),  # Peripheral vasc

    # Respiratory
    (("480", "481", "482", "483", "484", "485",
      "486"),                                           "Respiratory"),     # Pneumonia
    (("507",),                                          "Respiratory"),     # Aspiration
    (("490", "491", "492", "493", "494", "496"),        "Respiratory"),     # COPD/Asthma
    (("514", "518.4"),                                  "Respiratory"),     # Pulmonary oedema
    (("415.1",),                                        "Respiratory"),     # PE
    (("799.1",),                                        "Respiratory"),     # Respiratory arrest

    # Gastrointestinal
    (("570", "571", "572", "573"),                      "Gastrointestinal"),
    (("456.0", "456.20"),                               "Gastrointestinal"),  # Varices
    (("531", "532", "533", "534"),                      "Gastrointestinal"),  # Ulcer
    (("578",),                                          "Gastrointestinal"),  # GI bleed NOS
    (("560",),                                          "Gastrointestinal"),  # Obstruction
    (("540", "541", "542", "543", "567"),               "Gastrointestinal"),  # Perforation/peritonitis
    (("577",),                                          "Gastrointestinal"),  # Pancreatitis
    (("574", "575", "576"),                             "Gastrointestinal"),  # Cholecystitis

    # Neurological
    (("430",),                                          "Neurological"),    # SAH
    (("431",),                                          "Neurological"),    # ICH
    (("432",),                                          "Neurological"),    # Subdural
    (("433", "434", "435", "436", "437"),               "Neurological"),    # Stroke
    (("320", "321", "322", "323"),                      "Neurological"),    # Neuro infection
    (("780.01",),                                       "Neurological"),    # Coma
    (("345",),                                          "Neurological"),    # Seizure

    # Trauma
    (("800", "801", "802", "803", "804",
      "850", "851", "852", "853", "854"),               "Trauma"),          # Head trauma
    (("900", "901", "902", "903", "904",
      "905", "906", "907", "908"),                      "Trauma"),          # Multiple trauma
    (("940", "941", "942", "943", "944",
      "945", "946", "947", "948", "949"),               "Trauma"),          # Burns

    # Metabolic (drug overdose and metabolic)
    (("960", "961", "962", "963", "964", "965",
      "966", "967", "968", "969", "970"),               "Metabolic"),       # Drug OD
    (("250",),                                          "Metabolic"),       # Diabetes/DKA
    (("276",),                                          "Metabolic"),       # Electrolyte/metabolic

    # Haematological
    (("280", "281", "282", "283", "284", "285",
      "286", "287", "288", "289"),                      "Haematological"),
    (("200", "201", "202", "203", "204", "205",
      "206", "207", "208"),                             "Haematological"),

    # Renal/Genitourinary
    (("584", "585", "586", "580", "581",
      "582", "583"),                                    "Renal/Genitourinary"),
    (("642",),                                          "Renal/Genitourinary"),  # Pre-eclampsia
    (("666",),                                          "Renal/Genitourinary"),  # PPH

    # Gynaecological
    (("630", "631", "632", "633", "634", "635",
      "636", "637", "638", "639", "640", "641",
      "643", "644", "645", "646", "647", "648",
      "649", "650", "651", "652", "653", "654",
      "655", "656", "657", "658", "659", "660",
      "661", "662", "663", "664", "665", "667",
      "668", "669"),                                    "Gynaecological"),

    # Musculoskeletal
    (("680", "681", "682", "683", "684",
      "685", "686"),                                    "Musculoskeletal"),  # Cellulitis
    (("710", "711", "712", "713", "714", "715",
      "716", "717", "718", "719", "720", "721",
      "722", "723", "724", "725", "726", "727",
      "728", "729"),                                    "Musculoskeletal"),
]


# ---------------------------------------------------------------------------
# Core lookup
# ---------------------------------------------------------------------------

def _build_lookup(rules: list) -> list[tuple[tuple[str, ...], str]]:
    """Normalise rules to list of (tuple_of_prefixes, group)."""
    out = []
    for prefixes, group in rules:
        if isinstance(prefixes, str):
            prefixes = (prefixes,)
        out.append((prefixes, group))
    return out


_ICD10_LOOKUP = _build_lookup(_ICD10_RULES)
_ICD9_LOOKUP = _build_lookup(_ICD9_RULES)


def map_icd_to_group(code: str | None, icd_version: int = 10) -> str:
    """
    Map a single ICD code to a Plečko diagnosis_group string.

    Parameters
    ----------
    code : str | None
        ICD code, with or without dots. Case-insensitive.
    icd_version : int
        9 for ICD-9-CM, 10 for ICD-10-CM (default).

    Returns
    -------
    str
        One of the 13 diagnosis_group labels, or "Undefined/Unknown".
    """
    if not code or not isinstance(code, str):
        return "Undefined/Unknown"

    # Normalise: upper-case, strip dots and spaces
    c = re.sub(r"[\s.]", "", code.strip().upper())
    if not c:
        return "Undefined/Unknown"

    lookup = _ICD10_LOOKUP if icd_version == 10 else _ICD9_LOOKUP

    for prefixes, group in lookup:
        for p in prefixes:
            p_norm = re.sub(r"[\s.]", "", p.upper())
            if c.startswith(p_norm):
                return group

    return "Undefined/Unknown"


def map_dataframe(
    df: pd.DataFrame,
    code_col: str = "icd_code",
    version_col: str | None = "icd_version",
    default_version: int = 10,
) -> pd.Series:
    """
    Vectorised mapping over a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
    code_col : str
        Column with ICD codes.
    version_col : str | None
        Column with ICD version (int 9 or 10). If None, uses default_version.
    default_version : int
        Version to use when version_col is None or NaN.

    Returns
    -------
    pd.Series of str
        diagnosis_group for each row.
    """
    if version_col and version_col in df.columns:
        versions = df[version_col].fillna(default_version).astype(int)
    else:
        versions = pd.Series(default_version, index=df.index)

    return pd.Series(
        [
            map_icd_to_group(code, ver)
            for code, ver in zip(df[code_col], versions)
        ],
        index=df.index,
        dtype="object",
    )


# ---------------------------------------------------------------------------
# Convenience: assign a single group per stay from multiple diagnoses
# ---------------------------------------------------------------------------

# Priority order when a stay has diagnoses in multiple groups.
# Matches the ANZICS convention (most acute first).
_GROUP_PRIORITY = [
    "Trauma",
    "Sepsis",
    "Cardiovascular",
    "Neurological",
    "Respiratory",
    "Gastrointestinal",
    "Renal/Genitourinary",
    "Haematological",
    "Metabolic",
    "Gynaecological",
    "Musculoskeletal",
    "Undefined/Unknown",
]

_PRIORITY_INDEX = {g: i for i, g in enumerate(_GROUP_PRIORITY)}


def primary_group(groups: list[str]) -> str:
    """Return the highest-priority group from a list."""
    if not groups:
        return "Undefined/Unknown"
    return min(groups, key=lambda g: _PRIORITY_INDEX.get(g, 99))


def assign_stay_group(
    df: pd.DataFrame,
    stay_col: str,
    code_col: str = "icd_code",
    version_col: str | None = "icd_version",
    default_version: int = 10,
) -> pd.Series:
    """
    Assign one diagnosis_group per stay.

    Parameters
    ----------
    df : pd.DataFrame
        One row per ICD code (long format, e.g. from MIMIC-IV diagnoses_icd.csv
        or IDEALIST diagnosis table).
    stay_col : str
        Column with the stay/encounter identifier.
    code_col, version_col, default_version
        Passed to map_dataframe.

    Returns
    -------
    pd.Series
        Index = stay identifiers, values = diagnosis_group strings.
    """
    df = df.copy()
    df["_group"] = map_dataframe(df, code_col, version_col, default_version)
    return (
        df.groupby(stay_col)["_group"]
        .apply(lambda gs: primary_group(list(gs)))
        .rename("diagnosis_group")
    )


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _tests = [
        ("I214",  10, "Cardiovascular"),
        ("I500",  10, "Cardiovascular"),
        ("J189",  10, "Respiratory"),
        ("J440",  10, "Respiratory"),
        ("K72",   10, "Gastrointestinal"),
        ("K851",  10, "Gastrointestinal"),
        ("I619",  10, "Neurological"),
        ("I639",  10, "Neurological"),
        ("A419",  10, "Sepsis"),
        ("S060",  10, "Trauma"),
        ("T391",  10, "Metabolic"),
        ("N179",  10, "Renal/Genitourinary"),
        ("D65",   10, "Haematological"),
        ("O149",  10, "Renal/Genitourinary"),  # pre-eclampsia → Renal/GU per ANZICS code 902
        ("M161",  10, "Musculoskeletal"),
        ("L031",  10, "Musculoskeletal"),
        ("E119",  10, "Metabolic"),
        # ICD-9
        ("41001", 9, "Cardiovascular"),
        ("486",   9, "Respiratory"),
        ("0389",  9, "Sepsis"),
        ("43491", 9, "Neurological"),
        ("58400", 9, "Renal/Genitourinary"),
        ("",      10, "Undefined/Unknown"),
        (None,    10, "Undefined/Unknown"),
    ]
    failures = 0
    for code, ver, expected in _tests:
        result = map_icd_to_group(code, ver)
        status = "OK" if result == expected else f"FAIL (got {result})"
        print(f"  ICD-{ver} {code!r:12s} → {result:30s} {status}")
        if result != expected:
            failures += 1
    print(f"\n{len(_tests) - failures}/{len(_tests)} tests passed.")
