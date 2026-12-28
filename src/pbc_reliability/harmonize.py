"""Bring every source to one schema: column names, units and coding."""

from pathlib import Path

import pandas as pd

CONTINUOUS = ["n_days", "age_days", "bilirubin", "cholesterol", "albumin", "copper",
              "alk_phos", "sgot", "triglycerides", "platelets", "prothrombin"]
NOMINAL = ["status", "drug", "sex", "ascites", "hepatomegaly", "spiders", "edema"]
ORDINAL = ["stage"]
COLUMNS = CONTINUOUS + NOMINAL + ORDINAL

# Keys are lower-case column names as they appear in any of the sources.
RENAME = {
    "id": "id", "n_days": "n_days", "time": "n_days", "status": "status",
    "drug": "drug", "trt": "drug", "age": "age_days", "sex": "sex",
    "ascites": "ascites", "hepatomegaly": "hepatomegaly", "hepato": "hepatomegaly",
    "spiders": "spiders", "edema": "edema", "bilirubin": "bilirubin", "bili": "bilirubin",
    "cholesterol": "cholesterol", "chol": "cholesterol", "albumin": "albumin",
    "copper": "copper", "alk_phos": "alk_phos", "alk.phos": "alk_phos",
    "sgot": "sgot", "ast": "sgot", "tryglicerides": "triglycerides",
    "triglycerides": "triglycerides", "trig": "triglycerides",
    "platelets": "platelets", "platelet": "platelets",
    "prothrombin": "prothrombin", "protime": "prothrombin", "stage": "stage",
}

MISSING = ["", "NA", "NaN", "nan", "NaNN", "?"]

# The original Mayo table uses numeric codes; translate them to the labels used in A and B.
MAYO_CODES = {
    "status": {"0": "C", "1": "CL", "2": "D"},
    "drug": {"1": "D-penicillamine", "2": "Placebo"},
    "sex": {"f": "F", "m": "M"},
    "ascites": {"0": "N", "1": "Y"},
    "hepatomegaly": {"0": "N", "1": "Y"},
    "spiders": {"0": "N", "1": "Y"},
    "edema": {"0": "N", "0.5": "S", "1": "Y"},
}


def read_raw(path: Path) -> pd.DataFrame:
    """Read a CSV as text, so that no value changes before it is checked."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def harmonize(raw: pd.DataFrame, mayo_codes: bool = False) -> pd.DataFrame:
    """Return the table in the common schema. An unknown column is an error, not a warning."""
    raw = raw.drop(columns=[c for c in raw.columns if c.lower() in ("rownames", "unnamed: 0")])
    unknown = [c for c in raw.columns if c.strip().lower() not in RENAME]
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}")
    df = raw.rename(columns={c: RENAME[c.strip().lower()] for c in raw.columns})
    df = df.apply(lambda s: s.str.strip())
    df = df.mask(df.isin(MISSING))
    if mayo_codes:
        for col, codes in MAYO_CODES.items():
            bad = set(df[col].dropna()) - set(codes)
            if bad:
                raise ValueError(f"Unknown codes in column {col}: {bad}")
            df[col] = df[col].map(codes)
    for col in df.columns.intersection(CONTINUOUS + ORDINAL + ["id"]):
        df[col] = pd.to_numeric(df[col])  # an unreadable value stops processing
    if mayo_codes:
        df["age_days"] = (df["age_days"] * 365.25).round()  # this source records age in years
    order = [c for c in ["id", *COLUMNS] if c in df.columns]
    return df[order]


def load(source: str, raw_dir: Path) -> pd.DataFrame:
    return harmonize(read_raw(raw_dir / f"{source}.csv"), mayo_codes=source == "M")
