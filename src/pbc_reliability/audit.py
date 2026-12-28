"""Provenance checks: do two sources contain the same patients?"""

import numpy as np
import pandas as pd

from .harmonize import COLUMNS, CONTINUOUS


def _equal(x: pd.Series, y: pd.Series) -> np.ndarray:
    """Cell-wise equality; two missing values count as equal."""
    both_na = (x.isna() & y.isna()).to_numpy()
    if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
        same = np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=0, atol=1e-6)
    else:
        same = (x.astype(object) == y.astype(object)).fillna(False).to_numpy(bool)
    return both_na | same


def compare_by_id(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare rows that share an ID. Return a per-column summary and a list of all differences."""
    for name, df in (("left", left), ("right", right)):
        if df["id"].duplicated().any():
            raise ValueError(f"ID is not unique: {name}")
    ids = left["id"][left["id"].isin(right["id"])]
    l = left.set_index("id").loc[ids]
    r = right.set_index("id").loc[ids]
    summary, diffs = [], []
    for col in [c for c in COLUMNS if c in l and c in r]:
        eq = _equal(l[col], r[col])
        value_diff = ~eq & l[col].notna().to_numpy() & r[col].notna().to_numpy()
        summary.append({"column": col, "pairs": len(ids), "equal": int(eq.sum()),
                        "different_value": int(value_diff.sum()),
                        "missing_in_one_only": int((~eq & ~value_diff).sum())})
        for i in np.flatnonzero(~eq):
            diffs.append({"id": ids.iloc[i], "column": col,
                          "left": l[col].iloc[i], "right": r[col].iloc[i]})
    return pd.DataFrame(summary), pd.DataFrame(diffs, columns=["id", "column", "left", "right"])


def _keys(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Text fingerprint of a row; numbers are rounded so that 1 and 1.0 agree."""
    parts = [df[c].round(4).map(lambda v: f"{v:.4f}") if pd.api.types.is_numeric_dtype(df[c])
             else df[c].fillna("nan").astype(str) for c in cols]
    return pd.concat(parts, axis=1).agg("|".join, axis=1)


def match_without_id(candidate: pd.DataFrame, reference: pd.DataFrame,
                     cols: list[str]) -> np.ndarray:
    """For each candidate row: does the reference hold a row with the same values in `cols`?"""
    return _keys(candidate, cols).isin(set(_keys(reference, cols))).to_numpy()


def provenance(candidate: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """How many candidate rows can be linked to the reference, under increasingly strict keys."""
    keys = {
        "age": ["age_days"],
        "age + follow-up": ["age_days", "n_days"],
        "age + follow-up + bilirubin + albumin": ["age_days", "n_days", "bilirubin", "albumin"],
        "all shared columns": [c for c in COLUMNS if c in candidate and c in reference],
    }
    rows = []
    for name, cols in keys.items():
        hit = match_without_id(candidate, reference, cols)
        ref_keys = _keys(reference, cols)
        rows.append({"key": name, "rows": len(candidate), "linked": int(hit.sum()),
                     "linked_pct": 100 * hit.mean(),
                     "reference_rows_found": int(ref_keys.isin(set(_keys(candidate, cols))).sum()),
                     "key_unique_in_reference": not ref_keys.duplicated().any()})
    return pd.DataFrame(rows)


def duplicate_summary(df: pd.DataFrame) -> dict[str, int]:
    """Count fully repeated rows, ignoring the ID column."""
    k = _keys(df, [c for c in COLUMNS if c in df])
    return {"rows": len(k), "distinct": int(k.nunique()),
            "surplus_copies": int(k.duplicated().sum()), "max_repeats": int(k.value_counts().max())}


def value_support(candidate: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Share of candidate values that occur in the reference at all, per column."""
    rows = []
    for col in [c for c in CONTINUOUS if c in candidate and c in reference]:
        x, ref = candidate[col].dropna().round(4), reference[col].dropna().round(4)
        rows.append({"column": col, "distinct_in_candidate": x.nunique(),
                     "distinct_in_reference": ref.nunique(),
                     "in_reference_pct": 100 * x.isin(set(ref)).mean(),
                     "out_of_range_pct": 100 * ((x < ref.min()) | (x > ref.max())).mean()})
    return pd.DataFrame(rows)


LINK = ["age_days", "n_days", "bilirubin", "albumin"]


def link_rows(candidate: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Join candidate rows to reference patients on the LINK key.

    A match means the row carries that patient's key values, not that it equals the original in every column.
    """
    if reference.duplicated(LINK).any():
        raise ValueError("Key is not unique in the reference")
    return candidate.reset_index(drop=True).merge(reference, on=LINK, suffixes=("", "_ref"),
                                                  validate="many_to_one")


def imputed_values(linked: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """What the candidate holds where the reference value is missing."""
    rows = []
    for col in [c for c in COLUMNS if f"{c}_ref" in linked and reference[c].isna().any()]:
        filled = linked.loc[linked[f"{col}_ref"].isna(), col].dropna()
        if filled.empty:
            continue
        counts = filled.value_counts()
        numeric = col in CONTINUOUS
        rows.append({"column": col, "rows": len(filled), "most_common_fill": counts.index[0],
                     "share_pct": 100 * counts.iloc[0] / len(filled),
                     "reference_mean": reference[col].mean() if numeric else np.nan})
    return pd.DataFrame(rows)
