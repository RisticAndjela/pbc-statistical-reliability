"""Paths, data sources and constants shared by all scenarios."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

SEED = 20261228
N_BOOT = 2_000   # minimum number of bootstrap resamples in the specification
N_MC = 1_000     # minimum number of Monte Carlo simulations in the specification
N_SIM = 10_000   # simulations where only a t statistic is needed, so more are affordable
ALPHA = 0.05
COPIES = [1, 2, 5, 10]
MISSING_RATES = [0.1, 0.3, 0.5]
N_IMPUTE = 20    # imputed data sets per cohort in multiple imputation
EFFECTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # standardised mean differences

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {
    "A": KAGGLE + "joebeachcapital/cirrhosis-patient-survival-prediction",
    "B": KAGGLE + "fedesoriano/cirrhosis-prediction-dataset",
    "C": KAGGLE + "aadarshvelu/liver-cirrhosis-stage-classification",
    # M: original Mayo PBC table from the R package `survival`, used only to check provenance.
    "M": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbc.csv",
}
