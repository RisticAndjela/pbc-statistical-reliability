# Statistical Reliability of Medical Data

**How synthetic samples, duplication and dataset heterogeneity affect inference about liver cirrhosis**

A Statistical Programming course project. It asks how much new information a larger number of rows really
brings. The unit of analysis is an independent patient, not a row in a file.

## Data

| Label | Source | Role |
| --- | --- | --- |
| A | [Cirrhosis Patient Survival Prediction](https://www.kaggle.com/datasets/joebeachcapital/cirrhosis-patient-survival-prediction) | reference clinical cohort |
| B | [Cirrhosis Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/cirrhosis-prediction-dataset) | agreement check against A |
| C | [Liver Cirrhosis Stage Classification](https://www.kaggle.com/datasets/aadarshvelu/liver-cirrhosis-stage-classification) | synthetically extended set |
| M | Mayo PBC table from the R package `survival` ([Rdatasets](https://github.com/vincentarelbundock/Rdatasets)) | provenance check only |

Raw data are not stored in the repository; a script downloads them.

## Running

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/00_download.py
python scripts/01_s0_audit.py
python scripts/02_s1_duplication.py
python scripts/03_s2_missing.py
pytest
```

## Scenarios

| Scenario | Content | Status |
| --- | --- | --- |
| S0 | provenance, overlap, EDA, baseline 95% intervals | [report](outputs/S0_report.md) |
| S1 | duplication ×2, ×5, ×10 (central experiment) | [report](outputs/S1_report.md) |
| S2 | missing values: MCAR, MAR, MNAR | [report](outputs/S2_report.md) |
| S3 | synthetic data: A and C | next |
| S4 | OLS on unique and duplicated records | planned |

## Layout

```
src/pbc_reliability/   harmonisation, audit, statistics, figures
scripts/               one script per scenario
tests/                 tests
outputs/               tables, figures and reports
```
