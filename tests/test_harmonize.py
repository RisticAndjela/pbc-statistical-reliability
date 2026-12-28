import pandas as pd
import pytest

from pbc_reliability import harmonize


def test_harmonize_mayo_codes_and_age():
    raw = pd.DataFrame({"id": ["1"], "time": ["400"], "status": ["2"], "trt": ["1"], "age": ["58.76522929500342"],
                        "sex": ["f"], "ascites": ["1"], "hepato": ["NA"], "spiders": ["0"], "edema": ["0.5"]})
    row = harmonize.harmonize(raw, mayo_codes=True).iloc[0]
    assert (row["age_days"], row["status"], row["edema"]) == (21464, "D", "S")
    assert pd.isna(row["hepatomegaly"])


def test_unknown_column_is_an_error():
    with pytest.raises(ValueError):
        harmonize.harmonize(pd.DataFrame({"unknown_name": ["1"]}))
