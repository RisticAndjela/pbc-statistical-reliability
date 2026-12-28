import numpy as np
import pandas as pd
import pytest

from pbc_reliability import audit


def frame(**kw):
    base = {"id": [1, 2, 3], "age_days": [100.0, 200.0, 300.0], "n_days": [10.0, 20.0, 30.0],
            "bilirubin": [1.0, np.nan, 3.0], "albumin": [3.0, 3.5, 4.0], "sex": ["F", None, "M"]}
    return pd.DataFrame(base | kw)


def test_identical_frames_have_no_differences():
    summary, diffs = audit.compare_by_id(frame(), frame())
    assert diffs.empty and (summary["equal"] == 3).all()


def test_differences_are_split_into_value_and_missing():
    other = frame(bilirubin=[1.0, 2.0, 9.0])
    summary, diffs = audit.compare_by_id(frame(), other)
    row = summary.set_index("column").loc["bilirubin"]
    assert (row["different_value"], row["missing_in_one_only"]) == (1, 1)
    assert set(diffs["id"]) == {2, 3}


def test_row_order_does_not_matter():
    _, diffs = audit.compare_by_id(frame(), frame().iloc[::-1])
    assert diffs.empty


def test_repeated_id_is_an_error():
    with pytest.raises(ValueError):
        audit.compare_by_id(frame(id=[1, 1, 2]), frame())


def test_provenance_and_duplicates():
    cand = pd.concat([frame(), frame(), frame(age_days=[1.0, 2.0, 3.0])], ignore_index=True)
    assert audit.provenance(cand, frame())["linked"].tolist() == [6, 6, 6, 6]
    assert audit.duplicate_summary(cand) == {"rows": 9, "distinct": 6, "surplus_copies": 3,
                                             "max_repeats": 2}


def test_imputed_values_finds_the_filled_mean():
    ref = frame(cholesterol=[100.0, np.nan, 300.0], bilirubin=[1.0, 2.0, 3.0])
    cand = ref.drop(columns="id").assign(cholesterol=[100.0, 200.0, 300.0])
    row = audit.imputed_values(audit.link_rows(cand, ref), ref).set_index("column").loc["cholesterol"]
    assert (row["rows"], row["most_common_fill"], row["reference_mean"]) == (1, 200.0, 200.0)
