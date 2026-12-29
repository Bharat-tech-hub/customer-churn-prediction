"""Tests for src.data.prediction_validation.

The schema comes from a 6-row training frame (plan a/b/c, usage numeric and
non-negative, charges numeric text). Prediction frames have 4 rows and no target.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.prediction_validation import validate_prediction_data
from src.data.schema import build_schema
from src.utils.config import DatasetConfig


def make_cfg() -> DatasetConfig:
    return DatasetConfig(
        dataset_name="toy",
        target="churn",
        positive_label="Yes",
        negative_label="No",
        id_columns=("cid",),
        non_negative_columns=("usage",),
    )


def train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": [f"c{i}" for i in range(6)],
            "plan": ["a", "b", "c", "a", "b", "c"],
            "usage": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "charges": ["10", "20", " ", "40", "50", "60"],
            "churn": ["Yes", "No", "No", "Yes", "No", "No"],
        }
    )


def pred_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": ["p0", "p1", "p2", "p3"],
            "plan": ["a", "b", "c", "a"],
            "usage": [1.0, 2.0, 3.0, 4.0],
            "charges": ["10", "20", "30", "40"],
        }
    )


@pytest.fixture
def schema():
    return build_schema(train_df(), make_cfg())


def get(findings, check):
    return [f for f in findings if f.check == check]


def test_clean_frame_without_target_has_no_findings(schema):
    df = pred_df()
    assert "churn" not in df.columns
    report = validate_prediction_data(df, schema)
    assert report.findings == []
    assert report.passed


def test_whitespace_around_known_category_is_accepted(schema):
    df = pred_df()
    df["plan"] = [" a", "b ", "c", "a"]
    assert validate_prediction_data(df, schema).findings == []


def test_missing_required_column_is_blocking(schema):
    report = validate_prediction_data(pred_df().drop(columns="usage"), schema)
    f = get(report.blocking, "missing_required_column")
    assert [x.column for x in f] == ["usage"]
    assert not report.passed


def test_target_column_present_is_only_a_warning(schema):
    df = pred_df()
    df["churn"] = "No"
    report = validate_prediction_data(df, schema)
    assert [f.column for f in get(report.warnings, "target_column_present")] == ["churn"]
    assert report.passed


def test_extra_columns_are_a_warning(schema):
    df = pred_df()
    df["notes"] = "x"
    report = validate_prediction_data(df, schema)
    assert get(report.warnings, "extra_columns")[0].count == 1
    assert report.passed


def test_unseen_category_is_a_warning(schema):
    df = pred_df()
    df["plan"] = ["a", "z", "z", "a"]
    report = validate_prediction_data(df, schema)
    f = get(report.warnings, "unseen_categories")
    assert len(f) == 1 and f[0].column == "plan" and f[0].count == 2
    assert report.passed


def test_blank_categorical_value_is_a_warning(schema):
    df = pred_df()
    df["plan"] = ["a", "", "c", "a"]
    f = get(validate_prediction_data(df, schema).warnings, "missing_values")
    assert len(f) == 1 and f[0].column == "plan" and f[0].count == 1


def test_missing_numeric_value_is_a_warning(schema):
    df = pred_df()
    df["usage"] = [1.0, np.nan, 3.0, 4.0]
    f = get(validate_prediction_data(df, schema).warnings, "missing_values")
    assert len(f) == 1 and f[0].column == "usage" and f[0].count == 1


def test_unparseable_numeric_is_a_warning(schema):
    df = pred_df()
    df["charges"] = ["10", "abc", "30", "40"]
    report = validate_prediction_data(df, schema)
    f = get(report.warnings, "invalid_numeric")
    assert len(f) == 1 and f[0].column == "charges" and f[0].count == 1
    assert report.passed


def test_negative_value_in_non_negative_column_is_blocking(schema):
    df = pred_df()
    df["usage"] = [-1.0, 2.0, 3.0, 4.0]
    f = get(validate_prediction_data(df, schema).blocking, "negative_values")
    assert len(f) == 1 and f[0].column == "usage" and f[0].count == 1


def test_mostly_unusable_column_is_blocking(schema):
    df = pred_df()
    df["charges"] = ["x", "x", "x", "x"]
    f = get(validate_prediction_data(df, schema).blocking, "column_mostly_unusable")
    assert [x.column for x in f] == ["charges"]


def test_missing_id_column_is_a_warning(schema):
    report = validate_prediction_data(pred_df().drop(columns="cid"), schema)
    assert [f.column for f in get(report.warnings, "id_column_missing")] == ["cid"]
    assert report.passed


def test_duplicate_ids_are_a_warning(schema):
    df = pred_df()
    df["cid"] = ["p0", "p0", "p2", "p3"]
    assert get(validate_prediction_data(df, schema).warnings, "duplicate_ids")[0].count == 1


def test_empty_frame_is_blocking(schema):
    report = validate_prediction_data(pd.DataFrame(), schema)
    assert [f.check for f in report.blocking] == ["empty_data"]


def test_duplicate_column_names_are_blocking(schema):
    df = pd.DataFrame([["p0", "a", "b", 1.0, "10"]], columns=["cid", "plan", "plan", "usage", "charges"])
    report = validate_prediction_data(df, schema)
    assert [f.check for f in report.blocking] == ["duplicate_column_names"]


def test_input_frame_is_not_modified(schema):
    df = pred_df()
    df["plan"] = ["a", "z", "", "a"]
    before = df.copy()
    validate_prediction_data(df, schema)
    pd.testing.assert_frame_equal(df, before)
