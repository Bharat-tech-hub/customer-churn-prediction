"""Tests for src.data.validation on a hand-built 12-row dataset.

Base data: churn Yes = rows 0, 3, 6, 10 (4 of 12 = 33%). plan cycles a, b, c.
usage has 11 distinct values (10.0 appears twice, under plans a and c).
No (plan, usage) pair repeats, so the base data produces zero findings.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.validation import DataValidationError, assert_trainable, validate_training_data
from src.utils.config import DEFAULT_THRESHOLDS, DatasetConfig


def base_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": [f"c{i}" for i in range(12)],
            "plan": ["a", "b", "c"] * 4,
            "usage": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 15.0, 25.0, 35.0, 45.0, 55.0, 10.0],
            "churn": ["Yes", "No", "No", "Yes", "No", "No", "Yes", "No", "No", "No", "Yes", "No"],
        }
    )


def make_cfg(**overrides) -> DatasetConfig:
    thresholds = dict(DEFAULT_THRESHOLDS, min_minority_count=2, leakage_min_level_size=2)
    thresholds.update(overrides.pop("thresholds", {}))
    return DatasetConfig(
        dataset_name="toy",
        target="churn",
        positive_label="Yes",
        negative_label="No",
        id_columns=("cid",),
        non_negative_columns=("usage",),
        thresholds=thresholds,
        **overrides,
    )


def names(findings):
    return {f.check for f in findings}


def get(findings, check):
    return [f for f in findings if f.check == check]


def test_clean_data_has_no_findings():
    report = validate_training_data(base_df(), make_cfg())
    assert report.findings == []
    assert report.passed


def test_missing_target_column_is_blocking():
    report = validate_training_data(base_df().drop(columns="churn"), make_cfg())
    assert names(report.blocking) == {"target_missing"}


def test_empty_dataframe_is_blocking():
    report = validate_training_data(pd.DataFrame(), make_cfg())
    assert names(report.blocking) == {"empty_data"}


def test_unexpected_target_label_is_blocking():
    df = base_df()
    df.loc[0, "churn"] = "Maybe"
    f = get(validate_training_data(df, make_cfg()).blocking, "target_unexpected_labels")
    assert len(f) == 1 and f[0].count == 1


def test_whitespace_in_target_label_is_a_warning():
    df = base_df()
    df.loc[0, "churn"] = "Yes "
    report = validate_training_data(df, make_cfg())
    assert "target_label_whitespace" in names(report.warnings)
    assert report.passed


def test_single_class_target_is_blocking():
    df = base_df()
    df["churn"] = "No"
    assert "single_class_target" in names(validate_training_data(df, make_cfg()).blocking)


def test_class_imbalance_is_a_warning():
    df = base_df()
    df["churn"] = ["Yes"] + ["No"] * 11
    report = validate_training_data(df, make_cfg(thresholds={"min_minority_count": 1}))
    assert "class_imbalance" in names(report.warnings)
    assert report.passed


def test_negative_value_is_blocking():
    df = base_df()
    df.loc[0, "usage"] = -5.0
    f = get(validate_training_data(df, make_cfg()).blocking, "negative_values")
    assert len(f) == 1 and f[0].column == "usage" and f[0].count == 1


def test_some_missing_values_is_a_warning():
    df = base_df()
    df.loc[[0, 1], "usage"] = np.nan
    report = validate_training_data(df, make_cfg())
    f = get(report.warnings, "missing_values")
    assert len(f) == 1 and f[0].column == "usage" and f[0].count == 2
    assert report.passed


def test_excessive_missing_is_blocking():
    df = base_df()
    df.loc[0:6, "usage"] = np.nan  # 7 of 12 rows
    assert "excessive_missing" in names(validate_training_data(df, make_cfg()).blocking)


def test_unconfigured_identifier_is_flagged_but_configured_one_is_not():
    df = base_df()
    df["ref"] = [f"r{i}" for i in range(12)]
    report = validate_training_data(df, make_cfg())
    assert [f.column for f in get(report.warnings, "likely_identifier")] == ["ref"]


def test_feature_identical_rows_with_conflicting_labels():
    extra = pd.DataFrame([{"cid": "c12", "plan": "b", "usage": 20.0, "churn": "Yes"}])
    df = pd.concat([base_df(), extra], ignore_index=True)
    report = validate_training_data(df, make_cfg())
    assert get(report.warnings, "feature_identical_rows")[0].count == 1
    assert get(report.warnings, "conflicting_labels")[0].count == 1


def test_blank_and_numeric_text_column_is_flagged():
    df = base_df()
    df["charges"] = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "1", " ", "2"]
    report = validate_training_data(df, make_cfg())
    blank = get(report.warnings, "blank_values")
    num = get(report.warnings, "numeric_stored_as_text")
    assert [f.column for f in blank] == ["charges"] and blank[0].count == 1
    assert [f.column for f in num] == ["charges"] and num[0].count == 1
    assert report.passed


def test_perfect_predictor_is_blocking():
    df = base_df()
    df["leak"] = df["churn"].map({"Yes": "Y", "No": "N"})
    f = get(validate_training_data(df, make_cfg()).blocking, "perfect_predictor")
    assert [x.column for x in f] == ["leak"]


def test_configured_leakage_suspect_is_blocking():
    report = validate_training_data(base_df(), make_cfg(leakage_suspects=("usage",)))
    assert "leakage_suspect" in names(report.blocking)


def test_assert_trainable_raises_on_blocking():
    report = validate_training_data(base_df().drop(columns="churn"), make_cfg())
    with pytest.raises(DataValidationError, match="target_missing"):
        assert_trainable(report)


def test_assert_trainable_passes_with_warnings_only():
    df = base_df()
    df.loc[[0, 1], "usage"] = np.nan
    report = validate_training_data(df, make_cfg())
    assert report.warnings and not report.blocking
    assert_trainable(report)


def test_to_frame_has_expected_columns_and_rows():
    df = base_df()
    df.loc[[0, 1], "usage"] = np.nan
    report = validate_training_data(df, make_cfg())
    frame = report.to_frame()
    assert list(frame.columns) == ["severity", "check", "column", "count", "detail", "recommendation"]
    assert len(frame) == len(report.findings)


def test_numeric_text_column_is_not_flagged_as_high_cardinality():
    df = base_df()
    df["charges"] = ["1", "2", "3", "4", "5", "6", "7", "8", "1", "2", "3", "4"]
    df["note"] = ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n1", "n2", "n3", "n4"]
    report = validate_training_data(df, make_cfg(thresholds={"max_cardinality": 5}))
    flagged = [f.column for f in get(report.warnings, "high_cardinality")]
    assert flagged == ["note"]
