"""Tests for src.data.cleaning on a hand-built 6-row dataset.

Rows (months, charges): 0 " " | 3 " " | 0 "" | 5 "x" | 6 "40" | 7 "50.5".
Rule: blank charges become 0.0 when months == 0.
Expected charges: [0.0, NaN (blank, months 3), 0.0, NaN (invalid), 40.0, 50.5].
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.data.cleaning import (
    CleaningError,
    DataCleaner,
    clean_frame,
    prepare_training_xy,
    select_features,
)
from src.data.schema import ColumnSpec, FeatureSchema
from src.utils.config import BlankFillRule, DatasetConfig

RULE = BlankFillRule("charges", 0.0, "months", 0.0)
NUM = ("months", "charges")
CAT = ("plan",)


def raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": ["c0", "c1", "c2", "c3", "c4", "c5"],
            "plan": [" a", "b ", "", "a", "b", "a"],
            "months": [0, 3, 0, 5, 6, 7],
            "charges": [" ", " ", "", "x", "40", "50.5"],
            "churn": ["Yes", "No ", "No", "Yes", "No", "No"],
        }
    )


def make_cfg() -> DatasetConfig:
    return DatasetConfig(
        dataset_name="toy",
        target="churn",
        positive_label="Yes",
        negative_label="No",
        id_columns=("cid",),
    )


def make_schema() -> FeatureSchema:
    return FeatureSchema(
        "churn",
        ("cid",),
        (
            ColumnSpec("plan", "categorical", ("a", "b")),
            ColumnSpec("months", "numeric"),
            ColumnSpec("charges", "numeric"),
        ),
    )


def test_blank_fill_rule_applies_only_when_condition_holds():
    out, log = clean_frame(raw_df(), NUM, CAT, (RULE,))
    vals = out["charges"].tolist()
    assert vals[0] == 0.0 and vals[2] == 0.0
    assert np.isnan(vals[1]) and np.isnan(vals[3])
    assert vals[4:] == [40.0, 50.5]
    assert log["blank_filled"] == {"charges": 2}
    assert log["blank_left_missing"] == {"charges": 1}
    assert log["invalid_to_nan"] == {"charges": 1}


def test_unconditional_rule_fills_every_blank():
    rule = BlankFillRule("charges", -1.0)
    out, _ = clean_frame(raw_df(), ("charges",), (), (rule,))
    assert out["charges"].tolist()[:3] == [-1.0, -1.0, -1.0]
    assert np.isnan(out["charges"].iloc[3])


def test_categorical_text_is_stripped_and_blank_becomes_nan():
    out, log = clean_frame(raw_df(), NUM, CAT, (RULE,))
    plan = out["plan"].tolist()
    assert plan[0] == "a" and plan[1] == "b"
    assert pd.isna(plan[2])
    assert log["blank_categorical_to_nan"] == {"plan": 1}


def test_integer_numeric_column_becomes_float():
    out, _ = clean_frame(raw_df(), NUM, CAT, (RULE,))
    assert out["months"].dtype == "float64"


def test_input_frame_is_not_modified():
    df = raw_df()
    before = df.copy()
    clean_frame(df, NUM, CAT, (RULE,))
    pd.testing.assert_frame_equal(df, before)


def test_missing_column_raises():
    with pytest.raises(CleaningError, match="not found"):
        clean_frame(raw_df().drop(columns="charges"), ("charges",), (), ())


def test_rule_condition_column_must_exist():
    with pytest.raises(CleaningError, match="not found"):
        clean_frame(raw_df().drop(columns="months"), ("charges",), (), (RULE,))


def test_data_cleaner_matches_clean_frame_and_survives_clone():
    cleaner = DataCleaner(NUM, CAT, (RULE,))
    out = clone(cleaner).fit(raw_df()).transform(raw_df())
    expected, _ = clean_frame(raw_df(), NUM, CAT, (RULE,))
    pd.testing.assert_frame_equal(out, expected)


def test_prepare_training_xy_splits_target_ids_and_features():
    X, y, ids = prepare_training_xy(raw_df(), make_cfg(), make_schema())
    assert list(X.columns) == ["plan", "months", "charges"]
    assert y.tolist() == [1, 0, 0, 1, 0, 0]
    assert y.name == "churn" and y.dtype == "int64"
    assert list(ids.columns) == ["cid"] and len(ids) == 6


def test_prepare_training_xy_rejects_unexpected_label():
    df = raw_df()
    df.loc[0, "churn"] = "Maybe"
    with pytest.raises(CleaningError, match="unexpected"):
        prepare_training_xy(df, make_cfg(), make_schema())


def test_prepare_training_xy_rejects_missing_target_value():
    df = raw_df()
    df.loc[0, "churn"] = np.nan
    with pytest.raises(CleaningError, match="missing"):
        prepare_training_xy(df, make_cfg(), make_schema())


def test_prepare_training_xy_requires_target_column():
    with pytest.raises(CleaningError, match="Target column"):
        prepare_training_xy(raw_df().drop(columns="churn"), make_cfg(), make_schema())


def test_select_features_orders_columns_and_drops_extras():
    df = raw_df().drop(columns="churn")
    df["extra"] = 1
    X = select_features(df, make_schema())
    assert list(X.columns) == ["plan", "months", "charges"]


def test_select_features_missing_column_raises():
    with pytest.raises(CleaningError, match="months"):
        select_features(raw_df().drop(columns="months"), make_schema())


def test_select_features_does_not_require_the_target():
    df = raw_df().drop(columns=["churn", "cid"])
    assert "churn" not in select_features(df, make_schema()).columns
