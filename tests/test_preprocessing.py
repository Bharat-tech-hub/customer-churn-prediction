"""Tests for src.features.preprocessing on a hand-built 4-row training frame.

Train: plan a,b,a,b | months 0,2,4,6 | charges " ",20,40,60.
Rule: blank charges become 0.0 when months == 0, so cleaned charges = 0,20,40,60.
Train means: months 3.0, charges 30.0. Population std: sqrt(5) and sqrt(500).
Output columns: months, charges, plan_a, plan_b.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.data.schema import ColumnSpec, FeatureSchema
from src.features.preprocessing import (
    PreprocessingError,
    build_preprocessor,
    feature_names,
    transform_to_frame,
)
from src.utils.config import BlankFillRule, DatasetConfig

FEATURES = ["plan", "months", "charges"]


def make_cfg() -> DatasetConfig:
    return DatasetConfig(
        dataset_name="toy",
        target="churn",
        positive_label="Yes",
        negative_label="No",
        id_columns=("cid",),
        blank_fill_rules=(BlankFillRule("charges", 0.0, "months", 0.0),),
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


def train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "plan": ["a", "b", "a", "b"],
            "months": [0, 2, 4, 6],
            "charges": [" ", "20", "40", "60"],
        }
    )


def held_out_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"plan": ["a", "b"], "months": [100, 200], "charges": ["1000", "2000"]}
    )


def fitted(df: pd.DataFrame | None = None):
    pipe = build_preprocessor(make_schema(), make_cfg())
    return pipe.fit(train_df() if df is None else df)


def scaler_of(pipe):
    return pipe.named_steps["encode"].named_transformers_["num"].named_steps["scale"]


def imputer_of(pipe):
    return pipe.named_steps["encode"].named_transformers_["num"].named_steps["impute"]


def test_output_values_for_first_train_row():
    out = transform_to_frame(fitted(), train_df())
    row = out.iloc[0]
    assert row["months"] == pytest.approx(-3 / np.sqrt(5))
    assert row["charges"] == pytest.approx(-30 / np.sqrt(500))
    assert row["plan_a"] == 1.0 and row["plan_b"] == 0.0


def test_feature_names_and_shape():
    pipe = fitted()
    assert feature_names(pipe) == ["months", "charges", "plan_a", "plan_b"]
    assert pipe.transform(train_df()).shape == (4, 4)


def test_fit_uses_training_rows_only():
    pipe = fitted()
    assert scaler_of(pipe).mean_.tolist() == pytest.approx([3.0, 30.0])
    before = scaler_of(pipe).mean_.copy()
    out = transform_to_frame(pipe, held_out_df())
    np.testing.assert_array_equal(scaler_of(pipe).mean_, before)
    assert out["months"].iloc[0] == pytest.approx((100 - 3) / np.sqrt(5))
    both = pd.concat([train_df(), held_out_df()], ignore_index=True)
    assert not np.allclose(scaler_of(fitted(both)).mean_, [3.0, 30.0])


def test_median_imputation_uses_training_median():
    train = pd.DataFrame(
        {
            "plan": ["a", "b", "a", "b"],
            "months": ["1", "2", "3", " "],
            "charges": ["10", "20", "30", "40"],
        }
    )
    pipe = fitted(train)
    assert imputer_of(pipe).statistics_.tolist() == pytest.approx([2.0, 25.0])
    probe = pd.DataFrame({"plan": ["a"], "months": [" "], "charges": ["25"]})
    assert transform_to_frame(pipe, probe)["months"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_unseen_category_is_ignored():
    probe = pd.DataFrame({"plan": ["z"], "months": [2], "charges": ["20"]})
    out = transform_to_frame(fitted(), probe)
    assert out[["plan_a", "plan_b"]].to_numpy().sum() == 0.0


def test_blank_categorical_at_prediction_is_ignored():
    probe = pd.DataFrame({"plan": [""], "months": [2], "charges": ["20"]})
    out = transform_to_frame(fitted(), probe)
    assert out[["plan_a", "plan_b"]].to_numpy().sum() == 0.0


def test_prediction_needs_no_target_column():
    pipe = fitted()
    plain = held_out_df()
    extra = held_out_df()
    extra["churn"] = ["Yes", "No"]
    extra["cid"] = ["x", "y"]
    np.testing.assert_array_equal(pipe.transform(plain), pipe.transform(extra))


def test_unfitted_pipeline_raises():
    pipe = build_preprocessor(make_schema(), make_cfg())
    with pytest.raises(NotFittedError):
        pipe.transform(train_df())


def test_output_is_dense_and_has_no_nan():
    probe = pd.DataFrame({"plan": ["a", ""], "months": [" ", 3], "charges": ["x", "30"]})
    out = fitted().transform(probe)
    assert isinstance(out, np.ndarray)
    assert not np.isnan(out).any()


def test_all_missing_numeric_column_is_kept():
    train = pd.DataFrame(
        {"plan": ["a", "b", "a", "b"], "months": [1, 2, 3, 4], "charges": ["", "", "", ""]}
    )
    pipe = fitted(train)
    out = pipe.transform(train)
    assert out.shape == (4, 4)
    assert not np.isnan(out).any()


def test_empty_schema_raises():
    with pytest.raises(PreprocessingError):
        build_preprocessor(FeatureSchema("churn", (), ()), make_cfg())


def test_pipeline_is_cloneable_and_clone_gives_same_output():
    original = fitted()
    copy = clone(build_preprocessor(make_schema(), make_cfg())).fit(train_df())
    np.testing.assert_allclose(copy.transform(held_out_df()), original.transform(held_out_df()))
