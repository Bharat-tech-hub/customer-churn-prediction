"""Tests for src.analytics.eda on small hand-built frames."""
import numpy as np
import pandas as pd
import pytest

from src.analytics.eda import (
    EdaError,
    build_eda_frame,
    churn_rate_by_bins,
    churn_rate_by_category,
    churn_rate_by_columns,
    numeric_summary_by_target,
    overall_churn,
    quantile_edges,
    wilson_interval,
)
from src.data.schema import ColumnSpec, FeatureSchema
from src.utils.config import BlankFillRule, DatasetConfig


def plan_df() -> pd.DataFrame:
    """10 customers. plan a: 4 (2 churned), b: 4 (1 churned), c: 2 (0 churned)."""
    return pd.DataFrame(
        {
            "plan": list("aaaabbbbcc"),
            "churn": [1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        }
    )


def months_df() -> pd.DataFrame:
    """Edges [0, 6, 12, 24]: bin 1 = 0,3,6 (2 of 3); bin 2 = 9,12 (1 of 2); bin 3 = 15,18,21 (0 of 3)."""
    return pd.DataFrame(
        {
            "months": [0, 3, 6, 9, 12, 15, 18, 21],
            "churn": [1, 1, 0, 1, 0, 0, 0, 0],
        }
    )


LABELS = ["0-6", "7-12", "13-24"]
EDGES = [0, 6, 12, 24]


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)


def test_wilson_interval_zero_customers_is_nan():
    lo, hi = wilson_interval(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_wilson_interval_stays_within_zero_and_one():
    for k, n in [(0, 10), (10, 10), (3, 10)]:
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_overall_churn():
    assert overall_churn(plan_df(), "churn") == {
        "customers": 10, "churned": 3, "churn_rate_pct": 30.0,
    }


def test_category_table_values_and_order():
    t = churn_rate_by_category(plan_df(), "plan", "churn", min_count=3)
    assert t["level"].tolist() == ["a", "b", "c"]
    assert t["customers"].tolist() == [4, 4, 2]
    assert t["churned"].tolist() == [2, 1, 0]
    assert t["churn_rate_pct"].tolist() == pytest.approx([50.0, 25.0, 0.0])
    assert t["share_of_customers_pct"].tolist() == pytest.approx([40.0, 40.0, 20.0])


def test_small_group_flag_uses_min_count():
    t = churn_rate_by_category(plan_df(), "plan", "churn", min_count=4)
    assert t["small_group"].tolist() == [False, False, True]


def test_missing_category_value_gets_its_own_level():
    df = pd.DataFrame({"plan": ["a", "a", None, "b"], "churn": [1, 0, 1, 0]})
    t = churn_rate_by_category(df, "plan", "churn", min_count=1)
    assert t["level"].tolist() == ["(missing)", "a", "b"]
    assert t["customers"].tolist() == [1, 2, 1]


def test_bins_values_and_order():
    t = churn_rate_by_bins(months_df(), "months", "churn", EDGES, LABELS, min_count=3)
    assert t["level"].tolist() == LABELS
    assert t["customers"].tolist() == [3, 2, 3]
    assert t["churned"].tolist() == [2, 1, 0]
    assert t["churn_rate_pct"].tolist() == pytest.approx([66.67, 50.0, 0.0])
    assert t["share_of_customers_pct"].tolist() == pytest.approx([37.5, 25.0, 37.5])


def test_bins_report_missing_and_outside_values():
    df = pd.DataFrame({"months": [1, np.nan, 100, 3], "churn": [1, 0, 1, 0]})
    t = churn_rate_by_bins(df, "months", "churn", EDGES, LABELS, min_count=1)
    assert t["level"].tolist() == ["0-6", "(missing)", "(outside bins)"]
    assert t["customers"].tolist() == [2, 1, 1]


def test_numeric_summary_by_target():
    df = pd.DataFrame({"x": [1, 2, 3, 5], "churn": [0, 0, 1, 1]})
    t = numeric_summary_by_target(df, ["x"], "churn").iloc[0]
    assert t["mean_stayed"] == pytest.approx(1.5)
    assert t["mean_churned"] == pytest.approx(4.0)
    assert t["median_stayed"] == pytest.approx(1.5)
    assert t["median_churned"] == pytest.approx(4.0)


def test_unknown_column_raises():
    with pytest.raises(EdaError, match="not found"):
        churn_rate_by_category(plan_df(), "nope", "churn")


def test_non_binary_target_raises():
    df = pd.DataFrame({"plan": ["a", "b"], "churn": [0, 2]})
    with pytest.raises(EdaError, match="0/1"):
        churn_rate_by_category(df, "plan", "churn")


def test_churn_rate_by_columns_combines_and_sorts():
    df = pd.DataFrame(
        {"plan": list("aabb"), "region": list("xyxy"), "churn": [1, 0, 1, 1]}
    )
    out = churn_rate_by_columns(df, ["plan", "region"], "churn", min_count=1)
    assert len(out) == 4
    assert set(out["variable"]) == {"plan", "region"}
    assert out.iloc[0]["variable"] == "plan" and out.iloc[0]["level"] == "b"
    assert out.iloc[0]["churn_rate_pct"] == 100.0


def test_build_eda_frame_cleans_and_adds_target():
    raw = pd.DataFrame(
        {
            "cid": ["c0", "c1", "c2", "c3", "c4", "c5"],
            "plan": [" a", "b ", "", "a", "b", "a"],
            "months": [0, 3, 0, 5, 6, 7],
            "charges": [" ", " ", "", "x", "40", "50.5"],
            "churn": ["Yes", "No ", "No", "Yes", "No", "No"],
        }
    )
    cfg = DatasetConfig(
        dataset_name="toy", target="churn", positive_label="Yes", negative_label="No",
        id_columns=("cid",),
        blank_fill_rules=(BlankFillRule("charges", 0.0, "months", 0.0),),
    )
    schema = FeatureSchema(
        "churn", ("cid",),
        (
            ColumnSpec("plan", "categorical", ("a", "b")),
            ColumnSpec("months", "numeric"),
            ColumnSpec("charges", "numeric"),
        ),
    )
    out = build_eda_frame(raw, cfg, schema)
    assert list(out.columns) == ["plan", "months", "charges", "churn"]
    assert out["churn"].tolist() == [1, 0, 0, 1, 0, 0]
    assert out["plan"].iloc[0] == "a"
    assert out["charges"].iloc[0] == 0.0


def test_quantile_edges():
    assert quantile_edges(pd.Series([1, 2, 3, 4, 5]), 4) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_quantile_edges_single_value_raises():
    with pytest.raises(EdaError, match="single distinct"):
        quantile_edges(pd.Series([2, 2, 2]))
