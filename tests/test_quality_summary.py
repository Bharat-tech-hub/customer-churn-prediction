"""Tests for src.data.quality_summary."""
import pandas as pd

from src.data.quality_summary import quality_summary
from src.utils.config import DatasetConfig


def make_cfg() -> DatasetConfig:
    return DatasetConfig(
        dataset_name="toy",
        target="churn",
        positive_label="Yes",
        negative_label="No",
        id_columns=("cid",),
    )


def toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": [f"c{i}" for i in range(6)],
            "plan": ["a", "b", "c", "a", "b", "c"],
            "charges": ["10", "20", " ", "40", "50", "60"],
            "churn": ["Yes", "No", "No", "Yes", "No", "No"],
        }
    )


def test_summary_reports_roles_and_blank_counts():
    t = quality_summary(toy(), make_cfg()).set_index("column")
    assert t.loc["churn", "role"] == "target"
    assert t.loc["cid", "role"] == "id"
    assert t.loc["plan", "role"] == "feature"
    assert t.loc["charges", "blank"] == 1
    assert t.loc["charges", "missing_or_blank_pct"] == 16.67
    assert t.loc["charges", "numeric_like_text"]
    assert not t.loc["plan", "numeric_like_text"]
    assert t.loc["plan", "unique"] == 3


def test_summary_handles_empty_frame():
    t = quality_summary(pd.DataFrame(columns=["a", "b"]), make_cfg())
    assert len(t) == 2
    assert (t["missing"] == 0).all()
    assert (t["missing_or_blank_pct"] == 0.0).all()
