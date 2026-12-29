"""Tests for src.data.schema on a hand-built 6-row dataset."""
import json

import pandas as pd
import pytest

from src.data.schema import SchemaError, build_schema, load_schema, save_schema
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


def toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cid": [f"c{i}" for i in range(6)],
            "plan": ["a", "b", "c", "a", "b", "c"],
            "usage": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "charges": ["10", "20", " ", "40", "50", "60"],
            "churn": ["Yes", "No", "No", "Yes", "No", "No"],
        }
    )


def test_build_schema_kinds_and_exclusions():
    schema = build_schema(toy(), make_cfg())
    kinds = {c.name: c.kind for c in schema.columns}
    assert kinds == {"plan": "categorical", "usage": "numeric", "charges": "numeric"}
    assert schema.target == "churn"
    assert schema.id_columns == ("cid",)
    assert schema.feature_names == ["plan", "usage", "charges"]


def test_non_negative_flag_comes_from_config():
    flags = {c.name: c.non_negative for c in build_schema(toy(), make_cfg()).columns}
    assert flags == {"plan": False, "usage": True, "charges": False}


def test_categories_are_stripped_and_exclude_blanks():
    df = toy()
    df["plan"] = [" a", "b", "", "a", "b", "c"]
    spec = {c.name: c for c in build_schema(df, make_cfg()).columns}["plan"]
    assert spec.categories == ("a", "b", "c")


def test_schema_json_roundtrip(tmp_path):
    schema = build_schema(toy(), make_cfg())
    path = tmp_path / "sub" / "schema.json"
    save_schema(schema, path)
    assert load_schema(path) == schema


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_schema(tmp_path / "nope.json")


def test_load_invalid_json_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(SchemaError):
        load_schema(p)


def test_load_unknown_kind_raises(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(
        json.dumps({
            "version": 1, "target": "t", "id_columns": [],
            "columns": [{"name": "x", "kind": "weird"}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="kind"):
        load_schema(p)


def test_build_schema_requires_target():
    with pytest.raises(SchemaError, match="Target"):
        build_schema(toy().drop(columns="churn"), make_cfg())


def test_build_schema_requires_features():
    with pytest.raises(SchemaError, match="feature"):
        build_schema(toy()[["cid", "churn"]], make_cfg())
