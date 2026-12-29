"""Tests for src.utils.config."""
import json

import pytest

from src.utils.config import DEFAULT_THRESHOLDS, ConfigError, load_config

BASE = {"target": "Churn", "positive_label": "Yes", "negative_label": "No"}


def write(tmp_path, obj, encoding="utf-8"):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(obj), encoding=encoding)
    return p


def test_load_valid_config(tmp_path):
    cfg = load_config(write(tmp_path, {**BASE, "id_columns": ["customerID"]}))
    assert cfg.target == "Churn"
    assert cfg.id_columns == ("customerID",)
    assert cfg.dataset_name == "unnamed"


def test_thresholds_merge_with_defaults(tmp_path):
    cfg = load_config(write(tmp_path, {**BASE, "thresholds": {"max_cardinality": 10}}))
    assert cfg.thresholds["max_cardinality"] == 10
    assert cfg.thresholds["id_unique_ratio"] == DEFAULT_THRESHOLDS["id_unique_ratio"]


def test_missing_required_key_raises(tmp_path):
    with pytest.raises(ConfigError, match="target"):
        load_config(write(tmp_path, {"positive_label": "Yes", "negative_label": "No"}))


def test_invalid_json_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.json")


def test_utf8_bom_is_tolerated(tmp_path):
    cfg = load_config(write(tmp_path, BASE, encoding="utf-8-sig"))
    assert cfg.positive_label == "Yes"


def test_unknown_threshold_raises(tmp_path):
    with pytest.raises(ConfigError, match="Unknown threshold"):
        load_config(write(tmp_path, {**BASE, "thresholds": {"made_up": 1}}))


def test_blank_fill_rules_are_parsed(tmp_path):
    rule = {"column": "c", "value": 0, "when_column": "m", "when_equals": 0}
    cfg = load_config(write(tmp_path, {**BASE, "blank_fill_rules": [rule]}))
    r = cfg.blank_fill_rules[0]
    assert (r.column, r.value, r.when_column, r.when_equals) == ("c", 0.0, "m", 0.0)


def test_blank_fill_rule_without_condition(tmp_path):
    cfg = load_config(write(tmp_path, {**BASE, "blank_fill_rules": [{"column": "c", "value": 1.5}]}))
    assert cfg.blank_fill_rules[0].when_column is None
    assert cfg.blank_fill_rules[0].value == 1.5


def test_blank_fill_rule_missing_value_raises(tmp_path):
    with pytest.raises(ConfigError, match="blank_fill_rules"):
        load_config(write(tmp_path, {**BASE, "blank_fill_rules": [{"column": "c"}]}))


def test_blank_fill_rule_half_condition_raises(tmp_path):
    rule = {"column": "c", "value": 0, "when_column": "m"}
    with pytest.raises(ConfigError, match="together"):
        load_config(write(tmp_path, {**BASE, "blank_fill_rules": [rule]}))
