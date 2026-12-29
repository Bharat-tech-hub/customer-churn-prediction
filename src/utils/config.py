"""Dataset configuration loading. Config lives in a JSON file, separate from logic.

Inputs:  path to a JSON config file.
Outputs: an immutable DatasetConfig.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_THRESHOLDS: dict[str, float] = {
    "id_unique_ratio": 0.95,
    "max_missing_ratio": 0.5,
    "max_cardinality": 50,
    "imbalance_warn_below": 0.30,
    "min_minority_count": 50,
    "leakage_max_levels": 20,
    "leakage_min_level_size": 5,
}
REQUIRED_KEYS = ("target", "positive_label", "negative_label")


class ConfigError(ValueError):
    """Raised when the config file is missing keys or malformed."""


@dataclass(frozen=True)
class BlankFillRule:
    """Fixed rule: blank values in `column` become `value`.

    If when_column is set, the rule applies only to rows where that column equals
    when_equals. Blanks that do not match stay missing and are imputed later.
    """

    column: str
    value: float
    when_column: str | None = None
    when_equals: float | None = None


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-specific rules. Column names here are data, not code."""

    dataset_name: str
    target: str
    positive_label: str
    negative_label: str
    id_columns: tuple[str, ...] = ()
    non_negative_columns: tuple[str, ...] = ()
    leakage_suspects: tuple[str, ...] = ()
    thresholds: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    blank_fill_rules: tuple[BlankFillRule, ...] = ()


def _parse_rules(raw_rules: object) -> tuple[BlankFillRule, ...]:
    """Parse the blank_fill_rules list with specific errors."""
    if not isinstance(raw_rules, list):
        raise ConfigError("blank_fill_rules must be a list.")
    rules: list[BlankFillRule] = []
    for entry in raw_rules:
        if not isinstance(entry, dict) or "column" not in entry or "value" not in entry:
            raise ConfigError(
                "Invalid blank_fill_rules entry: each rule needs 'column' and 'value'."
            )
        when_column = entry.get("when_column")
        when_equals = entry.get("when_equals")
        if (when_column is None) != (when_equals is None):
            raise ConfigError("when_column and when_equals must be given together.")
        try:
            value = float(entry["value"])
            equals = None if when_equals is None else float(when_equals)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid blank_fill_rules entry: {exc}") from exc
        rules.append(BlankFillRule(
            str(entry["column"]),
            value,
            None if when_column is None else str(when_column),
            equals,
        ))
    return tuple(rules)


def load_config(path: str | Path) -> DatasetConfig:
    """Load and validate a dataset config JSON file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Config is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a JSON object.")
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ConfigError(f"Config is missing required key(s): {missing}")

    overrides = raw.get("thresholds", {})
    unknown = set(overrides) - set(DEFAULT_THRESHOLDS)
    if unknown:
        raise ConfigError(f"Unknown threshold name(s): {sorted(unknown)}")
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(overrides)

    return DatasetConfig(
        dataset_name=str(raw.get("dataset_name", "unnamed")),
        target=str(raw["target"]),
        positive_label=str(raw["positive_label"]),
        negative_label=str(raw["negative_label"]),
        id_columns=tuple(raw.get("id_columns", [])),
        non_negative_columns=tuple(raw.get("non_negative_columns", [])),
        leakage_suspects=tuple(raw.get("leakage_suspects", [])),
        thresholds=thresholds,
        blank_fill_rules=_parse_rules(raw.get("blank_fill_rules", [])),
    )
