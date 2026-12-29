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
    )
