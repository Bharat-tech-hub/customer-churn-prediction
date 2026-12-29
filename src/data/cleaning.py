"""Deterministic cleaning: fixed rules only, nothing learned from data.

Inputs:  a raw DataFrame, a DatasetConfig and a FeatureSchema.
Outputs: cleaned features, a 0/1 target and the ID columns. Raw data is never modified.
Logs counts only, never customer values.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data.inspect_dataset import load_csv
from src.data.schema import FeatureSchema, SchemaError, load_schema
from src.data.validation import DataValidationError, assert_trainable, validate_training_data
from src.utils.config import BlankFillRule, ConfigError, DatasetConfig, load_config

logger = logging.getLogger(__name__)


class CleaningError(ValueError):
    """Raised when data cannot be cleaned or prepared."""


def _to_float(series: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (float values, blank mask, count of unparseable non-blank values)."""
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype("float64").to_numpy().copy()
        return values, np.isnan(values), 0
    text = series.astype("string").str.strip()
    blank = (text.isna() | text.eq("").fillna(False)).to_numpy(dtype=bool)
    raw = text.astype(object).where(~blank, np.nan)
    values = pd.to_numeric(raw, errors="coerce").to_numpy(dtype="float64").copy()
    invalid = int((np.isnan(values) & ~blank).sum())
    return values, blank, invalid


def clean_frame(
    df: pd.DataFrame,
    numeric_columns: tuple[str, ...],
    categorical_columns: tuple[str, ...] = (),
    rules: tuple[BlankFillRule, ...] = (),
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Apply the fixed cleaning rules to a copy of df. Returns (cleaned, counts log)."""
    needed = [*numeric_columns, *categorical_columns]
    needed += [r.when_column for r in rules if r.when_column is not None]
    missing = sorted({c for c in needed if c not in df.columns})
    if missing:
        raise CleaningError(f"Columns not found in the data: {missing}")

    out = df.copy()
    log: dict[str, dict[str, int]] = {
        "blank_filled": {},
        "blank_left_missing": {},
        "invalid_to_nan": {},
        "blank_categorical_to_nan": {},
    }

    def record(key: str, col: str, n: int) -> None:
        if n:
            log[key][col] = int(n)

    for col in numeric_columns:
        values, blank, invalid = _to_float(df[col])
        filled = np.zeros(len(df), dtype=bool)
        for rule in rules:
            if rule.column != col:
                continue
            mask = blank.copy()
            if rule.when_column is not None:
                cond, _, _ = _to_float(df[rule.when_column])
                mask &= cond == rule.when_equals
            values[mask] = rule.value
            filled |= mask
        out[col] = values
        record("blank_filled", col, int(filled.sum()))
        record("blank_left_missing", col, int((blank & ~filled).sum()))
        record("invalid_to_nan", col, invalid)

    for col in categorical_columns:
        text = df[col].astype("string").str.strip()
        blank = (text.isna() | text.eq("").fillna(False)).to_numpy(dtype=bool)
        values = text.astype(object).to_numpy(dtype=object).copy()
        values[blank] = np.nan
        out[col] = values
        record("blank_categorical_to_nan", col, int(blank.sum()))

    return out, log


class DataCleaner(TransformerMixin, BaseEstimator):
    """Stateless scikit-learn transformer wrapping clean_frame (fit learns nothing)."""

    def __init__(self, numeric_columns=(), categorical_columns=(), blank_fill_rules=()):
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.blank_fill_rules = blank_fill_rules

    def fit(self, X: pd.DataFrame, y=None) -> "DataCleaner":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise CleaningError("DataCleaner expects a pandas DataFrame.")
        cleaned, log = clean_frame(
            X,
            tuple(self.numeric_columns),
            tuple(self.categorical_columns),
            tuple(self.blank_fill_rules),
        )
        logger.info("cleaning counts: %s", {k: v for k, v in log.items() if v})
        return cleaned


def select_features(df: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """Select the schema's feature columns in training order. The target is not needed."""
    missing = [c for c in schema.feature_names if c not in df.columns]
    if missing:
        raise CleaningError(f"Required feature column(s) missing: {missing}")
    return df[schema.feature_names].copy()


def prepare_training_xy(
    df: pd.DataFrame, cfg: DatasetConfig, schema: FeatureSchema
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Split raw training data into features X, a 0/1 target y, and the ID columns."""
    if cfg.target not in df.columns:
        raise CleaningError(f"Target column '{cfg.target}' not found in the data.")
    text = df[cfg.target].astype("string").str.strip()
    n_missing = int(text.isna().sum())
    if n_missing:
        raise CleaningError(f"Target has {n_missing} missing value(s).")
    allowed = [cfg.positive_label, cfg.negative_label]
    bad = ~text.isin(allowed)
    if bool(bad.any()):
        shown = sorted(set(text[bad]))[:5]
        raise CleaningError(
            f"Target has {int(bad.sum())} unexpected value(s) outside {allowed}: {shown}"
        )
    y = text.eq(cfg.positive_label).astype("int64")
    y.name = cfg.target
    ids = df[[c for c in cfg.id_columns if c in df.columns]].copy()
    return select_features(df, schema), y, ids


def main(argv: list[str] | None = None) -> int:
    """CLI: validate, clean, and write data/processed/cleaned.csv. Exit 0 ok, 2 blocked, 1 error."""
    parser = argparse.ArgumentParser(description="Apply the fixed cleaning rules.")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/dataset_config.json"))
    parser.add_argument("--schema", type=Path, default=Path("models/feature_schema.json"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/cleaned.csv"))
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        schema = load_schema(args.schema)
        df = load_csv(args.path)
        assert_trainable(validate_training_data(df, cfg))
        X, y, ids = prepare_training_xy(df, cfg, schema)
        numeric = tuple(c.name for c in schema.columns if c.kind == "numeric")
        categorical = tuple(c.name for c in schema.columns if c.kind == "categorical")
        cleaned, log = clean_frame(X, numeric, categorical, cfg.blank_fill_rules)
    except DataValidationError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ConfigError, SchemaError, CleaningError, ValueError,
            pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    result = pd.concat([ids, cleaned, y], axis=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"Cleaned file written to {args.out}")
    print(f"rows={len(result)}  columns={result.shape[1]}  features={cleaned.shape[1]}")
    print("cleaning log (counts only):")
    for key, counts in log.items():
        print(f"  {key}: {counts if counts else 'none'}")
    print(f"target counts (0=No, 1=Yes): {y.value_counts().sort_index().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
