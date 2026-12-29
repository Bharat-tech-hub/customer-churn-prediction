"""Feature schema: the raw input columns a model expects, learned from training data.

Inputs:  a training DataFrame and a DatasetConfig.
Outputs: a FeatureSchema, saved as JSON (column names, kinds and known category levels
only; no customer rows are stored).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.inspect_dataset import load_csv, numeric_like_columns
from src.utils.config import ConfigError, DatasetConfig, load_config

SCHEMA_VERSION = 1
VALID_KINDS = ("numeric", "categorical")


class SchemaError(ValueError):
    """Raised when a schema cannot be built, saved or loaded."""


@dataclass(frozen=True)
class ColumnSpec:
    """One raw input column."""

    name: str
    kind: str
    categories: tuple[str, ...] = ()
    non_negative: bool = False


@dataclass(frozen=True)
class FeatureSchema:
    """Raw input columns expected at prediction time. The target is never part of it."""

    target: str
    id_columns: tuple[str, ...]
    columns: tuple[ColumnSpec, ...]
    version: int = SCHEMA_VERSION

    @property
    def feature_names(self) -> list[str]:
        """Names of the required feature columns, in training order."""
        return [c.name for c in self.columns]


def _clean_text(series: pd.Series) -> pd.Series:
    """Strings with surrounding whitespace removed."""
    return series.astype("string").str.strip()


def build_schema(df: pd.DataFrame, cfg: DatasetConfig) -> FeatureSchema:
    """Learn the feature schema from training data."""
    if cfg.target not in df.columns:
        raise SchemaError(f"Target column '{cfg.target}' is not in the training data.")
    numeric_text = set(numeric_like_columns(df))
    specs: list[ColumnSpec] = []
    for col in df.columns:
        if col == cfg.target or col in cfg.id_columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) or col in numeric_text:
            specs.append(ColumnSpec(col, "numeric", (), col in cfg.non_negative_columns))
        else:
            values = _clean_text(df[col]).dropna().unique().tolist()
            levels = sorted({str(v) for v in values if str(v) != ""})
            specs.append(ColumnSpec(col, "categorical", tuple(levels), False))
    if not specs:
        raise SchemaError("No feature columns found after removing the target and ID columns.")
    return FeatureSchema(cfg.target, tuple(cfg.id_columns), tuple(specs))


def schema_to_dict(schema: FeatureSchema) -> dict:
    """JSON-serialisable form of a schema."""
    return {
        "version": schema.version,
        "target": schema.target,
        "id_columns": list(schema.id_columns),
        "columns": [
            {
                "name": c.name,
                "kind": c.kind,
                "categories": list(c.categories),
                "non_negative": c.non_negative,
            }
            for c in schema.columns
        ],
    }


def schema_from_dict(data: dict) -> FeatureSchema:
    """Rebuild a schema from its dict form, with specific errors."""
    if not isinstance(data, dict):
        raise SchemaError("Schema must be a JSON object.")
    if data.get("version") != SCHEMA_VERSION:
        raise SchemaError(f"Unsupported schema version: {data.get('version')!r}")
    try:
        columns: list[ColumnSpec] = []
        for c in data["columns"]:
            kind = c["kind"]
            if kind not in VALID_KINDS:
                raise SchemaError(f"Unknown column kind: {kind!r}")
            columns.append(ColumnSpec(
                str(c["name"]),
                kind,
                tuple(str(x) for x in c.get("categories", [])),
                bool(c.get("non_negative", False)),
            ))
        return FeatureSchema(
            str(data["target"]),
            tuple(str(x) for x in data.get("id_columns", [])),
            tuple(columns),
            SCHEMA_VERSION,
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise SchemaError(f"Malformed schema: {exc}") from exc


def save_schema(schema: FeatureSchema, path: str | Path) -> None:
    """Write the schema as JSON, creating the folder if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(schema_to_dict(schema), indent=2), encoding="utf-8")


def load_schema(path: str | Path) -> FeatureSchema:
    """Load a schema JSON file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Schema file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Schema is not valid JSON: {exc}") from exc
    return schema_from_dict(data)


def main(argv: list[str] | None = None) -> int:
    """CLI: build a schema from a training CSV and save it."""
    parser = argparse.ArgumentParser(description="Build and save the feature schema.")
    parser.add_argument("--path", required=True, type=Path, help="Training CSV.")
    parser.add_argument("--config", type=Path, default=Path("config/dataset_config.json"))
    parser.add_argument("--out", type=Path, default=Path("models/feature_schema.json"))
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        df = load_csv(args.path)
        schema = build_schema(df, cfg)
        save_schema(schema, args.out)
    except (FileNotFoundError, ConfigError, SchemaError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    numeric = [c.name for c in schema.columns if c.kind == "numeric"]
    categorical = [c for c in schema.columns if c.kind == "categorical"]
    print(f"Schema saved to {args.out}")
    print(f"target={schema.target}  id_columns={list(schema.id_columns)}")
    print(f"features={len(schema.columns)}  numeric={len(numeric)}  categorical={len(categorical)}")
    print(f"numeric columns: {numeric}")
    for c in categorical:
        print(f"  {c.name}: {len(c.categories)} levels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
