"""Descriptive EDA helpers: observed churn by segment.

Inputs:  a DataFrame with a 0/1 target column (see build_eda_frame for raw data).
Outputs: small summary tables of counts and rates, never customer-level rows.
Everything is observed and descriptive: it shows associations in this dataset,
not causes, and not predictions.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cleaning import CleaningError, clean_frame, prepare_training_xy
from src.data.inspect_dataset import load_csv
from src.data.schema import FeatureSchema, SchemaError, load_schema
from src.utils.config import ConfigError, DatasetConfig, load_config

Z_95 = 1.96
DEFAULT_MIN_COUNT = 30
MISSING_LABEL = "(missing)"
OUTSIDE_LABEL = "(outside bins)"
TABLE_COLUMNS = [
    "level", "customers", "churned", "churn_rate_pct",
    "share_of_customers_pct", "ci95_low_pct", "ci95_high_pct", "small_group",
]


class EdaError(ValueError):
    """Raised when an EDA request is invalid."""


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n, as fractions between 0 and 1."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _validate(df: pd.DataFrame, columns: list[str], target: str) -> None:
    """Check that columns exist, the data is not empty, and the target is 0/1."""
    missing = [c for c in [*columns, target] if c not in df.columns]
    if missing:
        raise EdaError(f"Column(s) not found: {missing}")
    if df.empty:
        raise EdaError("The data has no rows.")
    if not bool(df[target].isin([0, 1]).all()):
        raise EdaError("Target must contain only 0/1 values (no missing values).")


def overall_churn(df: pd.DataFrame, target: str) -> dict[str, float]:
    """Customers, churned count and observed churn rate (percent)."""
    _validate(df, [], target)
    n = len(df)
    k = int(df[target].sum())
    return {"customers": n, "churned": k, "churn_rate_pct": round(100 * k / n, 2)}


def _rate_table(label: pd.Series, y: pd.Series, min_count: int, total: int) -> pd.DataFrame:
    """Customers, churned, rate, share and 95% interval for each level of label."""
    grouped = y.groupby(label)
    sizes = grouped.size()
    churned = grouped.sum()
    rows = []
    for level in sizes.index:
        n = int(sizes[level])
        k = int(churned[level])
        lo, hi = wilson_interval(k, n)
        rows.append({
            "level": level,
            "customers": n,
            "churned": k,
            "churn_rate_pct": round(100 * k / n, 2),
            "share_of_customers_pct": round(100 * n / total, 2),
            "ci95_low_pct": round(100 * lo, 2),
            "ci95_high_pct": round(100 * hi, 2),
            "small_group": n < min_count,
        })
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def churn_rate_by_category(
    df: pd.DataFrame, column: str, target: str, min_count: int = DEFAULT_MIN_COUNT
) -> pd.DataFrame:
    """Observed churn by level of one column, highest churn rate first."""
    _validate(df, [column], target)
    y = df[target].astype("int64")
    label = df[column].astype("string").fillna(MISSING_LABEL).astype(object)
    table = _rate_table(label, y, min_count, len(df))
    return table.sort_values(
        ["churn_rate_pct", "level"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)


def _auto_labels(edges: list[float]) -> list[str]:
    """Readable labels for right-inclusive bins; the first bin includes its lower edge."""
    labels = []
    for i in range(len(edges) - 1):
        lo, hi = f"{edges[i]:g}", f"{edges[i + 1]:g}"
        labels.append(f"[{lo}, {hi}]" if i == 0 else f"({lo}, {hi}]")
    return labels


def churn_rate_by_bins(
    df: pd.DataFrame,
    column: str,
    target: str,
    edges: list[float],
    labels: list[str] | None = None,
    min_count: int = DEFAULT_MIN_COUNT,
) -> pd.DataFrame:
    """Observed churn by numeric bins, in bin order. Empty bins are not listed."""
    _validate(df, [column], target)
    edges = list(edges)
    if len(edges) < 2 or edges != sorted(set(edges)):
        raise EdaError("Bin edges must be strictly increasing, with at least two values.")
    if labels is None:
        labels = _auto_labels(edges)
    elif len(labels) != len(edges) - 1:
        raise EdaError("Number of labels must be one less than the number of edges.")
    x = pd.to_numeric(df[column], errors="coerce")
    cats = pd.cut(x, bins=edges, labels=list(labels), include_lowest=True, right=True)
    label = cats.astype("string")
    label = label.mask(x.isna(), MISSING_LABEL)
    label = label.mask(cats.isna() & x.notna(), OUTSIDE_LABEL).astype(object)
    y = df[target].astype("int64")
    table = _rate_table(label, y, min_count, len(df))
    order = {name: i for i, name in enumerate([*labels, MISSING_LABEL, OUTSIDE_LABEL])}
    table["_order"] = table["level"].map(order)
    return table.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def churn_rate_by_columns(
    df: pd.DataFrame, columns: list[str], target: str, min_count: int = DEFAULT_MIN_COUNT
) -> pd.DataFrame:
    """All segments of several columns in one table, highest churn rate first."""
    if not columns:
        raise EdaError("No columns given.")
    frames = []
    for col in columns:
        table = churn_rate_by_category(df, col, target, min_count)
        table.insert(0, "variable", col)
        frames.append(table)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(
        ["churn_rate_pct", "variable", "level"], ascending=[False, True, True], kind="stable"
    ).reset_index(drop=True)


def numeric_summary_by_target(df: pd.DataFrame, columns: list[str], target: str) -> pd.DataFrame:
    """Mean and median of numeric columns, split by stayed (0) and churned (1)."""
    _validate(df, columns, target)
    stayed = df[target] == 0
    churned = df[target] == 1
    rows = []
    for col in columns:
        x = pd.to_numeric(df[col], errors="coerce")
        rows.append({
            "column": col,
            "mean_stayed": round(float(x[stayed].mean()), 4),
            "mean_churned": round(float(x[churned].mean()), 4),
            "median_stayed": round(float(x[stayed].median()), 4),
            "median_churned": round(float(x[churned].median()), 4),
        })
    return pd.DataFrame(
        rows,
        columns=["column", "mean_stayed", "mean_churned", "median_stayed", "median_churned"],
    )


def quantile_edges(x: pd.Series, n_bins: int = 4) -> list[float]:
    """Bin edges at quantiles (quartiles by default), with duplicate edges removed."""
    values = pd.to_numeric(x, errors="coerce").dropna()
    if values.empty:
        raise EdaError("No numeric values to bin.")
    qs = np.quantile(values.to_numpy(dtype=float), np.linspace(0, 1, n_bins + 1))
    edges = np.unique(qs)
    if len(edges) < 2:
        raise EdaError("The column has a single distinct value, so bins cannot be made.")
    return [float(e) for e in edges]


def build_eda_frame(raw: pd.DataFrame, cfg: DatasetConfig, schema: FeatureSchema) -> pd.DataFrame:
    """Cleaned features (the same cleaning the model uses) plus the 0/1 target column."""
    X, y, _ids = prepare_training_xy(raw, cfg, schema)
    numeric = tuple(c.name for c in schema.columns if c.kind == "numeric")
    categorical = tuple(c.name for c in schema.columns if c.kind == "categorical")
    cleaned, _log = clean_frame(X, numeric, categorical, cfg.blank_fill_rules)
    out = cleaned.copy()
    out[cfg.target] = y
    return out


def main(argv: list[str] | None = None) -> int:
    """Terminal EDA report. Exit 0 ok, 1 error."""
    parser = argparse.ArgumentParser(description="Descriptive EDA report (observed churn).")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/dataset_config.json"))
    parser.add_argument("--schema", type=Path, default=Path("models/feature_schema.json"))
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        schema = load_schema(args.schema)
        frame = build_eda_frame(load_csv(args.path), cfg, schema)
        target = cfg.target
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", None)

        ov = overall_churn(frame, target)
        print("EDA REPORT (descriptive only: observed churn in this dataset; no model, no causes)")
        print(f"customers={ov['customers']}  churned={ov['churned']}  "
              f"observed churn rate={ov['churn_rate_pct']}%")

        num_cols = [c.name for c in schema.columns
                    if c.kind == "numeric" and frame[c.name].nunique(dropna=True) > 2]
        cat_cols = [c.name for c in schema.columns if c.name not in num_cols]

        print("\nNUMERIC COLUMNS: mean and median by outcome")
        print(numeric_summary_by_target(frame, num_cols, target).to_string(index=False))
        for col in num_cols:
            print(f"\nChurn by quartile bin: {col}")
            table = churn_rate_by_bins(frame, col, target, quantile_edges(frame[col]),
                                       min_count=args.min_count)
            print(table.to_string(index=False))

        seg = churn_rate_by_columns(frame, cat_cols, target, args.min_count)
        eligible = seg[~seg["small_group"]]
        show = ["variable", "level", "customers", "churn_rate_pct", "ci95_low_pct", "ci95_high_pct"]
        print(f"\nSEGMENTS WITH THE HIGHEST observed churn "
              f"(groups of at least {args.min_count} customers)")
        print(eligible.head(args.top)[show].to_string(index=False))
        print("\nSEGMENTS WITH THE LOWEST observed churn")
        print(eligible.tail(args.top).iloc[::-1][show].to_string(index=False))
        print(f"\nsmall groups (under {args.min_count} customers) excluded above: "
              f"{int(seg['small_group'].sum())}")
        print("Note: associations in one snapshot, not causes. With many segments, some will "
              "look extreme by chance; use the intervals.")
    except (FileNotFoundError, ConfigError, SchemaError, CleaningError, EdaError, ValueError,
            pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
