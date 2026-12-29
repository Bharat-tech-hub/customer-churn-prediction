"""Per-column data-quality summary table.

Inputs:  a DataFrame and a DatasetConfig.
Outputs: a DataFrame with one row per column (role, dtype, missing, blank, unique).
Contains counts only, never customer values.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data.inspect_dataset import blank_counts, load_csv, numeric_like_columns
from src.utils.config import ConfigError, DatasetConfig, load_config

COLUMNS = [
    "column", "role", "dtype", "numeric_like_text",
    "missing", "blank", "missing_or_blank_pct", "unique",
]


def quality_summary(df: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    """Build the per-column summary."""
    numeric_text = set(numeric_like_columns(df))
    blanks = blank_counts(df)
    n = len(df)
    rows = []
    for col in df.columns:
        if col == cfg.target:
            role = "target"
        elif col in cfg.id_columns:
            role = "id"
        else:
            role = "feature"
        missing = int(df[col].isna().sum())
        blank = int(blanks.get(col, 0))
        pct = round(100 * (missing + blank) / n, 2) if n else 0.0
        rows.append({
            "column": col,
            "role": role,
            "dtype": str(df[col].dtype),
            "numeric_like_text": col in numeric_text,
            "missing": missing,
            "blank": blank,
            "missing_or_blank_pct": pct,
            "unique": int(df[col].nunique(dropna=True)),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Per-column data-quality summary.")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/dataset_config.json"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        df = load_csv(args.path)
    except (FileNotFoundError, ConfigError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    table = quality_summary(df, cfg)
    print(table.to_string(index=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"\nSummary written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
