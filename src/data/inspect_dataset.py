"""Read-only dataset inspection report.

Inputs:  path to a CSV file; optional candidate target column name.
Outputs: a text report on stdout. Never modifies or writes data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

MAX_LEVELS_TO_LIST = 12
ID_UNIQUE_RATIO = 0.95
NUMERIC_LIKE_RATIO = 0.9


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file, raising specific errors for bad input."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Only .csv is supported at this stage, got: {path.suffix}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("File loaded but contains no rows.")
    return df


def _stripped(series: pd.Series) -> pd.Series:
    """Return the series as strings with surrounding whitespace removed."""
    return series.astype("string").str.strip()


def text_columns(df: pd.DataFrame) -> list[str]:
    """Columns that are not numeric (strings, objects, categories)."""
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def blank_counts(df: pd.DataFrame) -> dict[str, int]:
    """Count empty or whitespace-only values in each text column."""
    out: dict[str, int] = {}
    for col in text_columns(df):
        out[col] = int(_stripped(df[col]).eq("").fillna(False).sum())
    return out


def numeric_like_columns(
    df: pd.DataFrame, min_parse_ratio: float = NUMERIC_LIKE_RATIO
) -> dict[str, dict[str, int]]:
    """Find text columns whose non-blank values mostly parse as numbers."""
    found: dict[str, dict[str, int]] = {}
    for col in text_columns(df):
        s = _stripped(df[col])
        blank = int(s.eq("").fillna(False).sum())
        non_blank = (s.notna() & s.ne("").fillna(False)).astype(bool)
        n = int(non_blank.sum())
        if n == 0:
            continue
        parsed = pd.to_numeric(s[non_blank], errors="coerce").notna()
        ratio = float(parsed.sum()) / n
        if ratio >= min_parse_ratio:
            found[col] = {
                "parseable": int(parsed.sum()),
                "unparseable": int((~parsed).sum()),
                "blank": blank,
            }
    return found


def id_candidates(df: pd.DataFrame, ratio: float = ID_UNIQUE_RATIO) -> list[str]:
    """Columns that look like identifiers: nearly all unique, or name ends in 'id'."""
    if len(df) == 0:
        return []
    out: list[str] = []
    for col in df.columns:
        unique_ratio = df[col].nunique(dropna=True) / len(df)
        name_hint = str(col).lower().replace("_", "").endswith("id")
        if unique_ratio >= ratio or name_hint:
            out.append(col)
    return out


def binary_candidates(df: pd.DataFrame) -> list[str]:
    """Columns with exactly two distinct non-null values (possible targets)."""
    return [c for c in df.columns if df[c].nunique(dropna=True) == 2]


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def report(df: pd.DataFrame, target: str | None = None) -> None:
    """Print the inspection report. Does not modify df."""
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    _section("SHAPE")
    print(f"rows={df.shape[0]}  columns={df.shape[1]}")

    _section("COLUMNS AND DTYPES")
    print(df.dtypes.astype(str).to_string())

    _section("FIRST 5 ROWS")
    print(df.head(5).to_string())

    _section("MISSING VALUES (NaN)")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if (missing > 0).any() else "none")

    _section("BLANK OR WHITESPACE-ONLY TEXT VALUES")
    blanks = {c: n for c, n in blank_counts(df).items() if n > 0}
    print("\n".join(f"{c}: {n}" for c, n in blanks.items()) if blanks else "none")

    _section("NUMERIC-LOOKING COLUMNS STORED AS TEXT")
    numeric_like = numeric_like_columns(df)
    if numeric_like:
        for col, info in numeric_like.items():
            print(f"{col}: {info}")
    else:
        print("none")

    _section("DUPLICATES")
    ids = id_candidates(df)
    print(f"fully duplicated rows: {int(df.duplicated().sum())}")
    if ids:
        rest = df.drop(columns=ids)
        print(f"duplicated rows ignoring ID-like columns {ids}: {int(rest.duplicated().sum())}")
        for col in ids:
            print(f"duplicate values in '{col}': {int(df[col].duplicated().sum())}")

    _section("UNIQUE VALUE COUNTS")
    print(df.nunique(dropna=False).to_string())

    _section(f"VALUES OF COLUMNS WITH <= {MAX_LEVELS_TO_LIST} DISTINCT VALUES")
    for col in df.columns:
        if df[col].nunique(dropna=False) <= MAX_LEVELS_TO_LIST:
            print(f"\n{col}")
            print(df[col].value_counts(dropna=False).to_string())

    _section("NUMERIC COLUMN SUMMARY")
    numeric = df.select_dtypes("number")
    print(numeric.describe().T.to_string() if not numeric.empty else "none")

    _section("LIKELY ID COLUMNS")
    print(ids if ids else "none")

    _section("BINARY COLUMNS (POSSIBLE TARGETS)")
    print(binary_candidates(df))

    if target is not None:
        _section(f"CANDIDATE TARGET DISTRIBUTION: {target}")
        if target not in df.columns:
            print(f"Column '{target}' not found.")
        else:
            counts = df[target].value_counts(dropna=False)
            pct = (counts / len(df) * 100).round(2)
            print(pd.DataFrame({"count": counts, "percent": pct}).to_string())


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Read-only dataset inspection.")
    parser.add_argument("--path", required=True, type=Path, help="Path to a CSV file.")
    parser.add_argument("--target", default=None, help="Candidate target column name.")
    args = parser.parse_args(argv)
    try:
        df = load_csv(args.path)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    report(df, args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
