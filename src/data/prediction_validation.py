"""Prediction-time validation against a FeatureSchema.

Inputs:  an uploaded DataFrame and the FeatureSchema learned at training time.
Outputs: a ValidationReport (BLOCKING / WARNING). The target column is never required.
Findings contain column names and counts only, never customer values.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data.inspect_dataset import load_csv
from src.data.schema import ColumnSpec, FeatureSchema, SchemaError, load_schema
from src.data.validation import Finding, Severity, ValidationReport
from src.utils.config import DEFAULT_THRESHOLDS

MAX_NAMES_LISTED = 10


def _finding(
    check: str,
    severity: Severity,
    detail: str,
    recommendation: str,
    column: str | None = None,
    count: int | None = None,
) -> Finding:
    return Finding(check, severity, column, detail, recommendation, count)


def _clean(series: pd.Series) -> pd.Series:
    """Strings with surrounding whitespace removed."""
    return series.astype("string").str.strip()


def _blank_mask(cleaned: pd.Series) -> pd.Series:
    """True where a value is missing or empty after trimming."""
    return (cleaned.isna() | cleaned.eq("").fillna(False)).astype(bool)


def _check_column(df: pd.DataFrame, spec: ColumnSpec, max_bad_ratio: float) -> list[Finding]:
    n = len(df)
    s = _clean(df[spec.name])
    blank = _blank_mask(s)
    n_blank = int(blank.sum())
    n_bad = 0
    n_neg = 0
    if spec.kind == "numeric":
        parsed = pd.to_numeric(s[~blank], errors="coerce")
        n_bad = int(parsed.isna().sum())
        if spec.non_negative:
            n_neg = int((parsed < 0).sum())

    out: list[Finding] = []
    share = (n_blank + n_bad) / n
    if share > max_bad_ratio:
        out.append(_finding(
            "column_mostly_unusable", Severity.BLOCKING,
            f"{share:.1%} of values are blank or unusable.",
            "Check the column mapping or the source file; predictions would be unreliable.",
            spec.name, n_blank + n_bad,
        ))
        return out
    if n_blank:
        out.append(_finding(
            "missing_values", Severity.WARNING,
            f"{n_blank} values are blank or missing.",
            "Preprocessing applies the agreed missing-value rule; prediction continues.",
            spec.name, n_blank,
        ))
    if n_bad:
        out.append(_finding(
            "invalid_numeric", Severity.WARNING,
            f"{n_bad} values cannot be read as numbers.",
            "Correct the values; preprocessing will treat them as missing.",
            spec.name, n_bad,
        ))
    if n_neg:
        out.append(_finding(
            "negative_values", Severity.BLOCKING,
            f"{n_neg} negative values in a column that must be non-negative.",
            "Correct the source data before predicting.",
            spec.name, n_neg,
        ))
    if spec.kind == "categorical":
        unseen = (~blank) & (~s.isin(list(spec.categories)))
        rows = int(unseen.sum())
        if rows:
            levels = int(s[unseen].nunique())
            out.append(_finding(
                "unseen_categories", Severity.WARNING,
                f"{rows} rows contain {levels} category value(s) not seen in training.",
                "Preprocessing ignores unseen categories; predictions for these rows are less reliable.",
                spec.name, rows,
            ))
    return out


def _check_ids(df: pd.DataFrame, schema: FeatureSchema) -> list[Finding]:
    out: list[Finding] = []
    for col in schema.id_columns:
        if col not in df.columns:
            out.append(_finding(
                "id_column_missing", Severity.WARNING,
                f"ID column '{col}' is not in the upload.",
                "Results will be keyed by row number instead of customer ID.",
                col,
            ))
            continue
        dup = int(df[col].duplicated().sum())
        if dup:
            out.append(_finding(
                "duplicate_ids", Severity.WARNING,
                f"{dup} rows repeat an ID already seen in the file.",
                "Confirm the file does not contain the same customer twice.",
                col, dup,
            ))
    return out


def validate_prediction_data(
    df: pd.DataFrame,
    schema: FeatureSchema,
    max_bad_ratio: float = DEFAULT_THRESHOLDS["max_missing_ratio"],
) -> ValidationReport:
    """Validate an upload against the training schema. Does not modify df."""
    if df.empty or df.shape[1] == 0:
        return ValidationReport([_finding(
            "empty_data", Severity.BLOCKING,
            "The upload has no rows or no columns.", "Provide a non-empty file.",
        )])
    if bool(df.columns.duplicated().any()):
        return ValidationReport([_finding(
            "duplicate_column_names", Severity.BLOCKING,
            "The upload has repeated column names.", "Rename or remove the repeated columns.",
        )])

    findings: list[Finding] = []
    present = set(df.columns)

    for spec in schema.columns:
        if spec.name not in present:
            findings.append(_finding(
                "missing_required_column", Severity.BLOCKING,
                "A column the model needs is not in the upload.",
                "Add the column with the same name used in training.",
                spec.name,
            ))

    if schema.target in present:
        findings.append(_finding(
            "target_column_present", Severity.WARNING,
            "The target column is not needed for prediction and will be ignored.",
            "No action needed.", schema.target,
        ))

    known = set(schema.feature_names) | set(schema.id_columns) | {schema.target}
    extra = [c for c in df.columns if c not in known]
    if extra:
        shown = ", ".join(map(str, extra[:MAX_NAMES_LISTED]))
        findings.append(_finding(
            "extra_columns", Severity.WARNING,
            f"{len(extra)} column(s) are not in the training schema and will be ignored: {shown}.",
            "No action needed, or remove them from the file.",
            None, len(extra),
        ))

    findings += _check_ids(df, schema)
    for spec in schema.columns:
        if spec.name in present:
            findings += _check_column(df, spec, max_bad_ratio)
    return ValidationReport(findings)


def main(argv: list[str] | None = None) -> int:
    """CLI: exit code 0 = OK to predict, 2 = blocked, 1 = could not run."""
    parser = argparse.ArgumentParser(description="Validate prediction data against the schema.")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--schema", type=Path, default=Path("models/feature_schema.json"))
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV for the findings.")
    args = parser.parse_args(argv)
    try:
        schema = load_schema(args.schema)
        df = load_csv(args.path)
    except (FileNotFoundError, SchemaError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    report = validate_prediction_data(df, schema)
    print(report.summary_text().replace("TRAINING", "PREDICTION"))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report.to_frame().to_csv(args.out, index=False)
        print(f"\nFindings written to {args.out}")
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
