"""Training-data validation: splits findings into BLOCKING errors and WARNINGS.

Inputs:  a DataFrame and a DatasetConfig.
Outputs: a ValidationReport. assert_trainable() raises if anything is blocking.
Findings contain column names and counts only, never customer values.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pandas as pd

from src.data.inspect_dataset import (
    blank_counts,
    id_candidates,
    load_csv,
    numeric_like_columns,
    text_columns,
)
from src.utils.config import ConfigError, DatasetConfig, load_config

logger = logging.getLogger(__name__)


class Severity(str, Enum):
    """Finding severity."""

    BLOCKING = "BLOCKING"
    WARNING = "WARNING"


class DataValidationError(RuntimeError):
    """Raised when training is attempted with blocking findings."""


@dataclass(frozen=True)
class Finding:
    """One validation finding with a recommended handling."""

    check: str
    severity: Severity
    column: str | None
    detail: str
    recommendation: str
    count: int | None = None


@dataclass
class ValidationReport:
    """All findings from one validation run."""

    findings: list[Finding] = field(default_factory=list)

    @property
    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.BLOCKING]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARNING]

    @property
    def passed(self) -> bool:
        """True when there are no blocking findings."""
        return not self.blocking

    def to_frame(self) -> pd.DataFrame:
        """Findings as a table."""
        cols = ["severity", "check", "column", "count", "detail", "recommendation"]
        rows = [
            {
                "severity": f.severity.value,
                "check": f.check,
                "column": f.column,
                "count": f.count,
                "detail": f.detail,
                "recommendation": f.recommendation,
            }
            for f in self.findings
        ]
        return pd.DataFrame(rows, columns=cols)

    def summary_text(self) -> str:
        """Human-readable summary, blocking findings first."""
        verdict = "TRAINING ALLOWED" if self.passed else "TRAINING BLOCKED"
        lines = [
            f"VALIDATION SUMMARY: BLOCKING={len(self.blocking)}  "
            f"WARNING={len(self.warnings)}  ->  {verdict}"
        ]
        for f in self.blocking + self.warnings:
            where = f" [{f.column}]" if f.column else ""
            cnt = f" (n={f.count})" if f.count is not None else ""
            lines.append(
                f"\n[{f.severity.value}] {f.check}{where}{cnt}\n"
                f"  Finding:  {f.detail}\n  Handling: {f.recommendation}"
            )
        return "\n".join(lines)


def assert_trainable(report: ValidationReport) -> None:
    """Training gate: raise if any blocking finding exists."""
    if not report.passed:
        names = ", ".join(sorted({f.check for f in report.blocking}))
        raise DataValidationError(
            f"Training blocked by {len(report.blocking)} blocking finding(s): {names}"
        )


def _f(
    check: str,
    severity: Severity,
    detail: str,
    recommendation: str,
    column: str | None = None,
    count: int | None = None,
) -> Finding:
    return Finding(check, severity, column, detail, recommendation, count)


def _feature_columns(df: pd.DataFrame, cfg: DatasetConfig) -> list[str]:
    """Columns that are neither the target nor configured identifiers."""
    return [c for c in df.columns if c != cfg.target and c not in cfg.id_columns]


def _check_target(df: pd.DataFrame, cfg: DatasetConfig) -> list[Finding]:
    t = cfg.thresholds
    out: list[Finding] = []
    s = df[cfg.target]

    n_missing = int(s.isna().sum())
    if n_missing:
        out.append(_f(
            "target_missing_values", Severity.BLOCKING,
            f"{n_missing} rows have no target value.",
            "Remove or label these rows before training; never impute the target.",
            cfg.target, n_missing,
        ))

    raw = s.dropna().astype("string")
    labels = raw.str.strip()
    if bool((raw != labels).any()):
        out.append(_f(
            "target_label_whitespace", Severity.WARNING,
            "Some target labels have leading or trailing spaces.",
            "Strip whitespace from the target before mapping labels to 0/1.",
            cfg.target, int((raw != labels).sum()),
        ))

    expected = {cfg.positive_label, cfg.negative_label}
    bad = ~labels.isin(expected)
    if bool(bad.any()):
        out.append(_f(
            "target_unexpected_labels", Severity.BLOCKING,
            f"Target has values outside {sorted(expected)}: {sorted(set(labels[bad]))[:10]}.",
            "Map them to the two agreed labels or drop those rows, and log the decision.",
            cfg.target, int(bad.sum()),
        ))

    valid = labels[~bad]
    if len(valid) == 0:
        return out
    counts = valid.value_counts()
    if len(counts) < 2:
        out.append(_f(
            "single_class_target", Severity.BLOCKING,
            "Only one target class is present, so a classifier cannot be trained.",
            "Obtain data that contains both classes.", cfg.target,
        ))
        return out

    minority = int(counts.min())
    share = minority / len(valid)
    if minority < t["min_minority_count"]:
        out.append(_f(
            "too_few_minority_rows", Severity.BLOCKING,
            f"The smaller class has only {minority} rows (minimum {int(t['min_minority_count'])}).",
            "Collect more data or lower the threshold in the config with a stated reason.",
            cfg.target, minority,
        ))
    elif share < t["imbalance_warn_below"]:
        out.append(_f(
            "class_imbalance", Severity.WARNING,
            f"The smaller class is {share:.2%} of labelled rows.",
            "Use a stratified split, class weights on training only, and judge on PR-AUC and recall, not accuracy.",
            cfg.target, minority,
        ))
    return out


def _check_columns(df: pd.DataFrame, cfg: DatasetConfig) -> list[Finding]:
    t = cfg.thresholds
    out: list[Finding] = []
    n = len(df)
    features = _feature_columns(df, cfg)

    for c in cfg.id_columns:
        if c not in df.columns:
            out.append(_f(
                "configured_id_missing", Severity.WARNING,
                f"Configured ID column '{c}' is not in the data.",
                "Check config\\dataset_config.json.", c,
            ))

    likely = [
        c for c in id_candidates(df, t["id_unique_ratio"])
        if c not in cfg.id_columns and c != cfg.target
    ]
    for c in likely:
        out.append(_f(
            "likely_identifier", Severity.WARNING,
            f"'{c}' looks like an identifier (nearly all values unique, or the name ends in 'id').",
            "Add it to id_columns in the config if it is an ID; otherwise confirm it is a real feature.",
            c, int(df[c].nunique(dropna=True)),
        ))
    likely_set = set(likely)

    missing = df[features].isna().sum()
    for c, k in missing.items():
        k = int(k)
        if k == 0:
            continue
        if k / n > t["max_missing_ratio"]:
            out.append(_f(
                "excessive_missing", Severity.BLOCKING,
                f"{k / n:.1%} of values are missing.",
                "Drop the column or obtain the data; do not impute this much.", c, k,
            ))
        else:
            out.append(_f(
                "missing_values", Severity.WARNING,
                f"{k} values are missing ({k / n:.2%}).",
                "Impute inside the training pipeline (train split only) or apply an agreed fixed rule.",
                c, k,
            ))

    blanks = blank_counts(df)
    for c in features:
        if blanks.get(c, 0) > 0:
            out.append(_f(
                "blank_values", Severity.WARNING,
                f"{blanks[c]} values are empty or whitespace-only text.",
                "Decide whether blank means missing or a real value, apply one logged rule.",
                c, blanks[c],
            ))

    for c, info in numeric_like_columns(df).items():
        if c in features:
            out.append(_f(
                "numeric_stored_as_text", Severity.WARNING,
                f"Stored as text: {info['parseable']} values parse as numbers, "
                f"{info['unparseable']} do not, {info['blank']} are blank.",
                "Convert to numeric and apply a logged rule for blank or invalid entries.",
                c, info["unparseable"] + info["blank"],
            ))

    for c in features:
        if df[c].nunique(dropna=True) <= 1:
            out.append(_f(
                "constant_column", Severity.WARNING,
                "The column has at most one distinct value.",
                "Drop it; it carries no information.", c,
            ))

    numeric_text = set(numeric_like_columns(df))
    for c in text_columns(df):
        if c in features and c not in likely_set and c not in numeric_text and df[c].nunique(dropna=True) > t["max_cardinality"]:
            out.append(_f(
                "high_cardinality", Severity.WARNING,
                f"{df[c].nunique(dropna=True)} distinct values in a text column.",
                "Group rare levels or exclude it before one-hot encoding.", c,
                int(df[c].nunique(dropna=True)),
            ))

    for c in cfg.non_negative_columns:
        if c not in df.columns:
            out.append(_f(
                "configured_column_missing", Severity.WARNING,
                f"Non-negative column '{c}' from the config is not in the data.",
                "Check config\\dataset_config.json.", c,
            ))
            continue
        k = int((pd.to_numeric(df[c], errors="coerce") < 0).sum())
        if k:
            out.append(_f(
                "negative_values", Severity.BLOCKING,
                f"{k} negative values in a column that must be non-negative.",
                "Investigate the source; correct or remove these rows with a logged rule.", c, k,
            ))
    return out


def _check_duplicates(df: pd.DataFrame, cfg: DatasetConfig) -> list[Finding]:
    out: list[Finding] = []
    k = int(df.duplicated().sum())
    if k:
        out.append(_f(
            "full_duplicate_rows", Severity.WARNING,
            f"{k} rows are exact duplicates of another row.",
            "Confirm they are not double-counted records; drop only with a logged reason.",
            None, k,
        ))
    features = _feature_columns(df, cfg)
    if not features:
        return out
    grp = df.groupby(features, dropna=False)[cfg.target].agg(["size", "nunique"])
    multi = grp[grp["size"] > 1]
    groups = len(multi)
    if groups:
        out.append(_f(
            "feature_identical_rows", Severity.WARNING,
            f"{groups} groups of rows share identical feature values ({int(multi['size'].sum())} rows).",
            "Keep the rows, but use a group-aware train/test split so twins stay on one side.",
            None, groups,
        ))
        conflicting = int((multi["nunique"] > 1).sum())
        if conflicting:
            out.append(_f(
                "conflicting_labels", Severity.WARNING,
                f"{conflicting} of those groups have conflicting target labels (label noise).",
                "Do not relabel. Report it: it limits the achievable accuracy.",
                None, conflicting,
            ))
    return out


def _check_leakage(df: pd.DataFrame, cfg: DatasetConfig) -> list[Finding]:
    t = cfg.thresholds
    out: list[Finding] = []
    for c in cfg.leakage_suspects:
        if c in df.columns:
            out.append(_f(
                "leakage_suspect", Severity.BLOCKING,
                "Column is listed as a leakage suspect in the config.",
                "Exclude it from the features, or remove it from leakage_suspects with a stated reason.",
                c,
            ))
    for c in _feature_columns(df, cfg):
        if c in cfg.leakage_suspects:
            continue
        levels = df[c].nunique(dropna=True)
        if not (2 <= levels <= t["leakage_max_levels"]):
            continue
        sub = df[[c, cfg.target]].dropna()
        g = sub.groupby(c)[cfg.target].agg(["size", "nunique"])
        if g["size"].min() >= t["leakage_min_level_size"] and bool((g["nunique"] == 1).all()):
            out.append(_f(
                "perfect_predictor", Severity.BLOCKING,
                "Every level of this column maps to exactly one target class.",
                "Likely target leakage. Check how the column is produced and whether it exists at prediction time.",
                c,
            ))
    return out


def validate_training_data(df: pd.DataFrame, cfg: DatasetConfig) -> ValidationReport:
    """Run all training-data checks and return the report."""
    if df.empty or df.shape[1] == 0:
        return ValidationReport([_f(
            "empty_data", Severity.BLOCKING,
            "The dataset has no rows or no columns.", "Provide a non-empty file.",
        )])
    if cfg.target not in df.columns:
        return ValidationReport([_f(
            "target_missing", Severity.BLOCKING,
            f"Target column '{cfg.target}' is not in the data.",
            "Check the target name in config\\dataset_config.json.", cfg.target,
        )])
    findings: list[Finding] = []
    findings += _check_target(df, cfg)
    findings += _check_columns(df, cfg)
    findings += _check_duplicates(df, cfg)
    findings += _check_leakage(df, cfg)
    report = ValidationReport(findings)
    logger.info("validation: %d blocking, %d warnings", len(report.blocking), len(report.warnings))
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI: exit code 0 = trainable, 2 = blocked, 1 = could not run."""
    parser = argparse.ArgumentParser(description="Validate a training dataset.")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/dataset_config.json"))
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV for the findings.")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        df = load_csv(args.path)
    except (FileNotFoundError, ConfigError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    report = validate_training_data(df, cfg)
    print(report.summary_text())
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report.to_frame().to_csv(args.out, index=False)
        print(f"\nFindings written to {args.out}")
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

