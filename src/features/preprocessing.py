"""Learned preprocessing pipeline: cleaning, imputation, scaling and encoding.

Inputs:  a FeatureSchema, a DatasetConfig and raw feature DataFrames.
Outputs: an unfitted scikit-learn Pipeline. Fit it on training rows only.
Nothing here is fit at import or build time. Counts are logged, never customer values.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.cleaning import CleaningError, DataCleaner, prepare_training_xy
from src.data.inspect_dataset import load_csv
from src.data.schema import FeatureSchema, SchemaError, load_schema
from src.data.validation import DataValidationError, assert_trainable, validate_training_data
from src.utils.config import ConfigError, DatasetConfig, load_config

logger = logging.getLogger(__name__)


class PreprocessingError(ValueError):
    """Raised when the preprocessing pipeline cannot be built."""


def build_preprocessor(schema: FeatureSchema, cfg: DatasetConfig) -> Pipeline:
    """Build an unfitted pipeline: DataCleaner, then imputation/scaling/encoding."""
    numeric = [c.name for c in schema.columns if c.kind == "numeric"]
    categorical = [c.name for c in schema.columns if c.kind == "categorical"]
    transformers = []
    if numeric:
        transformers.append((
            "num",
            Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical,
        ))
    if not transformers:
        raise PreprocessingError("The schema has no feature columns to preprocess.")
    encode = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    clean = DataCleaner(tuple(numeric), tuple(categorical), tuple(cfg.blank_fill_rules))
    return Pipeline([("clean", clean), ("encode", encode)])


def feature_names(pipeline: Pipeline) -> list[str]:
    """Output column names of a fitted preprocessing pipeline."""
    return [str(n) for n in pipeline.named_steps["encode"].get_feature_names_out()]


def transform_to_frame(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform X and return a DataFrame with named columns and X's index."""
    values = pipeline.transform(X)
    return pd.DataFrame(values, columns=feature_names(pipeline), index=X.index)


def main(argv: list[str] | None = None) -> int:
    """CLI smoke check. Exit 0 ok, 2 blocked by validation, 1 error."""
    parser = argparse.ArgumentParser(description="Preprocessing smoke check.")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/dataset_config.json"))
    parser.add_argument("--schema", type=Path, default=Path("models/feature_schema.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        schema = load_schema(args.schema)
        df = load_csv(args.path)
        assert_trainable(validate_training_data(df, cfg))
        X, y, _ids = prepare_training_xy(df, cfg, schema)
        pipe = build_preprocessor(schema, cfg)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=args.seed
        )
        pipe.fit(X_tr)
        A = transform_to_frame(pipe, X_tr)
        B = transform_to_frame(pipe, X_te)
        names = feature_names(pipe)
        num_names = [c.name for c in schema.columns if c.kind == "numeric"]

        print("SMOKE CHECK: throwaway stratified 80/20 split, NOT the project split (Milestone 8).")
        print(f"seed={args.seed}  train rows={len(X_tr)}  held-out rows={len(X_te)}")
        print(f"churn share: train={y_tr.mean():.4f}  held-out={y_te.mean():.4f}")
        print(f"output columns: {len(names)} (numeric {len(num_names)} + encoded categories)")
        print(f"NaN cells: train={int(A.isna().sum().sum())}  held-out={int(B.isna().sum().sum())}")
        if num_names:
            cleaned_tr = pipe.named_steps["clean"].transform(X_tr)
            scaler = pipe.named_steps["encode"].named_transformers_["num"].named_steps["scale"]
            same = bool(np.allclose(scaler.mean_, cleaned_tr[num_names].mean().to_numpy()))
            print(f"scaler mean equals the train-only mean: {same}")
            print(f"scaled train means (about 0): {A[num_names].mean().round(4).to_dict()}")
            print(f"scaled held-out means (not exactly 0; nothing was refit): "
                  f"{B[num_names].mean().round(4).to_dict()}")
        cat_cols = [c.name for c in schema.columns if c.kind == "categorical"]
        if cat_cols:
            col = cat_cols[0]
            demo = X_te.head(5).copy()
            demo[col] = "__unseen__"
            D = transform_to_frame(pipe, demo)
            block = [n for n in names if n.startswith(col + "_")]
            print(f"unseen value in '{col}' -> all {len(block)} encoded columns zero: "
                  f"{bool((D[block].to_numpy() == 0).all())}")
    except DataValidationError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ConfigError, SchemaError, CleaningError, PreprocessingError,
            ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
