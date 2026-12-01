"""Train a first classifier from the observed numeric, categorical and text fields."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def read_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def inputs(table, numeric):
    table = table.copy()
    for col in numeric:
        table[col] = pd.to_numeric(table[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return table


def fit(data, model_dir):
    train = read_table(data / "train.csv")
    sample = pd.read_csv(data / "sample_predictions.csv", nrows=0)
    identifier, target = sample.columns
    if os.environ.get("SUPERAGENT_SMOKE") == "1":
        small = train.sample(min(256, len(train)), random_state=42)
        train = pd.concat([train.drop_duplicates(target), small]).drop_duplicates(identifier)
    features = train.drop(columns=[identifier, target])
    numeric, categorical, transforms = [], [], []
    for col in features:
        nonempty = features.loc[features[col] != "", col]
        if len(nonempty) and pd.to_numeric(nonempty, errors="coerce").notna().all():
            numeric.append(col)
        elif len(nonempty) and nonempty.str.len().mean() >= 24 and nonempty.nunique() > 0.2 * len(nonempty):
            # A separate vocabulary per field preserves order in multiple-text tasks.
            transforms.append((f"text{len(transforms)}", TfidfVectorizer(
                analyzer="char", ngram_range=(1, 4), max_features=40_000, sublinear_tf=True,
            ), col))
        else:
            categorical.append(col)
    has_text = bool(transforms)
    if numeric:
        transforms.append(("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                                     StandardScaler()), numeric))
    if categorical:
        transforms.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    estimator = (LogisticRegression(max_iter=400, random_state=42) if has_text else
                 ExtraTreesClassifier(n_estimators=96, min_samples_leaf=2 if len(train) >= 100 else 1,
                                      n_jobs=1, random_state=42))
    model = make_pipeline(ColumnTransformer(transforms, sparse_threshold=1.0), estimator)
    model.fit(inputs(features, numeric), train[target])
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump((model, numeric, identifier, target), model_dir / "model.joblib", compress=1)
    (model_dir / "inference.json").write_text(
        json.dumps({"version": 1, "weight_files": ["model.joblib"]}), encoding="utf-8",
    )


def predict_only(model_dir, data, output):
    model, numeric, identifier, target = joblib.load(model_dir / "model.joblib")
    output.mkdir(parents=True, exist_ok=True)
    for source, filename in (("val_features.csv", "val_predictions.csv"), ("test.csv", "predictions.csv")):
        table = read_table(data / source)
        predictions = pd.DataFrame({identifier: table[identifier], target: model.predict(inputs(table, numeric))})
        if source == "test.csv":
            order = read_table(data / "sample_predictions.csv")[identifier]
            predictions = predictions.set_index(identifier).loc[order].reset_index()
        predictions.to_csv(output / filename, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path("out/model"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    args = parser.parse_args()
    if not args.predict_only:
        fit(args.data_dir, args.model_dir)
    predict_only(args.model_dir, args.data_dir, args.output_dir)
