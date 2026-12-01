"""Training-only grouped ablation of fixed probability averages and training-set size."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from audit_tabular_recipes import load_split
from superagent.course_baseline import feature_columns, inputs


FAMILIES = ("cat", "lgb", "et")
SEEDS = (42, 203)


def fit_members(x, y, val, threads):
    numeric, categorical, text = feature_columns(x)
    categorical += text
    x = inputs(x, numeric)
    val = inputs(val, numeric)
    lgb_x, lgb_val = x.copy(), val.copy()
    for column in categorical:
        lgb_x[column] = pd.Categorical(x[column])
        lgb_val[column] = pd.Categorical(val[column], categories=lgb_x[column].cat.categories)
    # Trees and boosting have separate, train-fitted representations of the same rows.
    proba, seconds = {}, {}
    for seed in SEEDS:
        transforms = []
        if numeric:
            transforms.append(("numeric", SimpleImputer(keep_empty_features=True), numeric))
        if categorical:
            transforms.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
        models = {
            "cat": CatBoostClassifier(iterations=850, depth=7, learning_rate=0.05, one_hot_max_size=16,
                                      cat_features=categorical, random_seed=seed, thread_count=threads,
                                      allow_writing_files=False, verbose=False),
            "lgb": LGBMClassifier(n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=25,
                                  colsample_bytree=0.85, subsample=0.85, subsample_freq=1, random_state=seed,
                                  n_jobs=threads, verbosity=-1),
            "et": make_pipeline(ColumnTransformer(transforms, sparse_threshold=1.0),
                                ExtraTreesClassifier(n_estimators=256, min_samples_leaf=2,
                                                     random_state=seed, n_jobs=threads)),
        }
        for family, model in models.items():
            data, holdout = (lgb_x, lgb_val) if family == "lgb" else (x, val)
            start = perf_counter()
            model.fit(data, y)
            assert np.array_equal(model.classes_, np.arange(y.max() + 1))
            proba[family, seed] = model.predict_proba(holdout)
            seconds[f"{family}_{seed}"] = round(perf_counter() - start, 3)
    return proba, seconds


def compare(x, y, val, truth, threads):
    prob, times = fit_members(x, y, val, threads)
    candidates = {name: prob[name, SEEDS[0]] for name in FAMILIES}
    for name in FAMILIES:
        candidates[name + "_seeds"] = np.mean([prob[name, seed] for seed in SEEDS], axis=0)
    for members in (("cat", "et"), ("cat", "lgb"), FAMILIES):
        candidates["_".join(members)] = np.mean([candidates[name] for name in members], axis=0)
    correct = {name: pred.argmax(axis=1) == truth for name, pred in candidates.items()}
    return correct, times


def summarize(blocks):
    reference = np.concatenate([b["cat"] for b in blocks])
    scores = {}
    for name in blocks[0]:
        right = np.concatenate([b[name] for b in blocks])
        scores[name] = {
            "fold_correct": [int(b[name].sum()) for b in blocks],
            "correct": int(right.sum()), "accuracy": round(right.mean(), 6),
            "fixed_vs_cat": int((right & ~reference).sum()), "lost_vs_cat": int((~right & reference).sum()),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--trust-pickle", action="store_true", help="Allow trusted local object feature arrays")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    if spec["input_format"] != "npy" or spec["metric"] != "accuracy" or args.threads < 1:
        parser.error("Expected an NPY classification task using accuracy and a positive thread count.")
    x, raw_labels = load_split(args.source_dir, spec, "train", args.trust_pickle)
    y = LabelEncoder().fit_transform(raw_labels)
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=17)
    blocks = {"full": [], "half": []}
    folds = []
    started = perf_counter()
    for fold, (train, held) in enumerate(outer.split(x, y, groups), 1):
        half, _ = next(inner.split(x.iloc[train], y[train], groups[train]))
        record = {"fold": fold, "held": len(held)}
        for fraction, rows in (("full", train), ("half", train[half])):
            assert not set(groups[rows]).intersection(groups[held])
            correct, times = compare(x.iloc[rows], y[rows], x.iloc[held], y[held], args.threads)
            blocks[fraction].append(correct)
            record[fraction] = {"rows": len(rows), "fit_predict_seconds": times}
        folds.append(record)
    summary = {size: summarize(results) for size, results in blocks.items()}
    print(json.dumps({"train_rows": len(x), "folds": folds, "oof": summary,
                      "wall_seconds": round(perf_counter() - started, 2)}, indent=2))


if __name__ == "__main__":
    main()
