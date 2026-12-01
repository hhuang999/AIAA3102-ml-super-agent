"""Compare a cached tabular foundation model and two tree families on grouped training folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from tabicl import TabICLClassifier

from superagent.course_baseline import feature_columns, inputs


def candidates(train, labels, val, checkpoint, estimators, threads, device, leaf_neighbors,
               fine_tune=False, categorical_interactions=False):
    numeric, categories, text = feature_columns(train)
    categories += text
    train, val = inputs(train, numeric), inputs(val, numeric)
    # One-hot only affects ExtraTrees, with the vocabulary fitted inside the fold.
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    columns = []
    if numeric:
        columns.append(("numeric", SimpleImputer(keep_empty_features=True), numeric))
    if categories:
        columns.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categories))
    models = {
        "cat": CatBoostClassifier(iterations=850, depth=7, learning_rate=0.05, one_hot_max_size=16,
                                  cat_features=categories, random_seed=42, thread_count=threads,
                                  verbose=False, allow_writing_files=False),
        "et": make_pipeline(ColumnTransformer(columns, sparse_threshold=1),
                            ExtraTreesClassifier(256, min_samples_leaf=2, n_jobs=threads, random_state=42)),
        "lgb": LGBMClassifier(n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=25,
                              colsample_bytree=0.85, subsample=0.85, subsample_freq=1, random_state=42,
                              n_jobs=threads, verbosity=-1),
    }
    if checkpoint is not None:
        models["tabicl"] = TabICLClassifier(model_path=checkpoint, allow_auto_download=False, n_estimators=estimators,
                                            batch_size=2, n_jobs=threads, device=device, random_state=42)
    if categorical_interactions:
        for kind in ("Plain", "Ordered"):
            models[f"categorical_{kind.lower()}"] = CatBoostClassifier(
                iterations=850, depth=7, learning_rate=.05, one_hot_max_size=2, max_ctr_complexity=2,
                boosting_type=kind, cat_features=categories, random_seed=42, thread_count=threads,
                verbose=False, allow_writing_files=False,
            )
    if fine_tune:
        from tabicl import FinetunedTabICLClassifier

        models["adapted_tabicl"] = FinetunedTabICLClassifier(
            epochs=5, early_stopping=False, max_data_size=4096, n_estimators_finetune=1,
            n_estimators_validation=1, n_estimators_inference=estimators,
            model_path=checkpoint, allow_auto_download=False, device=device, random_state=42,
            eval_metric="accuracy", extra_classifier_kwargs={"batch_size": 2, "n_jobs": threads},
        )
    lgb_train, lgb_val = train.copy(), val.copy()
    for column in categories:
        lgb_train[column] = pd.Categorical(train[column])
        lgb_val[column] = pd.Categorical(val[column], categories=lgb_train[column].cat.categories)
    scores, time = {}, {}
    for name, model in models.items():
        start = perf_counter()
        fit, held = (lgb_train, lgb_val) if name == "lgb" else (train, val)
        model.fit(fit, labels)
        scores[name] = model.predict_proba(held)
        assert np.array_equal(model.classes_, np.arange(labels.max() + 1))
        time[name] = round(perf_counter() - start, 2)
    scores["cat_et"] = (scores["cat"] + scores["et"]) / 2
    if checkpoint is not None:
        scores["cat_tabicl"] = (scores["cat"] + scores["tabicl"]) / 2
        scores["cat_et_tabicl"] = (scores["cat"] + scores["et"] + scores["tabicl"]) / 3
    if fine_tune:
        scores["cat_adapted_tabicl"] = (scores["cat"] + scores["adapted_tabicl"]) / 2
    if categorical_interactions:
        for kind in ("plain", "ordered"):
            scores[f"categorical_{kind}_et"] = (scores[f"categorical_{kind}"] + scores["et"]) / 2
    if leaf_neighbors:
        start = perf_counter()
        # Use the fitted tree partition as a supervised distance, then smooth
        # the predictions of nearby training rows. Feature fitting never sees val.
        train_leaves = models["cat"].calc_leaf_indexes(train, ntree_end=128)
        val_leaves = models["cat"].calc_leaf_indexes(val, ntree_end=128)
        neighbor = KNeighborsClassifier(n_neighbors=min(32, len(labels)), metric="hamming",
                                        weights="distance", n_jobs=threads)
        scores["leaves"] = neighbor.fit(train_leaves, labels).predict_proba(val_leaves)
        scores["cat_et_leaves"] = (scores["cat_et"] + scores["leaves"]) / 2
        time["leaves"] = round(perf_counter() - start, 2)
    return scores, time


def train_stacks(x, y, groups, test_scores, options):
    recipes = {
        "tree_stack": ("cat", "et", "lgb"),
        "tabicl_stack": ("cat", "et", "lgb", "tabicl"),
    }
    oof = {family: np.zeros((len(y), np.unique(y).size)) for family in recipes["tabicl_stack"]}
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=203)
    for fit, held in inner.split(x, y, groups):
        scores, _ = candidates(x.iloc[fit], y[fit], x.iloc[held], *options)
        for family in oof:
            oof[family][held] = scores[family]
    assert all(np.allclose(p.sum(axis=1), 1) for p in oof.values())
    out = {}
    for name, families in recipes.items():
        training = np.concatenate([oof[key] for key in families], axis=1)
        validation = np.concatenate([test_scores[key] for key in families], axis=1)
        out[name] = LogisticRegression(max_iter=1000).fit(training, y).predict_proba(validation)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--ignore-column", action="append", default=[])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--estimators", type=int, default=4)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--stacking", action="store_true", help="Use a nested train-only OOF meta-model")
    p.add_argument("--leaf-neighbors", action="store_true")
    p.add_argument("--fine-tune", action="store_true", help="Compare five downstream adaptation epochs")
    p.add_argument("--categorical-interactions", action="store_true")
    args = p.parse_args()
    frame = pd.read_csv(args.train, dtype=str, keep_default_na=False)
    x = frame.drop(columns=[args.target, *args.ignore_column])
    y = LabelEncoder().fit_transform(frame[args.target])
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    if args.stacking and args.checkpoint is None:
        p.error("--stacking compares adding TabICL and requires --checkpoint")
    if args.fine_tune and (args.checkpoint is None or args.device != "cuda"):
        p.error("--fine-tune requires a local checkpoint and --device cuda")
    options = (args.checkpoint, args.estimators, args.threads, args.device, args.leaf_neighbors)
    for fold, (fit, held) in enumerate(outer.split(x, y, groups)):
        scores, times = candidates(x.iloc[fit], y[fit], x.iloc[held], *options, fine_tune=args.fine_tune,
                                   categorical_interactions=args.categorical_interactions)
        if args.stacking:
            start = perf_counter()
            scores.update(train_stacks(x.iloc[fit], y[fit], groups[fit], scores, options))
            times["nested_stack"] = round(perf_counter() - start, 2)
        correct = {name: score.argmax(axis=1) == y[held] for name, score in scores.items()}
        baseline = correct["cat_et"]
        result = {name: dict(correct=int(ok.sum()), fixed=int((ok & ~baseline).sum()),
                             broken=int((~ok & baseline).sum())) for name, ok in correct.items()}
        print(json.dumps(dict(fold=fold, fit_rows=len(fit), held_rows=len(held), seconds=times,
                              estimators=args.estimators, candidates=result)), flush=True)


if __name__ == "__main__":
    main()
