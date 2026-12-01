"""Compare the course tabular drafts on a supplied NPY task using training and validation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from superagent.course_baseline import feature_columns, fit_estimator, inputs
from superagent.course_challengers import categorical_booster, categorical_tree_blend, histogram_boosting
from superagent_adapter.course.front.prepare import _npy_split


def load_split(source, spec, name, trust_pickle):
    columns = spec["feature_columns"]
    rows, labels, _ = _npy_split(
        source, spec["splits"][name], columns, spec["target"], spec["classes"], trust_pickle,
    )
    return pd.DataFrame(rows, columns=columns), pd.Series(labels)


def compare(train, labels, val, truth):
    columns = feature_columns(train)
    x = inputs(train, columns[0])
    v = inputs(val, columns[0])
    result = {}
    start = perf_counter()
    booster = categorical_booster(columns[1] + columns[2]).fit(x, labels)
    cat_prediction = np.asarray(booster.predict(v)).reshape(-1)
    result["catboost_only"] = {"correct": int((cat_prediction == truth.to_numpy()).sum()), "rows": len(truth),
                              "seconds": round(perf_counter() - start, 2)}
    for name, fit in (("extra_trees", fit_estimator), ("histogram_boosting", histogram_boosting),
                      ("categorical_tree_blend", categorical_tree_blend)):
        start = perf_counter()
        model = fit(x, labels, *columns)
        prediction = np.asarray(model.predict(v)).reshape(-1)
        result[name] = {"correct": int((prediction == truth.to_numpy()).sum()), "rows": len(truth),
                        "seconds": round(perf_counter() - start, 2)}
        if name == "extra_trees":
            result["extra_trees_catboost_disagreements"] = int((prediction != cat_prediction).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--trust-pickle", action="store_true", help="Allow trusted local object feature arrays")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    if (spec["input_format"], spec["metric"]) != ("npy", "accuracy"):
        parser.error("This comparison requires an NPY task with accuracy scoring.")
    train, labels = load_split(args.source_dir, spec, "train", args.trust_pickle)
    groups = pd.util.hash_pandas_object(train, index=False)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (fit_idx, score_idx) in enumerate(cv.split(train, labels, groups), 1):
        scores = compare(train.iloc[fit_idx], labels.iloc[fit_idx], train.iloc[score_idx], labels.iloc[score_idx])
        print(json.dumps({"training_fold": fold, "scores": scores}), flush=True)
    val, truth = load_split(args.source_dir, spec, "val", args.trust_pickle)
    print(json.dumps({"search_validation": compare(train, labels, val, truth)}))


if __name__ == "__main__":
    main()
