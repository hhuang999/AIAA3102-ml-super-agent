"""Compare the paired-text challenger with and without item offsets on training rows."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from superagent.course_challengers import PairedTextDifference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--fields", nargs=2, required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    train = pd.read_csv(args.train_csv, dtype=str, keep_default_na=False, usecols=[*args.fields, args.target])
    features, labels = train[args.fields], train[args.target]
    if labels.nunique() != 2:
        parser.error("the paired-text challenger requires binary labels")

    # Keeping the whole comparison graph component together prevents either
    # side of a held-out pair from being present in the training vocabulary.
    corpus = pd.concat([features[c].str.strip().str.casefold() for c in args.fields], ignore_index=True)
    codes, items = pd.factorize(corpus)
    ends = codes.reshape(2, -1)
    graph = coo_matrix((np.ones(len(train)), ends), shape=(len(items), len(items)))
    _, components = connected_components(graph, directed=False)
    random_rows = StratifiedShuffleSplit(n_splits=3, test_size=.2, random_state=1201)
    new_items = GroupShuffleSplit(n_splits=2, test_size=.2, random_state=1201)
    for mode, splits in [
        ("random_rows", random_rows.split(features, labels)),
        ("unseen_items", new_items.split(features, labels, components[ends[0]])),
    ]:
        for split, (fit, check) in enumerate(splits):
            model = PairedTextDifference().fit(features.iloc[fit], labels.iloc[fit])
            held = features.iloc[check]
            base = model.classifier.predict(model._matrix(held))
            upgraded = model.predict(held)
            print(json.dumps({"mode": mode, "split": split, "rows": len(check),
                              "lexical_correct": int(sum(base == labels.iloc[check])),
                              "adjusted_correct": int(sum(upgraded == labels.iloc[check])),
                              "predictions_changed": int(sum(upgraded != base))}), flush=True)


if __name__ == "__main__":
    main()
