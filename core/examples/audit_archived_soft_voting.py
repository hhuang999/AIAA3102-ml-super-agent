"""Replay binary Accuracy on validation sidecars in a course result ZIP.

Each sample is scored once, with three members selected on the other four folds.
The original search used the whole validation set to generate the candidate library.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile


def read_column(archive, name, column=None):
    with archive.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as text:
        reader = csv.DictReader(text)
        columns = reader.fieldnames or []
        if "id" not in columns or (column is None and len(columns) != 2):
            raise ValueError(f"unexpected validation header in {name}")
        column = column or next(c for c in columns if c != "id")
        values = {}
        for row in reader:
            key = row["id"]
            if not key or key in values:
                raise ValueError(f"missing or duplicate sample ID in {name}")
            values[key] = row[column]
        return values


def audit_task(archive, root, names):
    labels = read_column(archive, root + "/delivery/best/val_labels.csv")
    if set(labels.values()) != {"0", "1"}:
        raise ValueError(f"expected binary labels 0/1 in {root}")
    truth = [int(y) for y in labels.values()]
    members = {}
    seen = set()
    for name in sorted(names):
        folder = name.removesuffix("val_probabilities.csv")
        hard = read_column(archive, folder + "val_predictions.csv")
        prob = read_column(archive, name, column="1")
        if (read_column(archive, folder + "val_labels.csv") != labels
                or hard.keys() != labels.keys() or prob.keys() != labels.keys()):
            raise ValueError(f"validation IDs or labels differ in {folder}")
        probabilities = tuple(float(prob[key]) for key in labels)
        if not all(0 <= p <= 1 for p in probabilities) or not set(hard.values()) <= {"0", "1"}:
            raise ValueError(f"invalid binary validation predictions in {folder}")
        if probabilities not in seen:
            seen.add(probabilities)
            node = folder.rstrip("/").split("/")[-2]
            members[node] = (tuple(int(hard[key]) for key in labels), probabilities)
    if len(members) < 3:
        raise ValueError(f"need at least three distinct probability vectors in {root}")

    folds = [int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 5 for key in labels]
    if len(set(folds)) != 5:
        raise ValueError(f"one or more ID-hash folds are empty in {root}")
    single = hard3 = soft3 = fixed = broken = 0
    for fold in range(5):
        fit = [i for i, f in enumerate(folds) if f != fold]
        correct = {node: sum(hard[i] == truth[i] for i in fit)
                   for node, (hard, _) in members.items()}
        top = sorted(members, key=lambda node: (-correct[node], node))[:3]
        for i, f in enumerate(folds):
            if f != fold:
                continue
            hard_right = (sum(members[m][0][i] for m in top) >= 2) == truth[i]
            soft_right = (sum(members[m][1][i] for m in top) >= 1.5) == truth[i]
            single += members[top[0]][0][i] == truth[i]
            hard3 += hard_right
            soft3 += soft_right
            fixed += soft_right and not hard_right
            broken += hard_right and not soft_right
    return {"rows": len(truth), "probability_files": len(names), "distinct_vectors": len(members),
            "single_correct": single, "hard3_correct": hard3, "soft3_correct": soft3,
            "soft_fixed": fixed, "soft_broke": broken, "soft_net": fixed - broken}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="course ZIP containing per-node validation probabilities")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        tasks = {}
        for name in archive.namelist():
            if "/runs_code_and_logs/" in name and name.endswith("/out/val_probabilities.csv"):
                root = name.split("/runs_code_and_logs/", 1)[0]
                tasks.setdefault(root, []).append(name)
        if not tasks:
            parser.error("archive has no per-node validation probability sidecars")
        results = {root.rsplit("/", 1)[-1]: audit_task(archive, root, names)
                   for root, names in sorted(tasks.items())}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
