"""Outer-fold replay of final hard-label selection given archived validation predictions.

All successful candidates are reranked on each training fold. Search generation
used the original full validation set, so the audit is conditional on its library.
Only the original validation labels and predictions are read.
"""

import argparse
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from superagent.contract import TaskSpec
from superagent.final import _fixed_plans, _single, accept_course_vote, crossfit_course_vote, evaluate, greedy_weights, stratified_halves
from superagent.utils import atomic_write_json


class BinaryVote:
    """Vectorized equivalent of the archived binary hard vote. Ties follow member order."""

    fmt = {"strategy": "vote"}
    secondary = None

    def __init__(self, matrix, truth):
        self.matrix, self.truth = matrix, truth
        self.positions = {}

    def ordered(self, order):
        return BinaryVote(self.matrix[order], self.truth)

    def predict(self, weights, rows):
        active = np.flatnonzero(weights)
        votes = self.matrix[active][:, rows]
        zeros, ones = np.zeros(len(rows)), np.zeros(len(rows))
        for i, index in enumerate(active):
            zeros += (votes[i] == 0) * weights[index]
            ones += (votes[i] == 1) * weights[index]
        return np.where(zeros == ones, votes[0], ones > zeros)

    def pair(self, weights, rows):
        key = tuple(rows)
        if key not in self.positions:
            self.positions[key] = self.truth.index.get_indexer(rows)
        positions = self.positions[key]
        return float(np.mean(self.predict(weights, positions) == self.truth.to_numpy()[positions])), None

    def score(self, weights, rows):
        return self.pair(weights, rows)[0]


def library(open_file, root, runs):
    with open_file(root + "logs/search_tree.json") as f:
        nodes = [n for n in json.load(f)["nodes"] if n["step"] and n["failed"] is False and n["score"] is not None]
    nodes.sort(key=lambda n: n["step"])
    truth = None
    predictions = []
    for node in nodes:
        folder = f"{root}{runs}/{node['id']}/out/"

        def read(name):
            with open_file(folder + name) as f:
                return pd.read_csv(f, index_col=0, dtype=str, keep_default_na=False).iloc[:, 0].sort_index()
        labels = read("val_labels.csv")
        pred = read("val_predictions.csv")
        if truth is None:
            truth = labels
        if not truth.index.is_unique or not labels.equals(truth) or not pred.index.equals(truth.index):
            raise ValueError("archive has mismatched validation IDs or labels")
        if abs(float((pred == truth).mean()) - node["score"]) > 1e-6:
            raise ValueError(f"node {node['id']} score does not match archived validation accuracy")
        predictions.append(pred.to_numpy(int))
    if set(truth) != {"0", "1"}:
        raise ValueError("the historical binary replay requires labels 0 and 1")
    return nodes, np.asarray(predictions), truth


def validation_libraries(path):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith("/logs/search_tree.json"):
                    root = name.removesuffix("logs/search_tree.json")
                    with archive.open(root + "logs/config_used.yaml") as f:
                        config = yaml.safe_load(f)
                    yield root.split("/")[-2], config, library(archive.open, root, "runs_code_and_logs")
        return
    # Stream the course tarball once. Buffer only the validation evidence.
    files = {}
    with tarfile.open(path, "r|gz", bufsize=1024 * 1024) as archive:
        for entry in archive:
            if not entry.isfile() or "/tasks/" not in entry.name:
                continue
            if entry.name.endswith(("/core/logs/search_tree.json", "/core/logs/config_used.yaml")) or (
                    "/core/runs/" in entry.name and entry.name.endswith(("/out/val_labels.csv", "/out/val_predictions.csv"))):
                files[entry.name] = archive.extractfile(entry).read()
    for name in files:
        if name.endswith("/core/logs/search_tree.json"):
            root = name.removesuffix("logs/search_tree.json")
            config = yaml.safe_load(files[root + "logs/config_used.yaml"])
            yield root.split("/")[-3], config, library(lambda key: io.BytesIO(files[key]), root, "runs")


def shortlist(matrix, truth, nodes, fit, limit, per_branch):
    scores = (matrix[:, fit] == truth[fit]).mean(axis=1)
    ranked = np.argsort(-scores, kind="stable")
    counts = Counter()
    keep = []
    for index in ranked:
        branch = nodes[index]["branch_id"]
        if counts[branch] < per_branch:
            counts[branch] += 1
            keep.append(index)
        if len(keep) == limit:
            break
    return np.array(keep), scores[keep]


def fit_best(scorer, rows, rounds):
    n = len(scorer.matrix)
    single_scores = [scorer.score(np.eye(n)[j], rows) for j in range(n)]
    order = np.argsort(-np.array(single_scores), kind="stable")
    ranked = scorer.ordered(order)
    plans = _fixed_plans(np.array(single_scores)[order], True, "vote")
    proposals = [(p.method, p.weights) for p in plans]
    proposals.append(("greedy", greedy_weights(ranked, n, rows, rounds, True)))
    method, weights = max(proposals, key=lambda p: (ranked.score(p[1], rows), -np.count_nonzero(p[1])))
    return ranked, method, weights


def compare(matrix, truth, nodes, fit, score, ids, config, *, vote_only=False):
    limit = min(config["ensemble"]["max_candidates"], config["search"]["top_list_size"])
    per_branch = config["search"]["top_per_branch"]
    rounds, min_gain = config["final"]["greedy_rounds"], config["final"]["min_gain"]
    keep, scores = shortlist(matrix, truth, nodes, fit, limit, per_branch)
    scorer = BinaryVote(matrix[keep], pd.Series(truth, index=ids))
    fit_ids, score_ids = list(ids[fit]), list(ids[score])
    halves = stratified_halves(fit_ids, scorer.truth)
    n = len(keep)
    single = _single(n)
    fixed = [1 / 3] * 3 + [0] * (n - 3)
    outcomes = {"single": scorer.score(single, score_ids), "fixed3": scorer.score(fixed, score_ids)}
    spec = TaskSpec("accuracy", ["0", "1"], ["id", "label"], scorer.truth.loc[fit_ids], [], "", "replay", False)
    metrics = crossfit_course_vote(spec, [(j, node["branch_id"]) for j, node in enumerate(nodes)],
                                   per_branch, keep.tolist(), lambda index: matrix[index, fit])
    accept = (metrics["oof_top3_score"] > metrics["oof_single_score"] + min_gain and
              metrics["top3_full_score"] > metrics["single_full_score"] + min_gain)
    outcomes["crossfit_top3"] = scorer.score(fixed if accept else single, score_ids)
    outcomes["crossfit_method"] = "top3" if accept else "single"
    outcomes["search_single_fit"] = scores[0]
    accepted_vote = accept_course_vote(metrics, min_gain)
    if accepted_vote:
        a, b, c = matrix[metrics["vote_members"]][:, score]
        voted = np.where(b == c, b, a)
        outcomes["paired_vote"] = float(np.mean(voted == truth[score]))
    else:
        outcomes["paired_vote"] = outcomes["single"]
    outcomes["paired_vote_deployed"] = accepted_vote
    if vote_only:
        return outcomes
    old = evaluate(scorer, scores, fit_ids, True, rounds, min_gain)
    accepted = [p for p in old["candidates"] if p["accepted"]]
    best = max(accepted, key=lambda p: np.mean(p["half_scores"]), default={"method": "single", "weights": single})
    outcomes["legacy"] = scorer.score(best["weights"], score_ids)
    outcomes["legacy_method"] = best["method"]
    # Experimental alternative: learn the method as well as weights per half
    # inside the incumbent policy's six-member shortlist.
    eligible = True
    for h in (0, 1):
        ranked, _, w = fit_best(scorer, halves[1 - h], rounds)
        eligible &= ranked.score(w, halves[h]) > ranked.score(single, halves[h]) + min_gain
    ranked, name, w = fit_best(scorer, fit_ids, rounds)
    w = [round(float(x), 6) for x in w]
    if not eligible or ranked.score(w, fit_ids) <= ranked.score(single, fit_ids) + min_gain:
        name, w = "single", single
    outcomes["nested"] = ranked.score(w, score_ids)
    outcomes["nested_method"] = name
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--vote-only", action="store_true", help="compare single, fixed and complementary votes")
    args = parser.parse_args()
    results = []
    full_library = {}
    for task, config, (nodes, matrix, labels) in validation_libraries(args.archive):
        y = labels.to_numpy(int)
        ids = np.array(labels.index)
        per_branch = config["search"]["top_per_branch"]
        ranked, _ = shortlist(matrix, y, nodes, np.arange(len(y)), config["ensemble"]["max_candidates"], per_branch)
        all_spec = TaskSpec("accuracy", ["0", "1"], ["id", "label"], pd.Series(y, index=ids), [], "", "audit", False)
        all_members = [(n["id"], n["branch_id"]) for n in nodes]
        by_node = {node["id"]: i for i, node in enumerate(nodes)}
        full_library[task] = crossfit_course_vote(
            all_spec, all_members, per_branch, [nodes[j]["id"] for j in ranked], lambda node: matrix[by_node[node]]
        )
        conditions = [(seed, "observed", y, matrix) for seed in (1201, 1202, 1203)]
        conditions.append((1201, "permuted", np.random.default_rng(1201).permutation(y), matrix))
        # Counterexample to always blending: first model has 10% errors, all peers share 1/3 errors.
        row_index = np.arange(len(y))
        weak_peers = np.tile(np.where(row_index % 3 == 0, 1 - y, y), (len(nodes), 1))
        weak_peers[0] = np.where(row_index % 10 == 0, 1 - y, y)
        conditions.append((1201, "synthetic_weak_peers", y, weak_peers))
        for seed, condition, target, predictions in conditions:
            folds = []
            splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, target)
            for fold, (fit, score) in enumerate(splits):
                scores = compare(predictions, target, nodes, fit, score, ids, config, vote_only=args.vote_only)
                folds.append({"fold": fold, "rows": len(score), **scores})
            row = {"task": task, "condition": condition, "seed": seed,
                   "candidate_count": len(nodes), "folds": folds}
            for method in ("single", "fixed3", "crossfit_top3", "paired_vote", "search_single_fit") + (() if args.vote_only else ("legacy", "nested")):
                row[method] = np.average([f[method] for f in folds], weights=[f["rows"] for f in folds])
            results.append(row)
            print({k: v for k, v in row.items() if k != "folds"}, flush=True)
    if not results:
        raise ValueError("archive contains no course validation libraries")
    args.workspace.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.workspace / "selection.json", {"api_cost_cny": 0, "full_library": full_library, "results": results})


if __name__ == "__main__":
    main()
