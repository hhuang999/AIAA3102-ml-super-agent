"""Replay admission from historical completion receipts. Reads only search validation data."""

import argparse
import io
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml

from superagent.control.patience import Patience
from superagent.utils import atomic_write_json


def read_json(archive, path):
    return json.loads(archive.read(path))


def series(archive, path):
    frame = pd.read_csv(io.BytesIO(archive.read(path)), dtype=str, keep_default_na=False, index_col=0)
    if not frame.index.is_unique or len(frame.columns) != 1:
        raise ValueError(f"unexpected validation submission at {path}")
    return frame.iloc[:, 0]


def completion_points(archive, root, summary, nodes):
    # cost_curve is sampled as each worker completes, with cost known at that time.
    top = []
    labels = {}
    truth = None
    for observed in summary["control"]["cost_cap"]["cost_curve"]:
        point = dict(observed)
        node = nodes[point["nodes"] - 1]
        if node["step"] != point["nodes"]:
            raise ValueError("archive completion order is inconsistent")
        if not node["failed"]:
            top = sorted([*top, node], key=lambda r: (-r["score"], r["step"]))[:3]
            if node in top:
                directory = f"{root}runs_code_and_logs/{node['id']}/out/"
                labels[node["id"]] = series(archive, directory + "val_predictions.csv")
                candidate_truth = series(archive, directory + "val_labels.csv")
                if truth is None:
                    truth = candidate_truth
                if not candidate_truth.sort_index().equals(truth.sort_index()):
                    raise ValueError("validation labels changed between completed models")
                if len(top) == 3:
                    aligned = [labels[n["id"]].reindex(truth.index) for n in top]
                    if any(pred.isna().any() for pred in aligned):
                        raise ValueError("missing validation rows")
                    a, b, c = aligned
                    point["top_three_vote"] = float(np.mean(np.where(b == c, b, a) == truth))
        yield point


def archived_drain(archive, root, summary, nodes, close):
    # Subsequent receipts are used only to estimate the outcome of draining already sent operations.
    start = datetime.fromisoformat(summary["run"]["started_at"]).timestamp()
    cutoff = start + close["elapsed_secs"]
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(archive.read(root + "logs/operations.sqlite"))
        groups = list(db.execute("""
            SELECT op, MIN(started), MAX(finished), SUM(COALESCE(cost,0)),
                   SUM(CASE WHEN cost IS NULL THEN reserve ELSE 0 END)
            FROM attempts GROUP BY op HAVING MIN(started) < ?
        """, (cutoff,)))
    finally:
        db.close()
    sent = {entry[0] for entry in groups}
    finished = [n for n in nodes if n["id"] in sent or n["step"] <= close["nodes"]]
    best = max(n["score"] for n in finished if not n["failed"])
    finish = max(datetime.fromisoformat(n["finished_at"]).timestamp() for n in finished)
    finish = max(finish, max(entry[2] or 0 for entry in groups))
    return finished, {
        "paid_nodes_with_archived_outcomes": len(finished), "best_after_drain": best,
        "estimated_core_cost_after_drain": round(sum(row[3] for row in groups), 6),
        "unreceipted_reserve": round(sum(row[4] for row in groups), 6),
        "elapsed_through_training_and_receipts_s": round(finish - start, 1),
        "drained_steps": [n["step"] for n in finished if n["step"] > close["nodes"]],
    }


def score_historical_pool(archive, root, finished):
    """Replay the legacy final selector on this validation pool. No official test files are read."""
    from superagent.ensemble import detect_format
    from superagent.final import Candidate, _choose

    cfg = yaml.safe_load(archive.read(root + "logs/config_used.yaml"))
    counts = Counter()
    candidates = []
    with TemporaryDirectory() as temp:
        for n in sorted((n for n in finished if not n["failed"]), key=lambda n: (-n["score"], n["step"])):
            if counts[n["branch_id"]] >= cfg["search"]["top_per_branch"]:
                continue
            folder = Path(temp) / n["id"]
            folder.mkdir()
            base = f"{root}runs_code_and_logs/{n['id']}/out/"
            for name in ("val_labels.csv", "val_predictions.csv", "val_probabilities.csv"):
                (folder / name).write_bytes(archive.read(base + name))
            # The legacy selector checks a submission schema and ID alignment too. Supply a
            # validation-only schema replica so the experiment cannot use official test data.
            (folder / "predictions.csv").write_bytes((folder / "val_predictions.csv").read_bytes())
            (folder / "test_probabilities.csv").write_bytes((folder / "val_probabilities.csv").read_bytes())
            candidates.append(Candidate(len(candidates) + 1, n["id"], n["score"], folder))
            counts[n["branch_id"]] += 1
            if len(candidates) == cfg["ensemble"]["max_candidates"]:
                break
        frame = pd.read_csv(candidates[0].out_dir / "val_predictions.csv", dtype=str)
        chosen, info = _choose(candidates, list(frame), detect_format(frame), True, cfg["final"],
                               {"method": "single"}, task_desc="Classification accuracy")
        return {"method": info["method"], "score": info["validation"]["score"],
                "members": [c.node_id for c, weight in chosen if weight]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip")
    parser.add_argument("--score-final", action="store_true", help="also rescore the historical and selected pools")
    parser.add_argument("--workspace", type=Path, help="write replay.json with every scenario and development cost")
    args = parser.parse_args()
    results = []
    with ZipFile(args.zip) as archive:
        for name in archive.namelist():
            if not name.endswith("/report/run_summary.json"):
                continue
            root = name[:-len("report/run_summary.json")]
            summary = read_json(archive, name)
            nodes = read_json(archive, root + "logs/search_tree.json")["nodes"][1:]
            points = list(completion_points(archive, root, summary, nodes))
            for fraction, vote in ((0, True), (.25, False), (.25, True), (1/3, True)):
                patience = Patience(fraction)
                for point in points:
                    observation = point if vote else {k: v for k, v in point.items() if k != "top_three_vote"}
                    patience.observe(observation, higher=True, min_gain=.0001, cost_limit=19,
                                     time_limit=summary["run"]["time_limit_secs"], parallel=4)
                    if patience.closed:
                        break
                result = {"task": root.split("/")[-2], "fraction": fraction, "vote": vote,
                          "trigger": patience.closed, "original_terminal_point": points[-1]}
                finished = nodes
                if patience.closed:
                    finished, drain = archived_drain(archive, root, summary, nodes, patience.closed["at_stop"])
                    result.update(drain)
                if args.score_final and vote and fraction in (0, .25):
                    result["historical_selector_validation"] = score_historical_pool(archive, root, finished)
                print(json.dumps(result))
                results.append(result)
    if args.workspace:
        args.workspace.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.workspace / "replay.json", {"api_cost_cny": 0, "scenarios": results})


if __name__ == "__main__":
    main()
