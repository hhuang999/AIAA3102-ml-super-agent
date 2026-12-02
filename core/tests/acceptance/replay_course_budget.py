"""Replay completed validation observations and audit settled charges from a course job."""
import argparse
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import yaml

from superagent.control.patience import Patience
from superagent.control.rules import CostCapRule
from superagent.config import build_config
from superagent_adapter.common.costs import recompute_course


def timestamp(value):
    return datetime.fromisoformat(value).timestamp()


def replay(job, entry_start=None, entry_end=None):
    core = job / "run/core"
    logs = core / "logs"
    cfg = yaml.safe_load((logs / "config_used.yaml").read_text())
    tree = json.loads((logs / "search_tree.json").read_text())
    status = json.loads((core / "status.json").read_text())
    if status["status"] == "running":
        raise ValueError("replay requires a completed run")
    start = entry_start if entry_start is not None else timestamp(status["started_at"])
    end = entry_end if entry_end is not None else timestamp(status["updated_at"])
    with closing(sqlite3.connect((logs / "operations.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        charges = list(db.execute("SELECT op,finished,cost FROM attempts WHERE cost IS NOT NULL"))

    def spent(at):
        return round(sum(cost for _, finished, cost in charges if finished is not None and finished <= at), 6)

    fees = Counter()
    for operation, _, fee in charges:
        fees[operation] += fee
    higher = tree["higher_is_better"]
    seen, failures, improvements = set(), Counter(), []
    duplicates, observed_vectors, successful = 0, 0, 0
    duplicate_fees = failed_fees = 0.0
    best = None
    nodes = (n for n in tree["nodes"] if n["step"] and n.get("finished_at"))
    for node in sorted(nodes, key=lambda n: (timestamp(n["finished_at"]), n["step"])):
        if node["failed"] or node["score"] is None or not node["predictions_ok"]:
            failures[node.get("error_type") or "contract"] += 1
            failed_fees += fees[node["id"]]
            continue
        successful += 1
        path = core / "runs" / node["id"] / "out/val_predictions.csv"
        if path.is_file():
            with path.open(newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                next(reader)
                signature = hashlib.sha256(json.dumps(sorted(reader), separators=(",", ":")).encode()).digest()
            observed_vectors += 1
            if signature in seen:
                duplicates += 1
                duplicate_fees += fees[node["id"]]
            seen.add(signature)
        if best is None or (node["score"] > best if higher else node["score"] < best):
            best = node["score"]
            t = timestamp(node["finished_at"])
            improvements.append(dict(node=node["id"], step=node["step"], seconds=round(t - start, 1),
                                     score=best, settled=spent(t)))

    control = json.loads((core / "report/run_summary.json").read_text())["control"]["cost_cap"]
    curve = control["cost_curve"]
    fraction = cfg["control"]["adaptive"]["patience_fraction"]
    observed = []
    for redirect in (False, True):
        policy = Patience(fraction)
        events = []
        for point in sorted(curve, key=lambda p: (p["elapsed_secs"], p["nodes"])):
            event = policy.observe(point, higher=higher, min_gain=cfg["search"]["min_gain"],
                                   cost_limit=control["limit"], time_limit=cfg["run"]["time_limit_seconds"],
                                   parallel=cfg["resources"]["parallel"], redirect=redirect)
            if event:
                events.append(event)
        observed.append(events)
    costs = recompute_course(core)
    last = improvements[-1] if improvements else None
    releases = [json.loads(line) for line in (logs / "control.jsonl").read_text().splitlines() if line.strip()]
    plateau = next((r for r in releases if r["event"] == "validation_plateau"), None)
    candidate = build_config(Path(__file__).resolve().parents[2] / "configs/course_final_19cny.yaml", environ={})
    rule = CostCapRule(candidate["control"]["cost_cap"])
    warnings = []
    for event in releases:
        if event["event"] not in ("cost_warning", "cost_limit"):
            continue
        state = SimpleNamespace(cost=event["cost"], nodes_total=event["nodes"], active_tasks=0)
        decision = rule.evaluate(state, stop_on_projection=False)
        warnings.append(dict(observed=event["event"], settled=state.cost,
                             previous_stop=event.get("finished"), candidate_stop=decision.allow))
    return dict(job=job.name, stop=status["stop_reason"], wall_seconds=round(end - start, 1),
                clock_origin="entry" if entry_start is not None else "core",
                successful=successful, failed=dict(failures), fees_of_failed_nodes=round(failed_fees, 6),
                retained_validation_vectors=observed_vectors, repeated_vectors=duplicates,
                fees_of_repeat_vectors=round(duplicate_fees, 6), strict_single_improvements=improvements,
                seconds_after_best=round(end - start - last["seconds"], 1) if last else None,
                settled_after_best=round(costs["recorded_cost"] - last["settled"], 6) if last else None,
                seconds_after_plateau=round(end - timestamp(plateau["ts"]), 1) if plateau else None,
                settled_after_plateau=round(costs["recorded_cost"] - spent(timestamp(plateau["ts"])), 6) if plateau else None,
                charged=costs, replayed_cost_events=warnings, stop_policy_signals=observed[0],
                redirect_policy_signals=observed[1], completed_curve_points=len(curve))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="course workspace's timestamped job directory")
    parser.add_argument("--entry-start", type=float, help="Unix seconds before entering course_ui.sh")
    parser.add_argument("--entry-end", type=float, help="Unix seconds when course_ui.sh returned")
    args = parser.parse_args()
    print(json.dumps(replay(args.job, args.entry_start, args.entry_end), indent=2))
