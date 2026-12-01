"""Inspect independent historical dispatch snapshots from a SuperAgent course archive."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tarfile

import yaml


def observations(archive):
    wanted = {"config_used.yaml", "search_tree.json", "decisions.jsonl"}
    logs = defaultdict(dict)
    with tarfile.open(archive, mode="r|gz", bufsize=1024 * 1024) as source:
        for member in source:
            path = Path(member.name)
            if not member.isfile() or path.name not in wanted or path.parts[-5:-4] != ("tasks",):
                continue
            if path.parts[-3:-1] != ("core", "logs"):
                continue
            file = source.extractfile(member)
            if path.name == "decisions.jsonl":
                data = [json.loads(line) for line in file if line.strip()]
            elif path.name == "config_used.yaml":
                data = yaml.safe_load(file)
            else:
                data = json.load(file)
            logs[path.parts[-4]][path.name] = data
    if not logs or any(set(records) != wanted for records in logs.values()):
        raise ValueError("Archive is missing course dispatch, configuration or search-tree logs")
    return logs


def compare(records):
    tree = records["search_tree.json"]
    sign = 1 if tree["higher_is_better"] else -1
    nodes = {n["id"]: n for n in tree["nodes"]}
    minimum = max(2, records["config_used.yaml"]["resources"]["parallel"])
    changes = []
    refinements = 0
    # Decisions are written on completion. The deadline is fixed and the publication
    # reserve can only grow, so usable seconds decrease in admission order.
    admissions = [d for d in records["decisions.jsonl"] if d.get("details", {}).get("admission", {}).get("selected")]
    admissions.sort(key=lambda d: -d["details"]["admission"]["available_seconds"])
    explore_every = records["config_used.yaml"]["control"]["adaptive"]["explore_every"]
    for turn, decision in enumerate(admissions, start=1):
        evidence = decision.get("details", {}).get("admission", {})
        selected = evidence.get("selected")
        if not selected or selected["action"] != "refine":
            continue
        refinements += 1
        if turn % explore_every == 0:
            continue
        alternatives = evidence.get("alternatives", [])
        # An offered parent at step k certifies that the ordered tree had committed steps 1..k.
        cutoff = max(nodes[o["parent"]]["step"] for o in [selected, *alternatives])
        visible = [n for n in nodes.values() if n["step"] <= cutoff and n["score"] is not None]
        incumbent = max(sign * n["score"] for n in visible)
        gains = [n["parent_gain"] for n in visible if n["kind"] in ("borrow", "refine", "retrospect")
                 and n["parent_gain"] is not None and n["parent_gain"] > 0]
        if len(gains) < minimum or incumbent - sign * selected["parent_score"] <= max(gains):
            continue
        alternative = next((o for o in alternatives if o["action"] == "refine"
                            and incumbent - sign * o["parent_score"] <= max(gains)), None)
        if alternative is not None:
            changes.append({
                "decision": decision["seq"], "visible_through_step": cutoff,
                "admission_turn": turn,
                "original_parent_score": selected["parent_score"], "alternative_parent_score": alternative["parent_score"],
                "largest_observed_edit_gain": max(gains),
            })
    return {"refine_decisions": refinements, "logged_feasible_alternatives_within_reach": changes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps({task: compare(log) for task, log in observations(args.archive).items()}, indent=2))
