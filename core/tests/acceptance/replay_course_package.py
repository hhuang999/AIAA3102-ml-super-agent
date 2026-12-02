"""Regenerate predictions in a fresh namespace, with only frozen weights, code and inference inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

from compare_course_releases import replay_isolated
from superagent_adapter.course.common import validate_predictions


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--gpu", help="one physical NVIDIA GPU UUID for inference")
    args = parser.parse_args()
    job = args.job.resolve(strict=True)
    work = args.workspace.resolve()
    if work.is_relative_to(job):
        parser.error("use a fresh workspace outside the original job")
    work.mkdir(parents=True, exist_ok=False)
    package, data = job / "run/delivery", job / "task/data"
    spec = json.loads((job / "private/manifest.json").read_text())["task"]
    original, sample = package / "predictions.csv", data / "sample_predictions.csv"
    result = {"metric": spec["metric"]["name"], "identical_predictions": False, "identical_bytes": False}
    start = time.monotonic()
    try:
        validate_predictions(original, sample, spec["target"], spec["classes"])
        expected = rows(original)
        template = rows(sample)
        if expected[0] != template[0] or [r[0] for r in expected[1:]] != [r[0] for r in template[1:]]:
            raise ValueError("prediction columns or ID order differ from the template")
        replay_isolated(package, data, work / "output", work / "replay.log",
                        hidden=[job, job / "private", job / "run/core/runs", original, data / "train.csv"],
                        gpu=args.gpu)
        actual = work / "output/predictions.csv"
        validate_predictions(actual, sample, spec["target"], spec["classes"])
        result.update(rows=len(expected)-1, columns=expected[0], ids_in_order=True,
                      identical_predictions=rows(actual) == expected,
                      original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                      replay_sha256=hashlib.sha256(actual.read_bytes()).hexdigest())
        result["identical_bytes"] = result["original_sha256"] == result["replay_sha256"]
        if not result["identical_predictions"] or not result["identical_bytes"]:
            raise ValueError("frozen replay differs from the original prediction")
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - start, 2)
        (work / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
