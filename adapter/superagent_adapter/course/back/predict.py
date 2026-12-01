"""Reload a collected course model using only unlabeled inputs and package files."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check_order(predictions, sample):
    with predictions.open(encoding="utf-8-sig", newline="") as pred, sample.open(encoding="utf-8-sig", newline="") as ref:
        actual, expected = csv.reader(pred), csv.reader(ref)
        if next(actual) != next(expected):
            raise ValueError("Prediction columns differ from the supplied template")
        ids = [row[0] for row in actual]
        if len(set(ids)) != len(ids) or ids != [row[0] for row in expected]:
            raise ValueError("Prediction IDs or row order differ from the supplied template")


def run_member(source, inputs, dest, runtime):
    # Use a fresh working directory without archived predictions. The sealed
    # package stays unchanged if a member writes next to its model weights.
    with tempfile.TemporaryDirectory(dir=inputs.parent) as working:
        work = Path(working)
        shutil.copyfile(source / "solution.py", work / "solution.py")
        shutil.copytree(source / "artifacts", work / "model")
        shutil.copytree(inputs, work / "data")
        (work / "out").mkdir()
        env = {**os.environ, "PYTHONPATH": str(runtime), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "solution.py", "--predict-only", "--model-dir", str(work / "model"),
                        "--data-dir", str(work / "data"), "--output-dir", str(work / "out")], cwd=work, env=env, check=True)
        predictions = work / "out/predictions.csv"
        check_order(predictions, inputs / "sample_predictions.csv")
        dest.mkdir(parents=True)
        shutil.copyfile(predictions, dest / "predictions.csv")
        probabilities = work / "out/test_probabilities.csv"
        if probabilities.is_file():
            shutil.copyfile(probabilities, dest / probabilities.name)


def predict(package, data, output):
    if output.exists() or output.is_relative_to(package):
        raise ValueError("Choose a new output directory outside the collected package")
    with tempfile.TemporaryDirectory(prefix="course-predict-") as temp:
        stage = Path(temp)
        inputs = stage / "data"
        inputs.mkdir()
        for name in ("val_features.csv", "test.csv", "sample_predictions.csv"):
            shutil.copyfile(data / name, inputs / name)
        combine = stage / "combine"
        if (package / "final").exists():
            spec = json.loads((package / "final/source.json").read_text(encoding="utf-8"))
            combine.mkdir()
            shutil.copyfile(package / "final/combine.py", combine / "combine.py")
            shutil.copyfile(package / "final/source.json", combine / "source.json")
            for member in spec["members"]:
                name = member["dir"]
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("Invalid member directory")
                run_member(package / "final/members" / name, inputs, combine / "members" / name, package / "runtime")
            subprocess.run([sys.executable, "combine.py"], cwd=combine, check=True)
        else:
            run_member(package / "best", inputs, combine, package / "runtime")
        check_order(combine / "predictions.csv", inputs / "sample_predictions.csv")
        output.mkdir(parents=True)
        shutil.copyfile(combine / "predictions.csv", output / "predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    predict(Path(__file__).resolve().parent, args.data_dir.resolve(), args.output_dir.resolve())
