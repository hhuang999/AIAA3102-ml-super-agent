"""Compare two frozen course entry points on a fresh holdout from one labelled training CSV."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-repo", required=True, type=Path)
    parser.add_argument("--training-csv", required=True, type=Path)
    parser.add_argument("--target", default="label")
    parser.add_argument("--ignore-column", action="append", default=[])
    parser.add_argument("--workspace", required=True, type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    raw = workspace / "customer_classification"
    raw.mkdir()
    df = pd.read_csv(args.training_csv).drop(columns=args.ignore_column)
    x, y = df.drop(columns=args.target), df[args.target]
    groups = pd.util.hash_pandas_object(x, index=False)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=1201).split(x, y, groups))
    val, held = folds[0][1], folds[1][1]
    fit = sorted(set(range(len(df))) - set(val) - set(held))
    df.iloc[fit].to_csv(raw / "train.csv", index=False)
    df.iloc[val].to_csv(raw / "val.csv", index=False)
    x.iloc[held].to_csv(raw / "test.csv", index=False)
    (raw / "README.md").write_text(
        f"Predict the {args.target} column from the other measurements. The primary metric is macro F1. "
        "Training and validation contain labels. Predict all rows of the unlabeled test split.", encoding="utf8")
    frozen = {}
    reports = {}
    for name, repo in (("reference", args.reference_repo.resolve()), ("upgrade", Path(__file__).resolve().parents[3])):
        jobs = workspace / name
        command = ["bash", "adapter/scripts/course_ui.sh", "--folder", str(raw), "--workspace", str(jobs),
                   "--core-config", "core/configs/course_final_19cny.yaml", "--yes", "--no-evaluate",
                   "--max-steps", "2", "--parallel", "2", "--num-cpus", "4", "--num-gpus", "0",
                   "--time-limit-secs", "420"]
        env = dict(os.environ, SUPERAGENT_PYTHON=sys.executable, PYTHONPATH=f"{repo}/core:{repo}/adapter")
        start = time.monotonic()
        with (workspace / f"{name}.log").open("w") as log:
            subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        wall = time.monotonic() - start
        job, = (jobs / raw.name).iterdir()
        run = job / "run"
        status = json.loads((run / "core/status.json").read_text())
        assert status["status"] == "success" and status["num_ok_nodes"] == 2, status
        source = json.loads((run / "delivery/final/source.json").read_text())
        assert source["metric"] == "f1_macro"
        dest = workspace / f"{name}-package"
        shutil.copytree(run / "delivery", dest)
        inputs = workspace / f"{name}-inputs"
        inputs.mkdir()
        for file in ("val_features.csv", "test.csv", "sample_predictions.csv"):
            shutil.copyfile(job / "task/data" / file, inputs / file)
        ledger = json.loads(subprocess.check_output(
            [sys.executable, "-m", "superagent_adapter.cli", "cost", "--course", "--core-output", str(run / "core")],
            cwd=repo, env=env))
        assert ledger["matches"] and ledger["exposure"] <= 19
        replay = workspace / f"{name}-reloaded"
        replay_env = {k: env[k] for k in ("PATH", "LANG", "LD_LIBRARY_PATH") if k in env}
        replay_env.update(TMPDIR="/tmp", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        isolated = ["bwrap", "--unshare-net", "--ro-bind", "/", "/", "--dev", "/dev",
                    "--proc", "/proc", "--tmpfs", "/tmp", "--bind", str(workspace), str(workspace),
                    "--tmpfs", str(jobs), "--tmpfs", str(raw), "--"]
        with (workspace / f"{name}-replay.log").open("w") as log:
            subprocess.run([*isolated, sys.executable, str(dest / "predict.py"), "--data-dir", str(inputs),
                            "--output-dir", str(replay)], cwd=workspace, env=replay_env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        content = (dest / "predictions.csv").read_bytes()
        assert content == (replay / "predictions.csv").read_bytes()
        prediction = pd.read_csv(dest / "predictions.csv")
        template = pd.read_csv(inputs / "sample_predictions.csv")
        assert list(prediction) == list(template) and prediction.iloc[:, 0].equals(template.iloc[:, 0])
        assert len(prediction) == len(held) and prediction.iloc[:, 0].is_unique
        frozen[name] = prediction[args.target]
        reports[name] = {"validation": source["validation"]["score"], "node": source["node_id"],
                         "known_cny": ledger["recorded_cost"], "reserve_cny": ledger["risk_reserve"],
                         "wall_seconds": round(wall, 2), "identical_replay_rows": len(prediction),
                         "prediction_sha256": hashlib.sha256(content).hexdigest()}
    for name, pred in frozen.items():
        reports[name]["held_macro_f1"] = f1_score(y.iloc[held], pred, average="macro", zero_division=0)
    result = {"seed": 1201, "rows": [len(fit), len(val), len(held)], "runs": reports}
    (workspace / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
