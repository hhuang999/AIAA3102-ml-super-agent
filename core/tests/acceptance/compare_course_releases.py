"""Compare two frozen course entry points on a fresh holdout from one labelled training CSV."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold


def replay_isolated(package, inputs, replay, log, *, hidden, gpu=None):
    """Run the packaged predictor without mounting the host root or archived predictions."""
    if replay.exists():
        raise FileExistsError(replay)
    runtime = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64", "/sbin") if Path(p).exists()]
    for prefix in (Path(sys.base_prefix), Path(sys.prefix)):
        if prefix in {Path("/"), Path.home()}:
            raise ValueError("Replaying requires a dedicated Python environment")
        if not any(prefix.is_relative_to(root) for root in runtime):
            runtime.append(prefix)
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--chdir", "/tmp"]
    for root in runtime:
        if root.is_symlink():
            cmd.extend(["--symlink", os.readlink(root), str(root)])
        else:
            cmd.extend(["--ro-bind", str(root), str(root)])
    for name in ("/etc/ld.so.cache", "/etc/localtime"):
        if Path(name).is_file():
            cmd.extend(["--ro-bind", name, name])
    if gpu:
        from superagent.isolation import _nvidia_devices, _NVIDIA_CTRL_DEVICES
        devices = _nvidia_devices([gpu], "PCI_BUS_ID")
        if not devices and not Path("/dev/dxg").exists():
            raise ValueError(f"GPU device unavailable for replay: {gpu}")
        for path in [*map(Path, _NVIDIA_CTRL_DEVICES), *devices]:
            if path.exists():
                cmd.extend(["--dev-bind", str(path), str(path)])

    files = ["predict.py", "runtime"]
    if (package / "final").is_dir():
        files.extend(["final/source.json", "final/combine.py"])
        source = json.loads((package / "final/source.json").read_text())
        names = [m["dir"] for m in source["members"]]
        if any(not name or name in {".", ".."} or Path(name).name != name for name in names):
            raise ValueError("Invalid frozen member directory")
        members = [f"final/members/{name}" for name in names]
    else:
        members = ["best"]
    for member in members:
        files.extend([f"{member}/solution.py", f"{member}/artifacts"])
    for name in files:
        source = (package / name).resolve(strict=True)
        if not source.is_relative_to(package.resolve()):
            raise ValueError(f"Frozen member outside package: {name}")
        cmd.extend(["--ro-bind", str(source), f"/package/{name}"])
    for name in ("test.csv", "val_features.csv", "sample_predictions.csv"):
        cmd.extend(["--ro-bind", str(inputs / name), f"/inputs/{name}"])

    # Check the negative controls in the very namespace that performs inference.
    probe = ("import os, pathlib, sys\n"
             "visible = [p for p in sys.argv[1:] if pathlib.Path(p).exists()]\n"
             "if visible: raise RuntimeError(f'Unexpected replay inputs: {visible}')\n"
             "os.execv(sys.executable, [sys.executable, '/package/predict.py', "
             "'--data-dir', '/inputs', '--output-dir', '/output/reloaded'])")
    hidden = [str(Path(path).resolve()) for path in hidden] + ["/package/predictions.csv", "/inputs/train.csv"]
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": "/tmp", "HOME": "/tmp", "USER": "agent",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu or "",
           "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"}
    with tempfile.TemporaryDirectory(dir=replay.parent) as temp:
        with log.open("w") as stream:
            argv = [*cmd, "--bind", temp, "/output", "--", sys.executable, "-I", "-c", probe, *hidden]
            log.with_suffix(".command.json").write_text(json.dumps({"argv": argv, "env": env}, indent=2))
            subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1800)
        (Path(temp) / "reloaded").rename(replay)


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
        replay_isolated(dest, inputs, replay, workspace / f"{name}-replay.log",
                        hidden=[workspace, repo, args.reference_repo, args.training_csv])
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
