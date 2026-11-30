"""Exercise the installed server command and independently replay the collected package."""
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(os.name != "posix", reason="course server entry is a Bash launcher")
@pytest.mark.parametrize("modality", ["tabular", "text", "image"])
def test_server_entry_offline(tmp_path, modality):
    root = tmp_path / "anonymous"
    root.mkdir()
    if modality == "image":
        from PIL import Image
        for split, count in (("train", 15), ("test", 6)):
            for i in range(count):
                label = ("01", "1", "z")[i % 3]
                location = root / split / label if split == "train" else root / split
                location.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), (72*(i % 3), 4*i, 32)).save(location / f"x{i}.png")
        (root / "README.md").write_text("Classify images. Designated metric: Macro-F1.")
    else:
        for split, count in (("train", 50), ("val", 20), ("test", 10)):
            with (root / f"{split}.csv").open("w", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["feature", "target"])
                for i in range(count):
                    x = ("first option " if i % 2 else "second option ") * 6 if modality == "text" else i % 2
                    writer.writerow([x, i % 2])
    env = {**os.environ, "SUPERAGENT_PYTHON": sys.executable, "SUPERAGENT_API_KEY": "",
           "OPENAI_API_KEY": "", "DEEPSEEK_API_KEY": "", "HF_HUB_OFFLINE": "1"}
    cmd = ["bash", "adapter/scripts/course_ui.sh", "--folder", str(root),
           "--core-config", str(REPO / "core/configs/course_final_19cny.yaml"), "--seed", "42", "--yes",
           "--workspace", str(tmp_path / "jobs"), "--num-gpus", "0", "--num-cpus", "2",
           "--parallel", "1", "--max-steps", "1", "--time-limit-secs", "150"]
    result = subprocess.run(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=170)
    jobs = list((tmp_path / "jobs").glob("*/*"))
    detail = (jobs[0] / "run/adapter/core.stderr.log") if jobs else None
    assert result.returncode == 0, result.stdout + result.stderr + (detail.read_text()[-3000:] if detail and detail.exists() else "")
    job, = jobs
    logs = job / "run/core/logs"
    control = yaml.safe_load((logs / "config_used.yaml").read_text())["control"]
    assert control["controller"] == "adaptive"
    assert control["adaptive"]["limit_plateau_priority"]
    cap = control["cost_cap"]
    assert (cap["ordinary_limit"], cap["limit"] * cap["warn_fraction"], cap["limit"]) == (14, 19, 20)
    mode = json.loads((logs / "course_mode.json").read_text())
    assert mode["local_only"] and not mode["api_configured"]
    receipt_path, = (job / "run/core/runs").glob("*/artifact_verification.json")
    receipt = json.loads(receipt_path.read_text())
    assert receipt["passed"] and receipt["probabilities_verified"]
    assert {"val_probabilities.csv", "test_probabilities.csv"} <= set(receipt["predictions_sha256"])
    delivery = job / "run/delivery"
    # The committed Core bundle and the deliverable can coexist even when the data
    # disk has no room for a second copy of the weights.
    member_artifact, = delivery.glob("final/members/*/artifacts/pipeline.joblib")
    committed = job / "run/core" / member_artifact.relative_to(delivery)
    assert member_artifact.samefile(committed)
    assert (delivery / "best/artifacts/pipeline.joblib").samefile(committed)
    package = tmp_path / "detached"
    shutil.copytree(delivery, package)
    evidence = json.loads((job / "run/adapter/evidence.json").read_text())
    assert evidence["collection"]["valid_solution"]
    assert evidence["collection"]["inference_only_verified"] is True
    receipt = json.loads(next((package / "final/members").glob("*/artifact_verification.json")).read_text())
    assert receipt["passed"] and receipt["reloaded_predictions_match"] and receipt["corrupt_weights_rejected"]
    ledger_path = package / "operations.sqlite"
    assert ledger_path.is_file()
    with closing(sqlite3.connect(ledger_path)) as ledger:
        assert ledger.execute("SELECT count(*) FROM attempts").fetchone() == (0,)
    data = tmp_path / "public"
    data.mkdir()
    for name in ("val.csv", "test.csv"):
        with (job / "task/data" / name).open() as src, (data / name).open("w", newline="") as dst:
            rows = csv.DictReader(src)
            columns = [c for c in rows.fieldnames if c != evidence["task"]["target"]]
            writer = csv.DictWriter(dst, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    for src in (job / "task/data").glob("*sample*.csv"):
        shutil.copyfile(src, data / src.name)
    if modality == "image":
        for split in ("val", "test"):
            shutil.copytree(job / "task/data/assets" / split, data / "assets" / split)
    shutil.rmtree(job)
    for member in (package / "final/members").iterdir():
        subprocess.run([sys.executable, member / "solution.py", "--predict-only", "--model-dir",
                        member / "artifacts", "--data-dir", data, "--output-dir", member],
                       cwd=package, check=True, timeout=60)
    subprocess.run([sys.executable, package / "final/combine.py"], cwd=package, check=True, timeout=30)
    final_pred = package / "final/predictions.csv"
    if (package / "restore_submission.py").exists():
        dst = package / "restored.csv"
        subprocess.run([sys.executable, package / "restore_submission.py", final_pred, dst], cwd=package, check=True)
        final_pred = dst
    assert final_pred.read_bytes() == (package / "predictions.csv").read_bytes()
