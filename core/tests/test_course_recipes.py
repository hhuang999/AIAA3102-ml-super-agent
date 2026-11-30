"""Repository recipes must actually replay without access to train or external validation labels."""
import shutil
import subprocess
import sys

import pandas as pd
import pytest
import yaml
from PIL import Image

from superagent.artifacts import same_predictions
from superagent.catalog import render_recipe
from superagent.codegen import solution_error
from superagent.contract import load_spec
from superagent.inputs import build_task_facts, prepare_inputs


@pytest.mark.parametrize("modality", ["tabular", "text", "image"])
def test_recipe_feature_only_replay(tmp_path, modality):
    raw = tmp_path / "raw"
    raw.mkdir()
    classes = ["01", "1", "two"]
    col = "file" if modality == "image" else "feature"
    splits = {}
    for split, label, n in (("train", True, 15), ("validation", True, 6), ("test", False, 3)):
        rows = []
        for i in range(n):
            value = str(i % 3) if modality == "tabular" else ("short text " + classes[i % 3]) * 3
            if modality == "image":
                value = split + "-" + str(i) + ".png"
                Image.new("RGB", (4, 5), (i % 3 * 100, 0, 0)).save(raw / value)
            row = {"id": split + str(i), col: value}
            if label:
                row["target"] = classes[i % 3]
            rows.append(row)
        name = split + ".csv"
        pd.DataFrame(rows).to_csv(raw / name, index=False)
        splits[split] = {"format": "csv", "path": name, "id": "id", "features": [col],
                         "file_features": [col] if modality == "image" else []}
        if split == "train":
            splits[split]["label"] = "target"
    pd.DataFrame({"id": ["test0", "test1", "test2"], "target": ""}).to_csv(raw / "sample.csv", index=False)
    (tmp_path / "task.yaml").write_text(yaml.safe_dump({
        "version": 1, "metric": "macro_f1", "course_contract": True, "classes": classes, "sample": "sample.csv",
        "validation": {"format": "csv", "path": "validation.csv", "id": "id", "label": "target"},
        "input_bindings": splits,
    }))
    spec = load_spec(tmp_path, raw)
    from superagent.config import build_config
    views = tmp_path / "views"
    manifest, _ = prepare_inputs(tmp_path, raw, spec, views, profile_config=build_config()["profiler"])
    assert "target" not in pd.read_csv(views / "training/validation.csv").columns
    assert not (views / "inference/train.csv").exists()
    facts = build_task_facts(spec, manifest, {}, None)
    script = tmp_path / "solution.py"
    script.write_text(render_recipe(facts, 42, modality), encoding="utf-8")
    assert solution_error(script.read_text(encoding="utf-8")) is None
    shutil.copytree(views / "training", tmp_path / "data")
    subprocess.run([sys.executable, str(script)], cwd=tmp_path, check=True, timeout=90)
    out = tmp_path / "out"
    replay = tmp_path / "reloaded"
    subprocess.run([sys.executable, str(script), "--predict-only", "--data-dir", str(views / "inference"),
                    "--model-dir", str(out / "model"), "--output-dir", str(replay)], check=True, timeout=90)
    assert same_predictions(out, replay, False)
    assert same_predictions(out, replay, True, ("val_probabilities.csv", "test_probabilities.csv"))
    assert 0 <= spec.grade(replay) <= 1
    assert spec.score_values(classes, ["01", "01", "two"]) == pytest.approx(5 / 9)


def test_course_catalog_skips_warmup_and_mounts_pinned_weights(tmp_path):
    import hashlib
    import json
    from types import SimpleNamespace
    from superagent.catalog import course_entries
    snapshot = tmp_path / "cache/snapshot"
    snapshot.mkdir(parents=True)
    payload = snapshot / "weights.bin"
    payload.write_bytes(b"pinned")
    sha = hashlib.sha256(payload.read_bytes()).hexdigest()
    (snapshot.parent / "manifest.json").write_text(json.dumps({"entries": [
        {"id": "pinned", "fit_reload_ok": True}, {"id": "warm", "state": "forward_ok"}]}))
    logs = tmp_path / "logs"
    logs.mkdir()
    entry = {"library": "scikit-learn", "modality": "text", "pretrained": True, "example": snapshot.as_posix()}
    ctx = SimpleNamespace(cfg={"pretrained": {"local_dir": str(snapshot.parent)}},
        catalog_entries=[{**entry, "id": "pinned", "snapshot": str(snapshot), "weight_hashes": {payload.name: sha}},
                         {**entry, "id": "warm"}],
        paths=SimpleNamespace(root=tmp_path, logs=logs), executor=SimpleNamespace(isolation=SimpleNamespace(assets={})))
    assert [e["id"] for e in course_entries(ctx)] == ["pinned"]
    mount = ctx.executor.isolation.assets["/method_assets/pinned"]
    assert (mount / payload.name).read_bytes() == payload.read_bytes()
    assert json.loads((logs / "method_readiness.json").read_text())["warm"]["ready"] is False
