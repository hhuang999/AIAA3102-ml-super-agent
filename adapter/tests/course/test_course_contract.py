"""Small course-boundary fixtures. No model requests or test labels enter selection."""
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from PIL import Image

from superagent_adapter.course import interactive
from superagent_adapter.course.back.collect import evaluate_final
from superagent_adapter.course.common import digest, evaluate_rows, read_csv, read_json, valid_score, write_csv, write_json
from superagent_adapter.course.front.prepare import prepare_task, verify_inputs
from superagent_adapter.course.front.scan import scan_folder
from superagent_adapter.course.front.spec_writer import build_spec, heuristic_draft, llm_prompt


@pytest.mark.parametrize("labeled_test", [False, True])
def test_image_task_contract_and_frozen_score(tmp_path, labeled_test):
    root = tmp_path / "anonymous"
    for label in ("01", "1", "z"):
        for i in range(5):
            p = root / "train" / label / f"row{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (3, 3), (20 * i, 80, 0)).save(p)
    for i, label in enumerate(("01", "01", "1", "z")):
        p = root / "test" / (label if labeled_test else "") / f"source_{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (3, 3)).save(p)
    (root / "README.md").write_text("Classify each image. Designated metric: Macro-F1.")
    (root / "answers.json").write_text('{"secret":"NO_MODEL_SHOULD_SEE_17"}')
    profile = scan_folder(root)
    draft = heuristic_draft(profile)
    spec, issues = build_spec(draft, profile)
    assert not issues
    assert "NO_MODEL_SHOULD_SEE" not in llm_prompt(profile, draft)
    with patch.object(interactive, "CoreModelWriter", side_effect=AssertionError("unneeded paid call")):
        assert interactive.write_spec_draft(interactive.Page(say=lambda _: None), profile,
                                            interactive.build_parser().parse_args([]), tmp_path)[1] is None
    assert spec["classes"] == ["01", "1", "z"] and spec["metric"] == "macro_f1"
    write_json(tmp_path / "spec.json", spec)
    task, private, run = (tmp_path / name for name in ("task", "private", "run"))
    prepare_task(tmp_path / "spec.json", root, task, private)
    m = verify_inputs(task, private)
    contract = yaml.safe_load((task / "task.yaml").read_text())
    assert contract["metric"] == "macro_f1" and m["policy"]["validation"]["adapter_resplits"]
    _, rows = read_csv(task / "data/test.csv")
    assert all(set(row) == {"id", "file"} and Path(row["file"]).parts[:2] == ("assets", "test")
               and "source_" not in row["file"] for row in rows)
    assert (private / "test_labels.csv").exists() is labeled_test
    assert (m["private_labels_sha256"] is not None) is labeled_test
    (run / "adapter").mkdir(parents=True)
    if not labeled_test:
        with pytest.raises(ValueError, match="no final test labels"):
            evaluate_final(task, private, run)
        return

    (run / "delivery").mkdir(parents=True)
    prediction = run / "delivery/predictions.csv"
    write_csv(prediction, ["id", "label"], [{"id": row["id"], "label": "01"} for row in rows])
    from superagent_adapter.course.submission import restore
    internal = prediction.with_name("model_predictions.csv")
    prediction.rename(internal)
    restore(internal, prediction, read_json(private / "submission_map.json"))
    assert {r["id"] for r in read_csv(prediction)[1]} == {"01/source_0.png", "01/source_1.png", "1/source_2.png", "z/source_3.png"}
    collection = {"valid_solution": True, "final_choice": "final", "files_sha256": {"predictions.csv": digest(prediction), "model_predictions.csv": digest(internal)}}
    write_json(run / "adapter/collection.json", collection)
    write_json(run / "adapter/evidence.json", {"evaluation": {"status": "not_requested"}, "collection": collection,
        "provenance": {"task_manifest_sha256": digest(private / "manifest.json"), "execution_kind": "fixture"}})
    score = evaluate_final(task, private, run)["evaluation"]
    assert score["metric"] == "macro_f1" and score["test_score"] == pytest.approx(2 / 9)
    assert "test_accuracy" not in score  # Accuracy would be 1/2.
    evidence = read_json(run / "adapter/evidence.json")
    evidence["evaluation"] = {"status": "not_requested"}
    write_json(run / "adapter/evidence.json", evidence)
    assert evaluate_final(task, private, run)["evaluation"] == score


def test_log_loss_direction_and_range():
    loss = evaluate_rows({"x": (0.99, 0.01)}, {"x": "b"}, ["a", "b"], "log_loss")
    assert valid_score(loss, "log_loss") and loss > 4
    assert not valid_score(loss, "accuracy")


def test_explicit_template_restores_id_column_order_and_values(tmp_path):
    from superagent_adapter.course.submission import restore
    source = tmp_path / "raw"
    source.mkdir()
    train = [{"sample_id": f"row{i}", "x": i, "label": str(i % 2)} for i in range(10)]
    write_csv(source / "train.csv", ["sample_id", "x", "label"], train)
    write_csv(source / "test.csv", ["sample_id", "x"], [{"sample_id": "02", "x": 2}, {"sample_id": "1", "x": 4}])
    write_csv(source / "sample_submission.csv", ["sample_id", "answer"],
              [{"sample_id": "1", "answer": 0}, {"sample_id": "02", "answer": 0}])
    profile = scan_folder(source)
    spec, problems = build_spec(heuristic_draft(profile), profile)
    assert not problems and spec["id_column"] == "sample_id"
    write_json(tmp_path / "spec.json", spec)
    prepare_task(tmp_path / "spec.json", source, tmp_path / "task", tmp_path / "private")
    verify_inputs(tmp_path / "task", tmp_path / "private")
    assert read_csv(tmp_path / "task/data/test.csv")[0] == ["id", "x"]
    canonical, submitted = tmp_path / "model.csv", tmp_path / "predictions.csv"
    write_csv(canonical, ["id", "label"], [{"id": "02", "label": "0"}, {"id": "1", "label": "1"}])
    restore(canonical, submitted, read_json(tmp_path / "private/submission_map.json"))
    assert read_csv(submitted) == (["sample_id", "answer"], [{"sample_id": "1", "answer": "1"}, {"sample_id": "02", "answer": "0"}])


@pytest.mark.parametrize("unsupported", ["balanced accuracy", "ROC-AUC"])
def test_known_unsupported_designation_stops_before_model(tmp_path, unsupported):
    source = tmp_path / "raw"
    source.mkdir()
    write_csv(source / "train.csv", ["x", "label"], [{"x": i, "label": i % 2} for i in range(6)])
    write_csv(source / "test.csv", ["x"], [{"x": 0}])
    (source / "README.md").write_text("Train using cross entropy. Designated metric: " + unsupported + ".")
    profile = scan_folder(source)
    with patch.object(interactive, "CoreModelWriter", side_effect=AssertionError("unneeded paid call")):
        draft, writer = interactive.write_spec_draft(interactive.Page(say=lambda _: None), profile,
                                                      interactive.build_parser().parse_args([]), tmp_path)
    assert writer is None
    spec, issues = build_spec(draft, profile)
    assert issues and unsupported.lower() in spec["metric"]
    assert any("Unsupported designated metric" in issue for issue in issues)
