import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from superagent import course_baseline
from superagent.course_challengers import standalone_source
from superagent.operators import GenOutcome, Operators, course_draft_recipes
from helpers import make_ctx


BASELINE = Path(course_baseline.__file__).read_text(encoding="utf-8")


def test_training_schema_handles_dirty_numbers_short_text_and_repeated_phrases():
    rows = 800
    frame = pd.DataFrame({
        "number": ["sensor error", *map(str, range(1, rows))],
        "short": [f"ticket about {i}" for i in range(rows)],
        "repeat": [f"an often repeated message about {i % 72}" for i in range(rows)],
        "level": ["junior staff", "senior staff"] * (rows // 2),
        "empty": [" "] * rows,
    })
    assert course_baseline.feature_columns(frame) == (["number"], ["level", "empty"], ["short", "repeat"])


def context_with_table(tmp_path, frame, classes=("0", "1")):
    ctx = make_ctx(tmp_path)
    ctx.task_spec = SimpleNamespace(columns=["id", "label"], classes=classes)
    (ctx.task_dir / "baseline.py").write_text(BASELINE, encoding="utf-8")
    if "label" not in frame:
        frame = frame.assign(label=[classes[i % len(classes)] for i in range(len(frame))])
    frame.to_csv(ctx.paths.prepared / "train.csv", index=False)
    return ctx


def test_local_draft_claims_respect_initial_reservations(tmp_path):
    ctx = context_with_table(tmp_path, pd.DataFrame({"x": range(100)}))
    assert course_draft_recipes(ctx) == ("baseline", "histogram_boosting")
    ctx.flags["initial_course_drafts"] = {"baseline"}
    ops = Operators(ctx)
    assert ops.generate("draft", ctx.tree.root).details["course_recipe"] == "histogram_boosting"
    ctx._local.course_draft = "baseline"
    assert ops.generate("draft", ctx.tree.root).node.code == BASELINE
    assert ctx.flags["course_drafts_claimed"] == {"baseline", "histogram_boosting"}


def test_custom_baseline_still_runs_exact_user_source(tmp_path):
    ctx = context_with_table(tmp_path, pd.DataFrame({"x": range(100)}))
    (ctx.task_dir / "baseline.py").write_text("print('custom')\n", encoding="utf-8")
    assert course_draft_recipes(ctx) == ()
    candidate = Operators(ctx).generate("draft", ctx.tree.root)
    assert candidate.node.code == "print('custom')\n" and candidate.details["codegen"] == "supplied_baseline"


@pytest.mark.parametrize("frame", [pd.DataFrame({"x": range(80), "label": ["0"] * 80}),
                                    pd.DataFrame({"x": ["only value"] * 80})])
def test_insufficient_training_variation_preserves_only_the_baseline(tmp_path, frame):
    ctx = context_with_table(tmp_path, frame)
    assert course_draft_recipes(ctx) == ("baseline",)


@pytest.mark.parametrize("available", [False, True])
def test_native_categorical_draft_requires_categorical_signal_and_dependency(tmp_path, monkeypatch, available):
    ctx = context_with_table(tmp_path, pd.DataFrame({"amount": range(100), "town": ["east", "west"] * 50}))
    monkeypatch.setattr("superagent.operators.find_spec", lambda name: object() if available else None)
    recipes = course_draft_recipes(ctx)
    assert recipes == (("baseline", "categorical_tree_blend", "histogram_boosting") if available
                       else ("baseline", "histogram_boosting"))


@pytest.mark.parametrize(("field_count", "class_count", "has_challenger"), [(2, 2, True), (1, 2, False), (2, 3, False)])
def test_paired_challenger_uses_shape_not_task_names(tmp_path, field_count, class_count, has_challenger):
    frame = pd.DataFrame({f"field{j}": [f"quick note {i}" for i in range(80)] for j in range(field_count)})
    ctx = context_with_table(tmp_path, frame, [str(i) for i in range(class_count)])
    assert ("paired_text_difference" in course_draft_recipes(ctx)) == has_challenger


def test_cached_pair_classifier_uses_shared_items_and_the_correct_weights(tmp_path, monkeypatch):
    items = [f"short writing number {i}" for i in range(100)]
    frame = pd.DataFrame({"one": items, "two": items[1:] + items[:1]})
    ctx = context_with_table(tmp_path, frame)
    monkeypatch.setattr(ctx, "resources", lambda: SimpleNamespace(num_gpus=1))
    ctx.catalog_entries = [{"id": "text_deberta_v3_base_finetune", "sandbox_path": "/assets/joint"},
                           {"id": "text_qwen3_embedding_features", "sandbox_path": "/assets/semantic"}]
    assert course_draft_recipes(ctx) == ("baseline", "paired_cross_encoder", "paired_text_embedding_blend")
    source = Operators(ctx).draft(ctx.tree.root, "paired_cross_encoder").node.code
    assert "PRETRAINED_ENCODER = '/assets/joint'" in source
    assert "/assets/semantic" not in source


def test_pair_calibration_keeps_items_together_and_requires_a_paired_improvement():
    import numpy as np
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from superagent.course_pair_classifier import calibration_partition, use_reversed_order

    first = [f"{i}a" for i in range(60)] * 4
    second = [f"{i}b" for i in range(60)] * 4
    frame = pd.DataFrame({"a": first + second, "b": second + first})
    y = np.r_[np.ones(len(first)), np.zeros(len(second))]
    fit, held = calibration_partition(frame, y)
    assert len(held) >= 32
    assert set(frame.iloc[fit].to_numpy().ravel()).isdisjoint(frame.iloc[held].to_numpy().ravel())
    assert use_reversed_order(np.full(len(y), .51), 1 - y, y)
    assert not use_reversed_order(y, y, y)


def test_item_offsets_follow_comparison_direction_and_preserve_cold_start():
    from superagent.course_challengers import PairedTextDifference

    model = PairedTextDifference()
    frame = pd.DataFrame({"a": ["first text", "second text"] * 12, "b": ["second text", "first text"] * 12})
    model.fit(frame, pd.Series(["won", "lost"] * 12))
    assert model.item_offsets["first text"] > 0 > model.item_offsets["second text"]
    cold = pd.DataFrame({"a": ["new writing", "another phrase"], "b": ["different story", "also new"]})
    assert list(model.predict(cold)) == list(model.classifier.predict(model._matrix(cold)))


def test_recoverable_draft_signatures_include_actual_recipe_and_assigned_hypothesis(tmp_path, monkeypatch):
    ctx = context_with_table(tmp_path, pd.DataFrame({"x": range(100)}))
    signatures = []
    ctx.gateway = SimpleNamespace(ledger=SimpleNamespace(
        claim=lambda sig: signatures.append(sig) or str(len(signatures)), get=lambda *args: None,
        state=lambda *args: None,
    ))
    ops = Operators(ctx)
    monkeypatch.setattr(ops, "_generate", lambda *args: GenOutcome(None, "draft"))
    for recipe, hypothesis in (("baseline", None), ("histogram_boosting", None), ("generated", "first"),
                               ("generated", "second"), ("generated", "first")):
        ctx._local.course_draft = recipe
        ctx._local.selected_hypothesis = hypothesis
        ops.generate("draft", ctx.tree.root)
    assert len(set(signatures)) == 4
    assert signatures[2] == signatures[4]


@pytest.mark.parametrize("recipe", ["histogram_boosting", "paired_text_difference", "categorical_tree_blend"])
def test_challenger_script_reloads_without_training_or_repository(tmp_path, recipe):
    data = tmp_path / "data"
    data.mkdir()
    labels = ["low", "high"] * 50
    a = ["bright message" if y == "high" else "plain phrase" for y in labels]
    b = ["plain phrase" if y == "high" else "bright message" for y in labels]
    features = {"left": a, "right": b} if recipe == "paired_text_difference" else {"value": range(100), "group": a}
    train = pd.DataFrame({"id": [f"row{i}" for i in range(100)], **features, "label": labels})
    if recipe == "categorical_tree_blend":
        pytest.importorskip("catboost")
        train.loc[::3, "group"] = "third"
        train.loc[::3, "label"] = "middle"
        labels = train["label"].tolist()
        train["sparse_group"] = ["x", ""] * 50
    train.to_csv(data / "train.csv", index=False)
    val = train.iloc[:10].drop(columns="label")
    if recipe == "categorical_tree_blend":
        val = val.assign(sparse_group="previously unseen")
    val.to_csv(data / "val_features.csv", index=False)
    val.to_csv(data / "test.csv", index=False)
    order = val["id"].iloc[::-1].tolist()
    pd.DataFrame({"id": order, "label": ""}).to_csv(data / "sample_predictions.csv", index=False)
    source = tmp_path / "solution.py"
    source.write_text(standalone_source(BASELINE, recipe), encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    cmd = [sys.executable, "-I", str(source)]
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    (data / "train.csv").unlink()
    subprocess.run([*cmd, "--predict-only", "--output-dir", "replay"], cwd=tmp_path, env=env, check=True)
    for filename in ("predictions.csv", "val_predictions.csv"):
        assert (tmp_path / "out" / filename).read_bytes() == (tmp_path / "replay" / filename).read_bytes()
    preds = pd.read_csv(tmp_path / "replay" / "predictions.csv")
    assert preds["id"].tolist() == order
    assert preds["label"].tolist() == list(reversed(labels[:10]))
