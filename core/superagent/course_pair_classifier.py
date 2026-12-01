"""Fine-tune a joint encoder for a binary classification task with two text fields."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


PRETRAINED_ENCODER = None
BATCH_SIZE = 24


def table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def calibration_partition(frame, labels):
    """Keep comparisons connected by any shared item in the same partition."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.arange(len(frame))
    items = pd.concat([frame[c].str.strip().str.casefold() for c in frame], ignore_index=True)
    keys, unique = pd.factorize(items)
    a, b = keys.reshape(2, -1)
    graph = coo_matrix((np.ones(len(rows)), (a, b)), shape=(len(unique), len(unique)))
    groups = connected_components(graph, directed=False)[1][a]
    if len(np.unique(groups)) >= 12:
        splitter = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42)
        fit, held = next(splitter.split(rows, groups=groups))
        if len(fit) >= len(rows) / 2 and len(held) >= 32 and len(np.unique(labels[fit])) == 2:
            return fit, held
    return rows, rows[:0]


def tokens(tokenizer, frame, device, reverse=False):
    first, second = frame.columns[::-1] if reverse else frame.columns
    return tokenizer(frame[first].tolist(), frame[second].tolist(), padding=True,
                     max_length=96, truncation=True, pad_to_multiple_of=8, return_tensors="pt").to(device)


def scores(model, tokenizer, frame, device, reverse=False):
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(frame), BATCH_SIZE):
            batch = tokens(tokenizer, frame.iloc[start:start + BATCH_SIZE], device, reverse)
            parts.append(model(**batch).logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(parts) if parts else np.empty(0)


def use_reversed_order(forward, reverse, labels):
    """Require the orientation correction to help on held training comparisons."""
    first = (forward > .5) == labels
    pooled = ((forward + 1 - reverse) / 2 > .5) == labels
    return int(pooled.sum()) - int(first.sum()) > math.sqrt(np.count_nonzero(pooled != first))


def fit(data, model_dir, device):
    identifier, target = table(data / "sample_predictions.csv").columns
    train = table(data / "train.csv")
    smoke = os.environ.get("SUPERAGENT_SMOKE") == "1"
    if smoke:
        train = pd.concat([train.drop_duplicates(target), train.sample(min(198, len(train)), random_state=42)])
        train = train.drop_duplicates(identifier)
    features = train.drop(columns=[identifier, target])
    classes, y = np.unique(train[target], return_inverse=True)
    if len(classes) != 2 or len(features.columns) != 2:
        raise ValueError("The paired classifier requires two text features and two training classes")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_ENCODER, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_ENCODER, num_labels=2, local_files_only=True,
    ).to(device)
    fit_rows, held = calibration_partition(features, y)
    all_rows = np.arange(len(y))
    epochs = 1 if smoke else 4
    calibrate_after = 1 if smoke else 2
    steps = sum(math.ceil(len(fit_rows if epoch < calibrate_after else all_rows) / BATCH_SIZE)
                for epoch in range(epochs))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    deadline = float(os.environ.get("SUPERAGENT_TRAIN_UNTIL", "inf"))
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dual_order = False
    for epoch in range(epochs):
        start = time.monotonic()
        order = rng.permutation(fit_rows if epoch < calibrate_after else all_rows)
        model.train()
        for pos in range(0, len(order), BATCH_SIZE):
            idx = order[pos:pos + BATCH_SIZE]
            batch = tokens(tokenizer, features.iloc[idx], device)
            target_ids = torch.as_tensor(y[idx], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch, labels=target_ids).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        if epoch + 1 == calibrate_after and len(held):
            forward = scores(model, tokenizer, features.iloc[held], device)
            reverse = scores(model, tokenizer, features.iloc[held], device, reverse=True)
            dual_order = bool(use_reversed_order(forward, reverse, y[held]))
            print(f"Training-only order check on {len(held)} held rows: use reverse={dual_order}", flush=True)
        elapsed = time.monotonic() - start
        print(f"Epoch {epoch + 1}, {len(order)} comparisons, {elapsed:.1f}s", flush=True)
        if time.monotonic() + elapsed * len(all_rows) / len(order) >= deadline:
            break
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    recipe = dict(columns=list(features), classes=classes.tolist(), id=identifier, target=target, dual_order=dual_order)
    (model_dir / "pair.json").write_text(json.dumps(recipe), encoding="utf-8")
    weights = sorted(p.name for p in model_dir.glob("*.safetensors"))
    (model_dir / "inference.json").write_text(json.dumps(dict(version=1, weight_files=weights)), encoding="utf-8")


def predict(model_dir, data, output, device):
    recipe = json.loads((model_dir / "pair.json").read_text(encoding="utf-8"))
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)
    identifier, classes = recipe["id"], np.asarray(recipe["classes"])
    for source, name, sidecar in (("val_features.csv", "val_predictions.csv", "val_probabilities.csv"),
                                  ("test.csv", "predictions.csv", "test_probabilities.csv")):
        rows = table(data / source)
        if source == "test.csv":
            rows = rows.set_index(identifier).loc[table(data / "sample_predictions.csv")[identifier]].reset_index()
        x = rows[recipe["columns"]]
        probability = scores(model, tokenizer, x, device)
        if recipe["dual_order"]:
            probability = (probability + 1 - scores(model, tokenizer, x, device, reverse=True)) / 2
        labels = classes[(probability > .5).astype(int)]
        pd.DataFrame({identifier: rows[identifier], recipe["target"]: labels}).to_csv(output / name, index=False)
        if identifier not in classes:
            pd.DataFrame({identifier: rows[identifier], classes[0]: 1 - probability, classes[1]: probability}).to_csv(
                output / sidecar, index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path("out/model"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.predict_only:
        fit(args.data_dir, args.model_dir, device)
    predict(args.model_dir, args.data_dir, args.output_dir, device)
