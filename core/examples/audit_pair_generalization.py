"""Compare fixed pair classifiers on unseen item groups from one labelled training CSV."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from superagent.course_challengers import PairedTextDifference


def item_groups(features):
    corpus = pd.concat([column.str.strip().str.casefold() for _, column in features.items()], ignore_index=True)
    keys, items = pd.factorize(corpus)
    ends = keys.reshape(2, -1)
    graph = coo_matrix((np.ones(len(features)), ends), shape=(len(items), len(items)))
    return connected_components(graph, directed=False)[1][ends[0]]


def encoder_predictions(model_path, tokenizer, left, right, y, fit, held, seed, batch_size, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=2, local_files_only=True, attn_implementation="sdpa",
    ).cuda()
    optimizer = AdamW(model.parameters(), lr=2e-5)
    steps = int(np.ceil(len(fit) / batch_size)) * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    def tokens(idx, reverse):
        a, b = (right, left) if reverse else (left, right)
        return tokenizer(a[idx].tolist(), b[idx].tolist(), padding=True, truncation=True, max_length=96,
                         pad_to_multiple_of=8, return_tensors="pt").to("cuda")

    model.train()
    for _ in range(epochs):
        order = rng.permutation(fit)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            target = torch.as_tensor(y[idx], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                loss = model(**tokens(idx, False), labels=target).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
    model.eval()
    probabilities = []
    for reverse in (False, True):
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            scores = [
                model(**tokens(held[start:start + batch_size], reverse)).logits.float().softmax(-1)[:, 1].cpu().numpy()
                for start in range(0, len(held), batch_size)
            ]
        probabilities.append(np.concatenate(scores))
    forward, reversed_order = probabilities
    return forward, (forward + 1 - reversed_order) / 2


def evaluate(probability, reference, y, groups):
    correct = (probability > .5) == y
    before = (reference > .5) == y
    delta = correct.astype(int) - before.astype(int)
    _, group = np.unique(groups, return_inverse=True)
    effects = np.bincount(group, weights=delta)
    sizes = np.bincount(group)
    rng = np.random.default_rng(1201)
    samples = rng.integers(len(sizes), size=(2000, len(sizes)))
    interval = np.quantile(effects[samples].sum(axis=1) / sizes[samples].sum(axis=1), [.025, .975])
    return dict(correct=int(correct.sum()), accuracy=float(correct.mean()),
                corrected=int((delta == 1).sum()), broken=int((delta == -1).sum()),
                paired_group_interval=interval.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--fields", nargs=2, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--local-model", required=True)
    parser.add_argument("--splits", type=int, default=2)
    parser.add_argument("--max-fit-rows", type=int, default=2800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    df = pd.read_csv(args.train_csv, dtype=str, keep_default_na=False, usecols=[*args.fields, args.target])
    features = df[args.fields]
    classes, y = np.unique(df[args.target], return_inverse=True)
    if len(classes) != 2 or not torch.cuda.is_available():
        parser.error("this experiment requires a binary task and CUDA")
    tokenizer = AutoTokenizer.from_pretrained(args.local_model, local_files_only=True)
    groups = item_groups(features)
    left, right = (features[c].to_numpy() for c in args.fields)
    splits = GroupShuffleSplit(n_splits=args.splits, test_size=.2, random_state=1201)
    for split, (fit, held) in enumerate(splits.split(features, y, groups)):
        rng = np.random.default_rng(1201 + split)
        fit = rng.permutation(fit)[:args.max_fit_rows]
        start = time.monotonic()
        lexical = PairedTextDifference().fit(features.iloc[fit], pd.Series(y[fit]))
        linear = lexical.classifier.predict_proba(lexical._matrix(features.iloc[held]))[:, 1]
        timing = {"tfidf": time.monotonic() - start}
        results = {"tfidf": linear}
        for seed in (42, 203):
            start = time.monotonic()
            forward, both = encoder_predictions(args.local_model, tokenizer, left, right, y, fit, held, seed,
                                               args.batch_size, args.epochs)
            results[f"forward_{seed}"] = forward
            results[f"both_{seed}"] = both
            timing[f"encoder_{seed}"] = time.monotonic() - start
        results["seed_mean"] = (results["both_42"] + results["both_203"]) / 2
        results["seed_mean_tfidf"] = (results["seed_mean"] + linear) / 2
        reference = results["both_42"]
        print(json.dumps(dict(split=split, fit_rows=len(fit), held_rows=len(held), held_groups=len(set(groups[held])),
                              seconds=timing, models={key: evaluate(p, reference, y[held], groups[held])
                                                      for key, p in results.items()})), flush=True)


if __name__ == "__main__":
    main()
