"""Compare fixed pair classifiers on unseen item groups from one labelled training CSV."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from superagent.course_challengers import PairedTextDifference, load_pair_embedder, pair_embedding_difference


def item_groups(features):
    corpus = pd.concat([column.str.strip().str.casefold() for _, column in features.items()], ignore_index=True)
    keys, items = pd.factorize(corpus)
    ends = keys.reshape(2, -1)
    graph = coo_matrix((np.ones(len(features)), ends), shape=(len(items), len(items)))
    return connected_components(graph, directed=False)[1][ends[0]]


def encoder_predictions(model_path, tokenizer, left, right, y, fit, held, seed, batch_size, epochs, *, swap=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=2, local_files_only=True,
    ).cuda()
    optimizer = AdamW(model.parameters(), lr=2e-5)
    steps = int(np.ceil(len(fit) / batch_size)) * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    def tokens(idx, reverse):
        a = np.where(reverse, right[idx], left[idx])
        b = np.where(reverse, left[idx], right[idx])
        return tokenizer(a.tolist(), b.tolist(), padding=True, truncation=True, max_length=96,
                         pad_to_multiple_of=8, return_tensors="pt").to("cuda")

    model.train()
    for _ in range(epochs):
        order = rng.permutation(fit)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            reverse = rng.random(len(idx)) < .5 if swap else False
            optimizer.zero_grad(set_to_none=True)
            target = torch.as_tensor(np.where(reverse, 1 - y[idx], y[idx]), dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                loss = model(**tokens(idx, reverse), labels=target).loss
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
    parser.add_argument("--swap-ablation", action="store_true",
                        help="Compare fixed-seed training with and without random pair reversal")
    parser.add_argument("--frozen-embedding", action="store_true",
                        help="Compare last-token embeddings from an independently applied frozen model")
    parser.add_argument("--disjoint-folds", action="store_true",
                        help="Evaluate each comparison group exactly once")
    args = parser.parse_args()
    df = pd.read_csv(args.train_csv, dtype=str, keep_default_na=False, usecols=[*args.fields, args.target])
    features = df[args.fields]
    classes, y = np.unique(df[args.target], return_inverse=True)
    if len(classes) != 2 or not torch.cuda.is_available():
        parser.error("this experiment requires a binary task and CUDA")
    groups = item_groups(features)
    left, right = (features[c].to_numpy() for c in args.fields)
    if args.frozen_embedding:
        start = time.monotonic()
        embeddings = pair_embedding_difference(left, right, load_pair_embedder(args.local_model))
        embedding_seconds = time.monotonic() - start
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.local_model, local_files_only=True)
    splits = (StratifiedGroupKFold(n_splits=args.splits, shuffle=True, random_state=1201)
              if args.disjoint_folds else GroupShuffleSplit(n_splits=args.splits, test_size=.2, random_state=1201))
    for split, (fit, held) in enumerate(splits.split(features, y, groups)):
        rng = np.random.default_rng(1201 + split)
        fit = rng.permutation(fit)[:args.max_fit_rows]
        start = time.monotonic()
        lexical = PairedTextDifference().fit(features.iloc[fit], pd.Series(y[fit]))
        linear = lexical.classifier.predict_proba(lexical._matrix(features.iloc[held]))[:, 1]
        timing = {"tfidf": time.monotonic() - start}
        results = {"tfidf": linear}
        if args.frozen_embedding:
            start = time.monotonic()
            ranker = make_pipeline(StandardScaler(with_mean=False),
                                   LogisticRegression(C=0.01, fit_intercept=False, max_iter=400))
            dense = ranker.fit(embeddings[fit], y[fit]).predict_proba(embeddings[held])[:, 1]
            results.update(embedding=dense, embedding_tfidf=(dense + linear) / 2)
            timing.update(embedding_all_rows=embedding_seconds, embedding_head=time.monotonic() - start)
            print(json.dumps(dict(split=split, fit_rows=len(fit), held_rows=len(held), seconds=timing,
                                  models={key: evaluate(p, linear, y[held], groups[held])
                                          for key, p in results.items()})), flush=True)
            continue
        arms = (("42", 42, False), ("swap", 42, True)) if args.swap_ablation else (
            ("42", 42, False), ("203", 203, False),
        )
        for name, seed, swap in arms:
            start = time.monotonic()
            forward, both = encoder_predictions(args.local_model, tokenizer, left, right, y, fit, held, seed,
                                               args.batch_size, args.epochs, swap=swap)
            results[f"forward_{name}"] = forward
            results[f"both_{name}"] = both
            timing[f"encoder_{name}"] = time.monotonic() - start
        if args.swap_ablation:
            results["baseline_tfidf"] = (results["both_42"] + linear) / 2
            results["swap_tfidf"] = (results["both_swap"] + linear) / 2
        else:
            results["seed_mean"] = (results["both_42"] + results["both_203"]) / 2
            results["seed_mean_tfidf"] = (results["seed_mean"] + linear) / 2
        reference = results["both_42"]
        print(json.dumps(dict(split=split, fit_rows=len(fit), held_rows=len(held), held_groups=len(set(groups[held])),
                              seconds=timing, models={key: evaluate(p, reference, y[held], groups[held])
                                                      for key, p in results.items()})), flush=True)


if __name__ == "__main__":
    main()
