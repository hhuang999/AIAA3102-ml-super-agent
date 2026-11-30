"""Compare deployable course candidates using only the controller's validation split."""

import numpy as np

from .final import (_load_prob_sidecar, greedy_weights, member_sizes, validation_halves)


def gains_ok(scores, base, maximize, minimum):
    gain = (np.asarray(scores) - np.asarray(base)) * (1 if maximize else -1)
    return bool(np.all(gain >= -1e-12) and np.any(gain > minimum))


class Scores:
    def __init__(self, spec, predictions, strategy):
        self.spec = spec
        self.predictions = predictions
        self.fmt = {"strategy": strategy}
        self.secondary = None
        self.positions = spec.truth.index

    def pair(self, weights, rows):
        pos = self.positions.get_indexer(rows)
        active = [(self.predictions[i][pos], w) for i, w in enumerate(weights) if w > 0]
        if self.fmt["strategy"] == "string_vote":
            # Equal totals go to the first participating member that voted for the label.
            labels = np.stack([v for v, _ in active])
            totals = np.zeros(labels.shape, dtype=float)
            for values, weight in active:
                totals += (labels == values) * weight
            pred = labels[totals.argmax(axis=0), np.arange(len(pos))]
        else:
            pred = sum(v * w for v, w in active) / sum(w for _, w in active)
            if self.fmt["strategy"] == "prob_argmax":
                pred = np.asarray(self.spec.classes)[pred.argmax(axis=1)]
        return self.spec.score_values(self.spec.truth.iloc[pos].to_numpy(), pred), None


def probabilities(candidate, spec):
    if not (candidate.verification or {}).get("probabilities_verified"):
        return None
    loaded = _load_prob_sidecar(candidate.out_dir, spec.columns[0], list(spec.truth.index),
                                spec.test_ids, list(spec.classes), literal=True)
    return None if loaded is None else loaded[0].to_numpy()


def choose(candidates, fmt, cfg, info, spec):
    halves = validation_halves(spec)
    rows = list(spec.truth.index)
    best = candidates[0]
    single = [(best, 1.)]
    if not halves or len(rows) < cfg["min_validation_rows"]:
        info["reason"] = "insufficient comparable validation blocks"
        return single, info
    raw = [spec.predictions(c.out_dir / "val_predictions.csv", rows, ordered=False) for c in candidates]
    direct = Scores(spec, raw, fmt["strategy"])
    baseline = [direct.pair([1], ids)[0] for ids in halves]
    single_score = direct.pair([1], rows)[0]
    direction = 1 if spec.maximize else -1
    routes = [(candidates, direct, fmt)]
    if not spec.probability:
        peers = [(c, p) for c in candidates if (p := probabilities(c, spec)) is not None]
        if len(peers) >= 2 and peers[0][0] is best:
            soft = {**fmt, "strategy": "prob_argmax", "prob_cols": list(spec.classes)}
            routes.append(([c for c, _ in peers], Scores(spec, [p for _, p in peers], "prob_argmax"), soft))
    winner = None
    info.update(metric=spec.metric, validation={"score": single_score, "rows": len(rows),
                "single_half_scores": baseline})
    for peers, scorer, format_used in routes:
        n = len(peers)
        for method in [*member_sizes(n), "greedy"]:
            if method == "greedy":
                if getattr(spec, "split_kind", "") in ("time", "temporal"):
                    continue
                def fit(ids):
                    return greedy_weights(scorer, n, ids, int(cfg["greedy_rounds"]), spec.maximize)
            else:
                def fit(ids):
                    return [1. / method if i < method else 0. for i in range(n)]
            scores = [scorer.pair(fit(halves[1-i]), part)[0] for i, part in enumerate(halves)]
            w = fit(rows)
            score = scorer.pair(w, rows)[0]
            accepted = (sum(v > 0 for v in w) >= 2 and
                        gains_ok(scores, baseline, spec.maximize, cfg["min_gain"]) and
                        direction * (score - single_score) >= -1e-12)
            name = f"{format_used['strategy']}_{method}"
            info["candidates"].append(dict(method=name, half_scores=scores, full_score=score, accepted=accepted))
            key = (direction * np.mean(scores), direction * score)
            if accepted and (winner is None or key > winner[0]):
                winner = (key, name, [(c, v) for c, v in zip(peers, w) if v], format_used, score)
    if winner is None:
        info["reason"] = "no combination passed both validation blocks against the submitted single"
        return single, info
    _, name, members, selected_format, score = winner
    info.update(kind="ensemble", method=name, _selected_format=selected_format,
                reason="validated against the champion's submitted predictions")
    info["validation"]["score"] = score
    return members, info


def retain_complement(ctx, ranked, size):
    """Only a duplicate in the published pool can lose its seat to a proven complement."""
    from .final import Candidate

    spec = ctx.task_spec
    available = [n for n in ranked if n.has_artifacts and (n.artifact_verification or {}).get("passed")]
    pool = available[:size]
    if len(available) <= size or spec.probability:
        return pool
    halves = validation_halves(spec)
    if not halves:
        return pool
    rows = list(spec.truth.index)
    def read(n):
        out = ctx.executor.run_dir(n.id) / "out"
        hard = spec.predictions(out / "val_predictions.csv", rows, ordered=False)
        c = Candidate(0, n.id, n.score, out, verification=n.artifact_verification)
        soft = probabilities(c, spec)
        # A present but invalid/unverified sidecar cannot establish an exact duplicate.
        return hard, soft, (out / "val_probabilities.csv").exists()

    data = [read(n) for n in pool]
    duplicate = None
    for i in range(len(pool)-1, 0, -1):
        hard, soft, present = data[i]
        if any(np.array_equal(hard, h) and present == p and
               (not present or (soft is not None and s is not None and np.array_equal(soft, s)))
               for h, s, p in data[:i]):
            duplicate = i
            break
    champion, probs, _ = data[0]
    if duplicate is None or probs is None:
        return pool
    blocks = [spec.truth.index.get_indexer(ids) for ids in halves]
    truth = spec.truth.to_numpy()
    base = [spec.score_values(truth[b], champion[b]) for b in blocks]
    best_gain = None
    for n in available[size:]:
        _, other, _ = read(n)
        if other is None:
            continue
        pred = np.asarray(spec.classes)[(probs + other).argmax(axis=1)]
        partial = [spec.score_values(truth[b], pred[b]) for b in blocks]
        gain = (spec.score_values(truth, pred) - pool[0].score) * (1 if spec.maximize else -1)
        if gain >= -1e-12 and gains_ok(partial, base, spec.maximize, ctx.cfg["final"]["min_gain"]):
            if best_gain is None or gain > best_gain:
                pool[duplicate], best_gain = n, gain
    return pool
