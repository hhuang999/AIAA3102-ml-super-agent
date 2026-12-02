"""Wind down a capped search after sustained validation stagnation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np


def top_three_vote(ctx, finished_node_id, as_of_step):
    """Score one fixed validation vote when a newly completed model enters the top three."""
    spec = ctx.task_spec
    if (spec is None or not ctx.cfg["final"]["allow_ensemble"]
            or not ctx.cfg["ensemble"]["enabled"]):
        return None
    with ctx.tree.lock:
        members = ctx.tree.top_list[:min(3, ctx.cfg["ensemble"]["max_candidates"])]
        if any(n.step is None or n.step > as_of_step for n in members):
            return None
        voters = [n.id for n in members]
    if len(voters) != 3 or finished_node_id not in voters:
        return None
    try:
        predictions = [
            spec.predictions(ctx.executor.run_dir(node_id) / "out/val_predictions.csv", spec.truth.index, ordered=False)
            for node_id in voters
        ]
    except (OSError, ValueError) as exc:
        logging.getLogger("superagent").warning("validation vote unavailable: %s", exc)
        return None
    if spec.probability:
        return spec.score_validation(np.mean(predictions, axis=0))
    first, second, third = predictions
    # A three-way tie goes to the single-model incumbent.
    return spec.score_validation(np.where(second == third, second, first))


@dataclass
class Patience:
    """Feed only completed observations, in wall-clock order. A zero fraction disables stopping."""

    fraction: float
    best_single: float | None = None
    best_vote: float | None = None
    last_progress: dict | None = None
    window_start: dict | None = None
    latest_elapsed: float = -1.0
    latest_step: int = -1
    closed: dict | None = None

    def observe(self, point, *, higher, min_gain, cost_limit, time_limit, parallel, redirect=False):
        single = point["best_score"]
        if (not self.fraction or self.closed or single is None or point["nodes"] < self.latest_step
                or point["elapsed_secs"] < self.latest_elapsed):
            return
        self.latest_elapsed = point["elapsed_secs"]
        self.latest_step = point["nodes"]
        direction = 1 if higher else -1
        single_gain = self.best_single is None or direction * (single - self.best_single) > min_gain
        vote = point.get("top_three_vote")
        vote_gain = (vote is not None and direction * (vote - single) > min_gain and
                     (self.best_vote is None or direction * (vote - self.best_vote) > min_gain))
        if single_gain:
            self.best_single = single
        if vote_gain:
            self.best_vote = vote
        if single_gain or vote_gain:
            self.last_progress = dict(point)
            self.window_start = self.last_progress
            return
        anchor = self.window_start
        steps = point["nodes"] - anchor["nodes"]
        spent = point["cost"] - anchor["cost"]
        elapsed = point["elapsed_secs"] - anchor["elapsed_secs"]
        if (steps >= 2 * parallel and
                (elapsed >= self.fraction * time_limit or
                 (cost_limit > 0 and spent >= self.fraction * cost_limit))):
            event = {"last_progress": self.last_progress, "window_start": anchor, "at_stop": dict(point),
                     "completed_since_progress": steps, "cost_since_progress": spent,
                     "seconds_since_progress": elapsed, "patience_fraction": self.fraction}
            if redirect:
                self.window_start = dict(point)
            else:
                self.closed = event
            return event
