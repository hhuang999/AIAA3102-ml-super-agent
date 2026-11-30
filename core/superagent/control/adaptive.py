"""Deadline-aware admission of explicit competing trial actions."""

import ast
import hashlib
import logging
from functools import lru_cache
import math
import statistics
import threading
import time
from dataclasses import dataclass

from .base import Controller, ControlLog, Decision
from .rules import CostCapRule
from ..training import progress_available
from ..scheduling import branch_plateau, synthesis_conditions
from ..textfmt import trajectory_nodes

log = logging.getLogger("superagent")


def quantile(values, q):
    return sorted(values)[math.ceil(q * len(values)) - 1]


@lru_cache(maxsize=256)
def code_signature(code):
    try:
        canonical = ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        canonical = code
    return hashlib.sha256(canonical.encode()).hexdigest()


@lru_cache(maxsize=256)
def method_shape(code):
    """A hint only: changing a literal or hyperparameter can still be informative."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code_signature(code)
    for expr in ast.walk(tree):
        if isinstance(expr, ast.Constant):
            expr.value = type(expr.value).__name__
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


@dataclass
class Offer:
    parent: object
    action: str
    reason: str
    seconds: float
    execution: float
    value: float
    fee: float = 0.0
    permit: str | None = None
    plateau_best_id: str | None = None

    def record(self):
        return dict(
            parent=self.parent.id,
            action=self.action,
            reason=self.reason,
            parent_score=self.parent.score,
            parent_gain=self.parent.parent_gain,
            complementarity=self.parent.complementarity,
            predicted_seconds=round(self.seconds, 2),
            execution_seconds=round(self.execution, 2),
            estimated_fee=round(self.fee, 6),
            budget_permission=self.permit or "ordinary",
            priority=round(self.value, 6),
        )


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    parent_id: str
    action: str
    hypothesis: str
    source: str
    local: bool
    as_of_seq: int
    evidence_ids: tuple[str, ...] = ()
    target: str | None = None
    expected_seconds: float = 0.0
    expected_sends: int = 0
    method_id: str | None = None


@dataclass(frozen=True)
class Snapshot:
    as_of_seq: int
    facts: tuple[dict, ...]
    tried: frozenset[str]
    repairable: str | None
    incumbent: float | None
    api_available: bool
    dispatched: int
    resumable: frozenset[str]


def rank_proposals(snapshot, drafts, config, maximize):
    """Make deterministic decisions from committed observations and current leases."""
    from dataclasses import replace

    from ..llm.ledger import fingerprint

    search = config["search"]
    policy = config["control"]["adaptive"]
    threshold = search["min_gain"]
    direction = 1 if maximize else -1
    facts = snapshot.facts
    rejected = []
    scored = []
    children = {}
    for row in facts:
        children.setdefault(row["parent_id"], []).append(row)
    parents = sorted(
        (row for row in facts if row.get("score_verified")),
        key=lambda row: (-direction * row["score"], row["operation_id"]),
    )
    strength = {row["node_id"]: 1 / (1 + index * .12) for index, row in enumerate(parents)}

    def add(prop, reason, tier=2):
        record = {"proposal_id": prop.proposal_id, "parent_id": prop.parent_id, "action": prop.action, "reason": reason}
        if prop.proposal_id in snapshot.tried:
            rejected.append({**record, "reason": "duplicate_or_already_tried"})
            return
        if not prop.local and not snapshot.api_available:
            rejected.append({**record, "reason": "api_route_unavailable"})
            return
        samples = [r for r in facts if r["action"] == prop.action and r["method"] == (prop.method_id or prop.source)
                   and r.get("status") != "cancelled"][-20:]
        complete = [r["seconds"] for r in samples if r.get("deliverable")]
        timeouts = [r["seconds"] for r in samples if (r.get("reason") or "").startswith("timeout")]
        seconds = prop.expected_seconds or float(policy["initial_script_seconds"]) + float(policy["initial_other_seconds"])
        if complete:
            seconds = statistics.median(complete)
        if timeouts:
            seconds = max(seconds, max(timeouts))
        probability = (1 + len(complete)) / (2 + len(samples))
        merit = .2 + strength.get(prop.parent_id, .5) + .4 / (1 + len(children.get(prop.parent_id, ())))
        priority = merit * probability / max(seconds, 1)
        prop = replace(prop, expected_seconds=seconds)
        scored.append((tier, -priority, prop.expected_sends, prop.proposal_id, prop, {
            **record, "tier": tier, "merit": merit, "completion_probability": probability,
            "estimated_seconds": seconds, "estimated_sends": prop.expected_sends, "priority": priority,
        }))

    for draft in drafts:
        add(draft, "supplied_baseline" if draft.source == "supplied" else "distinct_root_hypothesis",
            -1 if draft.source == "supplied" else 2)

    for row in facts:
        parent = row.get("node_id")
        if not parent or not row.get("source_sha256"):
            continue
        branch_children = children.get(parent, ())
        non_cancelled = [r for r in branch_children if r.get("status") != "cancelled"]
        source = "generated"

        def propose(action, why, tier=2, *, target=None, extra=(), seconds=0, slot=0):
            key = fingerprint([parent, action, target, row.get("trial_id"), row.get("rung"), row["seed"], slot])[:24]
            add(Proposal(key, parent, action, why, source, action == "promote", snapshot.as_of_seq,
                         tuple(dict.fromkeys((row["operation_id"], *extra))), target, seconds,
                         {"promote": 0, "repair": 2}.get(action, 3)), why, tier)

        if not row["deliverable"]:
            if row.get("status") == "cancelled":
                continue
            valuable = snapshot.incumbent is None or row.get("score") is not None and direction * (row["score"] - snapshot.incumbent) > 0
            repairs_all = sum(r["action"] == "repair" for r in branch_children)
            repairs = sum(r["action"] == "repair" for r in non_cancelled)
            if row["action"] == "repair" and not row["score_verified"]:
                continue
            if repairs < search["max_repairs_per_node"] and valuable:
                if row["score_verified"] and parent == snapshot.repairable:
                    propose("repair", "repair isolated inference using the retained verified-score model", 0, target="predict_only", slot=repairs_all)
                elif not row["score_verified"] and snapshot.incumbent is None:
                    propose("repair", "repair the observed training or scoring failure", slot=repairs_all)
            elif (not row["score_verified"] and snapshot.incumbent is not None
                  and row.get("action") == "draft" and row.get("source") == "generated"
                  and repairs < 1):
                propose("repair", "repair a failed generated draft hypothesis once", 2, slot=repairs_all)
            continue
        if len(non_cancelled) >= search["max_refinements_per_node"]:
            continue
        trial = row.get("trial_id")
        comparable = sorted(
            (r for r in facts if trial and r.get("trial_id") == trial and r.get("score_verified")
             and all(r.get(k) == row.get(k) for k in ("split_id", "metric", "source_sha256", "seed", "trial_signature"))
             and progress_available(r.get("checkpoint"))),
            key=lambda r: (r["rung"], r["seq"]),
        )
        levels = {r["rung"]: r for r in comparable}
        past = [r for rung, r in sorted(levels.items()) if rung <= row["rung"]]
        gain = None
        if len(past) > 1 and past[-1]["checkpoint"]["progress"]["optimizer_steps"] > past[-2]["checkpoint"]["progress"]["optimizer_steps"]:
            gain = direction * (past[-1]["score"] - past[-2]["score"])
        cp = row.get("checkpoint") or {}
        trials = [r for r in facts if trial and r.get("trial_id") == trial and r["action"] == "promote"]
        newest = next(reversed(levels), row.get("rung")) == row.get("rung")
        if parent in snapshot.resumable and newest and row["rung"] < policy["max_rung"]:
            extra = tuple(r["operation_id"] for r in past[-2:])
            seconds = cp["next_seconds"] + cp["delivery_seconds"] + 2
            if gain is not None and gain > threshold:
                propose("promote", "verified checkpoint and positive comparable training gain", 1, extra=extra, seconds=seconds)
            elif gain is None and not trials:
                propose("promote", "one probe of the next training rung", 1, extra=extra, seconds=seconds)
            else:
                rejected.append({"parent_id": parent, "action": "promote", "reason": "no_positive_comparable_gain" if gain is not None else "probe_already_attempted"})
        diagnostic = row.get("diagnostic") or {}
        collapsed = diagnostic.get("total", 0) >= 20 and diagnostic.get("truth_classes", 0) > 1 and diagnostic.get("predicted") == 1
        refine_slot = sum(r["action"] == "refine" for r in branch_children)
        if (collapsed and gain is not None and gain <= threshold) or row.get("verified_feature_issue"):
            why = ("test one representation, optimizer or input hypothesis after sustained class collapse"
                   if collapsed else "test a representation that preserves the observed missing information")
            propose("refine", why, 1, extra=tuple(r["operation_id"] for r in past[-2:]), slot=refine_slot)
        else:
            propose("refine", "test a targeted single-model improvement", slot=refine_slot)
        peers = [r for r in facts if r.get("branch_id") == row.get("branch_id") and r.get("gain") is not None
                 and r.get("status") == "completed"][-3:]
        if len(peers) == 3 and all(r["gain"] <= threshold for r in peers):
            retro_slot = sum(r["action"] == "retrospect" for r in branch_children)
            borrow_slot = sum(r["action"] == "borrow" for r in branch_children)
            if not any(r["action"] == "retrospect" for r in non_cancelled):
                propose("retrospect", "change direction after three comparable non-improvements",
                        extra=tuple(r["operation_id"] for r in peers), slot=retro_slot)
            donor = next((r for r in parents if r.get("branch_id") != row.get("branch_id")
                          and r["deliverable"] and direction * (r["score"] - row["score"]) > threshold), None)
            if donor and not any(r["action"] == "borrow" for r in non_cancelled):
                propose("borrow", "adapt a useful method observed on a different branch", 1,
                        extra=(donor["operation_id"],), slot=borrow_slot)
    scored.sort(key=lambda item: item[:4])
    if scored and scored[0][0] > 0 and snapshot.dispatched > 0 and (snapshot.dispatched + 1) % policy["explore_every"] == 0:
        root = next((i for i, offer in enumerate(scored) if offer[4].action == "draft"), None)
        if root is not None:
            scored.insert(0, scored.pop(root))
    return [item[4] for item in scored], [item[5] for item in scored], rejected


class AdaptiveController(Controller):
    name = "adaptive"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.policy = ctx.cfg["control"]["adaptive"]
        self.cost_rule = CostCapRule(ctx.cfg["control"]["cost_cap"])
        self.log = ControlLog(ctx)
        self._lock = threading.Lock()
        self._once = set()
        self._cost_events = {}
        self._cost_curve = []
        self.leases = set()
        self.used_plateau_priority = {}  # branch -> best node at the unsuccessful attempt
        self.scripts = set()
        self.active_shapes = {}
        self.exhausted = set()
        self.turn = 0
        self.censored = []
        self.publish_seconds = []
        self.denials = 0
        self.rejected_reserves = {}
        self.observations = {}
        self.closed_tail_targets = set()

    def _first(self, key: str) -> bool:
        with self._lock:
            if key in self._once:
                return False
            self._once.add(key)
            return True

    def _effective_known_cost(self, state) -> float:
        cost = float(state.cost)
        ledger = getattr(getattr(self.ctx, "gateway", None), "ledger", None)
        if ledger is not None:
            try:
                cost = max(cost, float(ledger.summary().get("known_cost", 0.0) or 0.0))
            except Exception:  # noqa: BLE001
                pass
        return cost

    def on_step_finished(self, state, timing) -> None:
        capped = self.cost_rule.capped_cost(state)
        ledger = getattr(self.ctx.gateway, "ledger", None)
        account = ledger.summary() if getattr(ledger, "ordinary_limit", None) is not None else None
        if account:
            capped = account["known_cost"] * self.cost_rule.rate
        point = {
            "nodes": state.nodes_total,
            "elapsed_secs": round(state.elapsed_secs, 1),
            "cost": round(capped, 6),
            "best_score": state.best_score,
        }
        if account:
            point["risk_reserve"] = round(account["risk_reserve"] * self.cost_rule.rate, 6)
        with self._lock:
            self._cost_curve.append(point)

    def should_finish(self, state) -> Decision:
        rule = self.cost_rule
        if not rule.active:
            return Decision(False)
        if rule.ordinary_limit:
            # SQLite decides each send. A settled warning closes paid work only.
            return Decision(False)
        d = rule.evaluate(state, extra_known_cost=self._effective_known_cost(state))
        if d.reason in ("cost_warning", "cost_limit") and self._first(d.reason):
            outcome_key = "finished" if rule.enforced else "would_finish"
            event = {
                **d.details,
                "elapsed_secs": round(state.elapsed_secs, 1),
                "nodes": state.nodes_total,
                "best_score": state.best_score,
                "mode": rule.mode,
                outcome_key: d.allow,
            }
            with self._lock:
                self._cost_events[d.reason] = event
            self.log.write(d.reason, event, state=state)
            if d.allow and rule.enforced:
                log.warning(
                    "%s reached (cost=%.4f %s, warn=%.4f, limit=%.4f): stopping new branches and winding down",
                    d.reason,
                    d.details["cost"],
                    rule.currency,
                    d.details["warn_limit"],
                    rule.limit,
                )
        if d.allow and rule.enforced:
            return d
        return Decision(False, d.reason, d.details)

    def start(self, state):
        self.log.write(
            "adaptive_start",
            {"policy": self.policy, "limit_seconds": state.time_limit_secs},
            state=state,
        )

    def reserve(self):
        floor = float(self.ctx.cfg["run"]["finalize_reserve_seconds"])
        with self.ctx.state_lock:
            pub_max = max(self.publish_seconds, default=0.0)
        return max(
            min(floor, self.ctx.time_limit * 0.1),
            2 * pub_max,
        )

    def estimate(self, kind, state, parent=None):
        cfg = self.policy
        samples = [
            s
            for s in state.step_timings
            if s.kind == kind and s.exec_seconds is not None
        ]
        # A cheap supplied draft is not an observation of planning and patching.
        q = (
            0.9
            if state.time_left_secs < 0.1 * state.time_limit_secs
            else float(cfg["admission_quantile"])
        )
        if kind == "promote":
            cp = parent.checkpoint
            run = cp["next_seconds"] + cp["delivery_seconds"]
            return 1.25 * run + 2, 1.25 * run
        cold = min(
            float(cfg["initial_script_seconds"]), max(5, state.time_limit_secs * 0.15)
        )
        overhead = min(
            float(cfg["initial_other_seconds"]), max(2, state.time_limit_secs * 0.04)
        )
        whole = [s.step_seconds for s in samples[-24:] if s.ok]
        with self.ctx.tree.lock:
            censored_recent = list(self.censored[-16:])
        censored_exec = [t for action, t in censored_recent if action == kind]
        lower = censored_exec + [
            s.step_seconds for s in samples[-24:] if not s.ok
        ]
        ok_script = [s.exec_seconds for s in samples[-24:] if s.ok and s.exec_seconds]
        run = max(2, quantile(ok_script, q) if ok_script else cold)
        if censored_exec:
            run = max(run, quantile(censored_exec, q))
        # Censored durations are lower bounds; never treat them as faster completions.
        need = max(
            quantile(whole, q) if whole else run + overhead,
            quantile(lower, q) if lower else 0,
            run,
        )
        if len(whole) < 3:
            need = max(need, run + overhead)
        return need, run

    def script_timeout(self, execution_est: float, state) -> float:
        max_script = float(self.ctx.cfg["execution"]["script_timeout_seconds"])
        min_script = float(self.ctx.cfg["control"]["time_allocation"]["min_script_seconds"])
        target_nodes = max(1, int(self.ctx.cfg["control"]["time_allocation"]["target_nodes"]))
        rem_nodes = max(1, target_nodes - state.nodes_total)
        slot_share = state.usable_secs * max(1, state.parallel) / rem_nodes
        dynamic_floor = min(max_script, max(min_script, slot_share * 0.75))
        floor = min(dynamic_floor, max(2.0, state.usable_secs * 0.5))
        return min(max(2.0, state.usable_secs), max_script, max(floor, execution_est * 2.5))

    def may_start_step(self, state):
        # The action-specific admission follows under the tree lock. Cheap promotions
        # can still fit when a full code change cannot.
        return Decision(state.usable_secs >= 2, "before_delivery_reserve")

    def step_limits(self, state):
        base = super().step_limits(state)
        _, run = self.estimate("draft", state)
        base.run_limit_secs = min(base.run_limit_secs, self.script_timeout(run, state))
        return base

    def summary(self):
        with self._lock:
            curve = list(self._cost_curve)
            events = dict(self._cost_events)
        with self.ctx.tree.lock:
            censored_count = len(self.censored)
        return {
            "controller": self.name,
            "rules": {"cost_cap": self.cost_rule.mode},
            "admission_denials": self.denials,
            "censored_operations": censored_count,
            "cost_cap": {
                "limit": self.cost_rule.limit,
                "warn_limit": round(self.cost_rule.warn_limit, 4),
                "stop_on_warning": self.cost_rule.stop_on_warning,
                "currency": self.cost_rule.currency,
                "rate_to_cap_currency": self.cost_rule.rate,
                "events": events,
                "cost_curve": curve,
            },
        }

    def ordinary_affordable(self, state):
        ledger = getattr(self.ctx.gateway, "ledger", None)
        if ledger is None or ledger.ordinary_limit is None:
            return True
        account = ledger.summary()
        return account["known_cost"] + account["risk_reserve"] + self.policy["initial_operation_cost"] <= ledger.ordinary_limit

    def _tail_evidence(self, node, kind, account):
        ctx = self.ctx
        if kind not in ("refine", "repair") or (node.id, kind) in self.closed_tail_targets:
            return None

        def verified(n):
            return n.ok and (n.artifact_verification or {}).get("passed") and n.has_artifacts

        champion = next((n for n in ctx.tree.sorted_ok() if verified(n)), None)
        if kind == "repair" and champion is None and node.code and node.error_type and (node.error_message or node.failure_reasons):
            from ..llm.ledger import operation_signature
            if (account.get("rescue_operation") is None
                    or account.get("suspended_rescue_signature") == operation_signature(kind, node, ctx)):
                return "rescue"
        if kind != "refine" or not ctx.cfg["codegen"]["patch_mode"]:
            return None
        if champion is None or not verified(node):
            return None
        # Only an already proposed, concrete change can buy directed follow-up.
        if not (node.structured_plan or {}).get("next_change"):
            return None
        spec = getattr(ctx, "task_spec", None)
        if spec is None:
            return None
        key = (node.id, champion.id)
        if key in self.observations:
            return self.observations[key]
        permit = self._prediction_evidence(node, champion, check_parent=True)
        if permit is None:
            return None  # Missing evidence can still arrive.
        self.observations[key] = None if permit == "no_gain" else permit
        return self.observations[key]

    def _prediction_evidence(self, node, champion, *, check_parent):
        """Require independently positive validation gains in both course blocks."""
        ctx = self.ctx
        spec = ctx.task_spec
        from ..final import validation_halves, _load_prob_sidecar
        import numpy as np
        ids = spec.truth.index
        blocks = validation_halves(spec)
        if len(blocks) != 2 or any(not len(block) for block in blocks):
            return None
        positions = [ids.get_indexer(block) for block in blocks]
        if any((part < 0).any() for part in positions):
            return None
        def output(n):
            return ctx.executor.run_dir(n.id) / "out"
        def pred(n):
            return spec.predictions(output(n) / "val_predictions.csv", ids, ordered=False)
        def better(new, old):
            return all(ctx.direction.gain(spec.score_values(spec.truth.to_numpy()[ix], new[ix]),
                                          spec.score_values(spec.truth.to_numpy()[ix], old[ix]))
                       > ctx.cfg["search"]["min_gain"] for ix in positions)
        permit = "no_gain"
        try:
            child = pred(node)
            if check_parent and node.parent and node.parent.ok and better(child, pred(node.parent)):
                permit = "improve"
            elif node is not champion:
                best = pred(champion)
                if spec.probability:
                    mixed = (child + best) / 2
                else:
                    if not all(n.artifact_verification.get("probabilities_verified") for n in (champion, node)):
                        return None
                    pairs = [_load_prob_sidecar(output(n), spec.columns[0], list(ids),
                                               spec.test_ids, spec.classes, literal=True) for n in (champion, node)]
                    if any(pair is None for pair in pairs):
                        return None
                    mixed = np.asarray(spec.classes)[(pairs[0][0] + pairs[1][0]).to_numpy().argmax(1)]
                if better(mixed, best):
                    permit = "complement"
        except (OSError, ValueError, KeyError):
            return None
        return permit

    def finish_offer(self, choice, node, operation_id):
        """Called under the tree lock after publication or discard, including failed sends."""
        key = (choice.parent.id, choice.action)
        self.leases.discard(key)
        if choice.permit in ("improve", "complement") and node is not None and node.in_tree:
            # A finished trial uses this parent's target. A different child can bring new evidence.
            self.closed_tail_targets.add(key)
        branch = choice.parent.branch_id
        if choice.plateau_best_id is None and branch not in self.used_plateau_priority:
            return
        tree = self.ctx.tree
        best = tree.branch_best(branch)
        if best is None:
            return
        if self.used_plateau_priority.get(branch) != best.id:
            self.used_plateau_priority.pop(branch, None)
        if choice.plateau_best_id is not None and choice.plateau_best_id != best.id:
            return
        if node and node.in_tree and node.ok and (node.artifact_verification or {}).get("passed"):
            champion = next((n for n in tree.sorted_ok() if n.has_artifacts
                             and (n.artifact_verification or {}).get("passed")), None)
            if (champion is not None and champion is not node and self.ctx.task_spec is not None
                    and self._prediction_evidence(node, champion, check_parent=False) == "complement"):
                self.used_plateau_priority.pop(branch, None)
                return
        if choice.plateau_best_id and operation_id:
            ledger = self.ctx.gateway.ledger
            if ledger.charges([operation_id]).get(operation_id, 0) > 0:
                self.used_plateau_priority[branch] = best.id

    def choose(self, state, *, reserve=True):
        """Caller owns the tree lock until the selected child slot is reserved."""
        ctx = self.ctx
        tree = ctx.tree
        cfg = ctx.cfg
        offers = []
        infeasible = []
        has_pending = bool(self.leases) or any(
            not n.in_tree for n in tree.by_id.values() if not n.is_root
        )
        remaining = state.usable_secs
        cost_stop = self.should_finish(state)
        if ctx.stop_event.is_set() or cost_stop.allow:
            return None, {
                "reason": cost_stop.reason if cost_stop.allow else ("wait_for_pending" if has_pending else "stopping"),
                "available": remaining,
                "cost": cost_stop.details,
                "rejected": [],
            }
        g = ctx.gateway
        cooling = getattr(g, "cooldown_until", 0) > time.monotonic()
        ledger = getattr(g, "ledger", None)
        account = ledger.summary() if ledger and ledger.limit is not None else None
        recent = state.step_timings[-50:]
        charges = ledger.charges(t.node_id for t in recent) if account else {}
        balance = (
            ledger.limit - account["known_cost"] - account["risk_reserve"]
            if account
            else None
        )
        course = ledger is not None and getattr(ledger, "ordinary_limit", None) is not None
        occupied = account["known_cost"] + account["risk_reserve"] if account else 0
        money_blocked = bool(
            account and occupied >= (ledger.paid_limit if course else ledger.limit)
        )

        guard = course and self.policy["limit_plateau_priority"]
        probes = ("borrow", "retrospect")
        busy = {tree.by_id[parent].branch_id for parent, kind in self.leases
                if kind in probes} if guard else set()

        def add(n, kind, reason, score, *, tail_only=False):
            if kind in probes and n.branch_id in busy:
                return
            if (n.id, kind) in self.leases or (n.id, kind) in self.exhausted:
                return
            if kind != "promote" and (
                cooling or money_blocked or getattr(g, "endpoint_failure", None)
            ):
                return
            need, run = self.estimate(kind, state, n)
            sample = [s for s in state.step_timings if s.kind == kind][-20:]
            prob = (1 + sum(s.ok for s in sample)) / (2 + len(sample))
            # Estimate whole operations for selection. Per-send SQLite reservations
            # remain authoritative if two workers compete for the same balance.
            fees = [
                charges[t.node_id]
                for t in recent
                if t.kind == kind and t.node_id in charges
            ]
            fee = (
                0.0
                if kind == "promote"
                else (
                    quantile(fees, 0.8)
                    if fees
                    else self.policy["initial_operation_cost"]
                )
            )
            permit = None
            budget_ok = True
            if course and kind != "promote":
                fee = max(fee, self.rejected_reserves.get((n.id, kind), 0))
                if occupied + fee > ledger.ordinary_limit:
                    permit = self._tail_evidence(n, kind, account)
                    budget_ok = bool(permit) and occupied + fee <= ledger.paid_limit
            if tail_only and permit is None:
                return
            pressure = 1 + fee / max(balance, 1e-9) if balance is not None else 1
            item = Offer(
                n,
                kind,
                reason,
                need,
                run,
                score * prob / (max(need, 1) * pressure),
                fee, permit,
            )
            (
                offers
                if budget_ok and need <= remaining
                and (balance is None or fee <= balance or kind == "promote")
                else infeasible
            ).append(item)

        root = tree.root
        drafts = sum(n.kind == "draft" for n in root.children) + root.pending_children
        if drafts < cfg["search"]["max_drafts"]:
            add(root, "draft", "test a different root approach", 0.7 / (1 + drafts))
        if synthesis_conditions(tree, cfg, ctx.progress()):
            add(
                root,
                "synthesis",
                "combine distinct successful branches on a global plateau",
                1.3,
            )
        ranked = tree.sorted_ok()
        rank = {n.id: i for i, n in enumerate(ranked)}
        retrospect = cfg["operators"]["retrospect"]
        borrow = cfg["operators"]["borrow"]
        cross_branch_reference = (
            len({n.branch_id for n in ranked}) > 1 and borrow["per_branch"] > 0 and borrow["max_refs"] > 0
        )
        for n in tree.nodes[1:]:
            if n.dead_end:
                continue
            children = n.children
            if n.is_failed:
                if not children and not n.pending_children:
                    add(
                        n,
                        "repair",
                        "recover an untested branch with a diagnosed failure",
                        0.45,
                    )
                continue
            if not n.ok:
                continue
            strength = 1 / (1 + rank.get(n.id, 0) * 0.12)
            novelty = 1 / (1 + len(children))
            merit = 0.2 + strength + novelty * 0.4 + min(0.5, n.complementarity or 0)
            cp = n.checkpoint
            if (
                cp
                and cp["can_continue"]
                and progress_available(cp)
                and (not course or (cp.get("total_epochs") or 0) > cp["epoch"])
                and n.rung < cfg["control"]["adaptive"]["max_rung"]
                and not any(c.kind == "promote" for c in children)
            ):
                if n.rung == 0 or (n.parent_gain is not None and n.parent_gain > 0):
                    add(
                        n,
                        "promote",
                        "continue a verified checkpoint without regenerating code",
                        merit,
                    )
            if (
                len(children) + n.pending_children
                >= cfg["search"]["max_refinements_per_node"]
            ):
                continue
            plateau = branch_plateau(
                tree,
                n.branch_id,
                cfg["plateau"]["branch_window"],
                cfg["plateau"]["enabled"],
                True,
            )
            if plateau and retrospect["enabled"]:
                if course:
                    add(n, "refine", "follow a validated change on a plateau branch",
                        merit * novelty, tail_only=True)
                if not guard or len(trajectory_nodes(n, retrospect["max_steps"])) >= retrospect["min_steps"]:
                    add(
                        n,
                        "retrospect",
                        "test a revised hypothesis using the branch trajectory",
                        merit * 0.85,
                    )
                if (
                    borrow["enabled"]
                    and len(rank) > 1
                    and (ctx.progress() or 0) >= borrow["start_fraction"]
                    and (not guard or cross_branch_reference)
                ):
                    add(n, "borrow", "try a method from another branch", merit * 0.7)
            else:
                add(
                    n,
                    "refine",
                    "change the parent's method; compare with unchanged-code continuation",
                    merit * novelty,
                )
        self.denials += len(infeasible)
        if not offers:
            pending = has_pending or any(
                not n.in_tree for n in tree.by_id.values() if not n.is_root
            )
            reason = (
                "wait_for_pending" if pending or cooling else "no_deliverable_action"
            )
            return None, dict(
                reason=reason,
                available=remaining,
                rejected=[i.record() for i in infeasible],
            )
        if course:
            # Retrospect and borrow at one plateau pursue the same improvement.
            # Keep cheaper/faster peers unless a new evidence-backed permit differs.
            offers = [o for o in offers if not any(
                o.action in ("retrospect","borrow") and other.action in ("retrospect","borrow")
                and other.parent is o.parent and other.permit == o.permit
                and other.fee < o.fee and other.seconds <= o.seconds
                for other in offers)]
        self.turn += 1
        used = {branch for branch, best_id in self.used_plateau_priority.items()
                if tree.branch_best(branch).id == best_id} if guard else set()
        exploration = [
            i
            for i in offers
            if i.action in ("draft", "retrospect", "borrow", "synthesis")
            and not (i.action in probes and i.parent.branch_id in used)
        ]
        pool = (
            exploration
            if exploration and self.turn % self.policy["explore_every"] == 0
            else offers
        )
        choice = max(pool, key=lambda o: o.value)
        if reserve:
            if guard and choice.action in probes:
                choice.plateau_best_id = tree.branch_best(choice.parent.branch_id).id
            self.leases.add((choice.parent.id, choice.action))
            if choice.action == "synthesis":
                tree.synthesis_count += 1
            else:
                choice.parent.pending_children += 1
        log = dict(
            available_seconds=remaining,
            selected=choice.record(),
            priority_exploration=pool is exploration,
            plateau_priority_used=sorted(used),
            plateau_probes_in_flight=sorted(busy),
            alternatives=[
                o.record()
                for o in sorted(offers, key=lambda o: -o.value)
                if o is not choice
            ][:4],
            rejected=[o.record() for o in infeasible],
        )
        return choice, log
