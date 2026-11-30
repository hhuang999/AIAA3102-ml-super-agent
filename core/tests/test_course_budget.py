"""Course budget gates use one job ledger, including admission through a real gateway."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Event
from time import monotonic, sleep
from types import SimpleNamespace

import pandas as pd
import pytest

from helpers import make_ctx, mk
from superagent.config import build_config
from superagent.contract import TaskSpec
from superagent.control.adaptive import AdaptiveController
from superagent.control.state import build_state
from superagent.llm.gateway import LLMGateway, TransportResponse
from superagent.llm.ledger import BudgetDeferred, Ledger, PermanentCall


def course_config():
    return build_config(Path(__file__).resolve().parents[1] / "configs/course_final_19cny.yaml")


def test_concurrent_front_and_workers_share_physical_gate(tmp_path):
    cfg = course_config()
    assert cfg["experience"]["vector"]["enabled"] is False
    gateways = []
    ready = Barrier(6)
    release = Event()
    admitted = []
    def transport(request):
        admitted.append(request["role"])
        assert release.wait(10)
        return TransportResponse("ok", "stop", 10, 20)
    for i in range(5):
        g = LLMGateway(cfg["llm"], tmp_path / str(i) / "logs" / "calls.jsonl", transport,
                       ledger_path=tmp_path / "operations.sqlite")
        g.ledger.configure_budget(cfg["control"]["cost_cap"])
        gateways.append(g)
    # A previous row leaves exactly enough ordinary balance for one upper bound.
    g = gateways[0]
    role = "script_coder"
    group = g._group(role)
    reserve = (group["input_price_per_million"] * 66 +
               group["output_price_per_million"] * g.output_limit(role)) / 1e6
    prior_cost = g.ledger.ordinary_limit - reserve - 1e-8
    old = g.ledger.begin(None, "old", "previous", "s", prior_cost)
    g.ledger.finish(old, prior_cost, {}, "received")
    outcomes = []
    def call(gateway):
        ready.wait(10)
        try:
            gateway.text(role, "s", "u")
            return True
        except BudgetDeferred:
            return False
    with ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(call, gw) for gw in gateways]
        ready.wait(10)
        # The four rejected callers must finish before the admitted one settles.
        end = monotonic() + 8
        while sum(f.done() for f in futures) < 4 and monotonic() < end:
            sleep(.01)
        assert sum(f.done() for f in futures) == 4
        release.set()
        outcomes = [f.result() for f in futures]
    assert sum(outcomes) == len(admitted) == 1
    data = json.loads(next((tmp_path / str(outcomes.index(True))).rglob("api_usage.json")).read_text(encoding="utf-8"))
    assert data["calls"] == 2 and float(data["cost_rmb"]["total"]) == pytest.approx(g.ledger.summary()["known_cost"])


def test_reservations_refund_unknown_and_rescue(tmp_path):
    ledger = Ledger(tmp_path / "ops.sqlite")
    ledger.configure_budget(course_config()["control"]["cost_cap"])
    assert (ledger.ordinary_limit, ledger.paid_limit, ledger.limit) == (14, 19, 20)
    first = ledger.begin("previous", "worker", "a", "s", 13.88)
    with pytest.raises(BudgetDeferred):
        ledger.begin("probe", "planner", "b", "s", .2)
    hold = ledger.begin("best", "planner", "c", "s", 5.1, permit="improve")
    with pytest.raises(BudgetDeferred):
        ledger.begin("better", "patch", "d", "s", .12, permit="improve")
    ledger.finish(hold, None, {}, "transport_error")
    assert ledger.summary()["risk_reserve"] == pytest.approx(18.98)
    assert ledger.finish(hold, .02, {}, "late_usage")
    assert not ledger.finish(hold, .01, {}, "received")
    assert ledger.summary()["known_cost"] == .02
    ledger.begin("better","patch","e","s",.12,permit="improve")
    ledger.finish(first, 13.88, {}, "received")
    ledger.begin("repair-1","repair","f","s",.2,permit="rescue")
    ledger.begin("repair-1","review","g","s",.2,permit="rescue")
    with pytest.raises(PermanentCall, match="rescue"):
        ledger.begin("repair-2","repair","h","s",.2,permit="rescue")


def test_tail_uses_completed_predictions_and_keeps_local_rungs(tmp_path):
    cfg = course_config()
    ctx = make_ctx(tmp_path)
    ctx.cfg["control"]["cost_cap"] = cfg["control"]["cost_cap"]
    ctx.cfg["search"]["max_drafts"] = 1
    ledger = Ledger(tmp_path / "ops.sqlite")
    ledger.configure_budget(cfg["control"]["cost_cap"])
    ctx.gateway = SimpleNamespace(ledger=ledger)
    hold = ledger.begin(None, "front", "front", "s", ledger.ordinary_limit)
    ledger.finish(hold, ledger.ordinary_limit, {}, "received")
    ctrl = AdaptiveController(ctx)
    ids = [str(i) for i in range(8)]
    ctx.task_spec = TaskSpec("accuracy", ["0","1"], ["id","label"], pd.Series(["0"]*8, index=ids),
                             ["test"], "p", "hash", False)
    ctx.task_spec.validation_blocks = [ids[:4],ids[4:]]
    parent = ctx.tree.root
    previous = None
    for rank in range(4):
        n = mk(ctx.tree, "draft" if rank == 0 else "refine", parent, score=rank/4,
               artifact_verification={"passed":True},has_artifacts=True)
        n.structured_plan = {"next_change":{"model_def":"increase tree depth by one"}}
        out = ctx.executor.run_dir(n.id) / "out"
        out.mkdir(parents=True)
        pd.DataFrame({"id":ids, "label":(["0"]*rank + ["1"]*(4-rank))*2}).to_csv(out / "val_predictions.csv",index=False)
        if previous is not None:
            ctrl.finish_offer(previous, n, None)
            assert ctrl._tail_evidence(parent, "refine", ledger.summary()) is None
        selected, _ = ctrl.choose(build_state(ctx), reserve=False)
        if rank:
            assert selected.parent is n and selected.permit == "improve"
            ctrl.finish_offer(selected, None, None)  # Deferred before the trial completes.
            assert ctrl.choose(build_state(ctx), reserve=False)[0].parent is n
        else:
            assert selected is None
        previous = selected
        parent = n
    other = ledger.begin("winner","review","r","s",5,permit="improve")
    ledger.finish(other,5,{},"received")
    assert not ctrl.should_finish(build_state(ctx)).allow
    n.checkpoint = {"epoch":4, "total_epochs":4, "next_seconds":1, "delivery_seconds":1, "can_continue":True,
                    "progress":{"optimizer_steps":4,"model_sha256":"a"*64,"optimizer_sha256":"b"*64}}
    assert ctrl.choose(build_state(ctx), reserve=False)[0] is None
    n.checkpoint["total_epochs"] = 5
    assert ctrl.choose(build_state(ctx), reserve=False)[0].action == "promote"


def test_late_complement_compares_frozen_blend_to_champions_actual_labels(tmp_path):
    cfg = course_config()
    ctx = make_ctx(tmp_path)
    ctx.cfg["control"]["cost_cap"] = cfg["control"]["cost_cap"]
    ctx.cfg["search"]["max_drafts"] = 2
    ledger = Ledger(tmp_path / "operations.sqlite")
    ledger.configure_budget(cfg["control"]["cost_cap"])
    ctx.gateway = SimpleNamespace(ledger=ledger)
    held = ledger.begin(None, "front", "front", "s", ledger.ordinary_limit)
    ledger.finish(held, None, {}, "transport_error")
    ctrl = AdaptiveController(ctx)
    ids = [str(i) for i in range(8)]
    ctx.task_spec = TaskSpec("accuracy", ["01","1"], ["id","label"], pd.Series(["01"]*8, index=ids),
                             ["test"], "p", "hash", False)
    ctx.task_spec.validation_blocks = [ids[:4], ids[4:]]
    for score, confidence in [(0.75,[.8,.8,.8,.45]), (0.5,[.4,.4,.6,.85])]:
        n = mk(ctx.tree, "draft", ctx.tree.root, score=score,
               has_artifacts=True, artifact_verification={"passed":True})
        n.structured_plan = {"next_change":{"model_def":"test shallower trees and compare residual errors"}}
        values = confidence * 2
        directory = ctx.executor.run_dir(n.id) / "out"
        directory.mkdir(parents=True)
        pd.DataFrame({"id":ids,"label":["01" if x >= .5 else "1" for x in values]}).to_csv(directory/"val_predictions.csv",index=False)
        pd.DataFrame({"id":ids,"01":values,"1":[1-x for x in values]}).to_csv(directory/"val_probabilities.csv",index=False)
        pd.DataFrame({"id":["test"],"01":[.6],"1":[.4]}).to_csv(directory/"test_probabilities.csv",index=False)
    assert ctrl.choose(build_state(ctx), reserve=False)[0] is None
    for model in ctx.tree.sorted_ok():
        model.artifact_verification["probabilities_verified"] = True
    selected, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert selected.parent is n and selected.permit == "complement"
    # Three completed later experiments put this branch on a plateau. Its proven
    # complementary target must still be offered as a directed tail refinement.
    parent = n
    for _ in range(ctx.cfg["plateau"]["branch_window"]):
        parent = mk(ctx.tree, "refine", parent, score=.4)
    selected, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert selected.parent is n and selected.action == "refine" and selected.permit == "complement"
    # A completed child can restore ordinary exploration priority with a blend
    # even when it ties the branch best and supplied no next-change proposal.
    from shutil import copytree
    child = mk(ctx.tree, "refine", n, score=n.score, has_artifacts=True,
               artifact_verification={"passed": True})
    copytree(directory, ctx.executor.run_dir(child.id) / "out")
    ctrl.used_plateau_priority[n.branch_id] = n.id
    ctrl.finish_offer(selected, child, None)
    assert n.branch_id in ctrl.used_plateau_priority
    child.artifact_verification["probabilities_verified"] = True
    ctrl.finish_offer(selected, child, None)
    assert n.branch_id not in ctrl.used_plateau_priority
    n.structured_plan = None
    selected, log = ctrl.choose(build_state(ctx), reserve=False)
    assert selected is None and log["reason"] == "no_deliverable_action"


def plateau_context(tmp_path):
    cfg = course_config()
    ctx = make_ctx(tmp_path)
    ctx.cfg["control"] = cfg["control"]
    ctx.cfg["search"]["max_drafts"] = 2
    ledger = Ledger(tmp_path / "ops.sqlite")
    ledger.configure_budget(cfg["control"]["cost_cap"])
    ctx.gateway = SimpleNamespace(ledger=ledger)
    best = mk(ctx.tree, "draft", ctx.tree.root, score=.8)
    parent = best
    for _ in range(ctx.cfg["plateau"]["branch_window"]):
        parent = mk(ctx.tree, "refine", parent, score=.7)
    return ctx, AdaptiveController(ctx), best


def test_plateau_priority_waits_across_parents_and_keeps_ordinary_competition(tmp_path):
    ctx, ctrl, best = plateau_context(tmp_path)
    state = build_state(ctx)
    ctrl.turn = 3
    first, _ = ctrl.choose(state)
    assert first.action == "retrospect" and first.plateau_best_id == best.id
    assert first.parent is not best  # A root-level draft has no usable retrospective trajectory.
    second, why = ctrl.choose(state, reserve=False)
    assert second.action == "draft" and why["plateau_probes_in_flight"] == [best.branch_id]
    # Simulate the no-billing gateway response, then a paid generation with no usable child.
    ledger = ctx.gateway.ledger
    op = ledger.claim("transient")
    send = ledger.begin(op, "planner", "p", "s", .2)
    ledger.finish(send, None, {}, "rate_limited")
    first.parent.pending_children -= 1
    ctrl.finish_offer(first, None, op)
    ctrl.turn = 3
    retry, _ = ctrl.choose(state)
    assert retry.plateau_best_id == best.id
    op = ledger.claim("paid")
    send = ledger.begin(op, "planner", "q", "s", .2)
    ledger.finish(send, .12, {}, "received")
    retry.parent.pending_children -= 1
    ctrl.finish_offer(retry, None, op)
    ctrl.turn = 3
    priority, why = ctrl.choose(state, reserve=False)
    assert priority.action == "draft" and why["plateau_priority_used"] == [best.branch_id]
    ordinary, _ = ctrl.choose(state)
    assert ordinary.parent.branch_id == best.branch_id and ordinary.action == "retrospect"
    better = mk(ctx.tree, "retrospect", ordinary.parent, score=.85)
    ordinary.parent.pending_children -= 1
    ctrl.finish_offer(ordinary, better, op)
    assert best.branch_id not in ctrl.used_plateau_priority
    parent = better
    for _ in range(ctx.cfg["plateau"]["branch_window"]):
        parent = mk(ctx.tree, "refine", parent, score=.81)
    ctrl.turn = 3
    assert ctrl.choose(state)[0].plateau_best_id == better.id


def test_guarded_borrow_needs_another_successful_branch(tmp_path):
    ctx, ctrl, best = plateau_context(tmp_path)
    ctx.cfg["operators"]["borrow"]["start_fraction"] = 0
    ctx.cfg["operators"]["retrospect"]["min_steps"] = 10
    assert ctrl.choose(build_state(ctx), reserve=False)[0].action == "draft"
    mk(ctx.tree, "draft", ctx.tree.root, score=.75)
    ctrl.turn = ctx.cfg["control"]["adaptive"]["explore_every"] - 1
    choice, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert choice.action == "borrow" and choice.parent.branch_id == best.branch_id


@pytest.mark.parametrize("billed", [False, True])
def test_worker_settles_plateau_priority_after_generation_deferral(tmp_path, monkeypatch, billed):
    from superagent.search import SearchController, StepRecord, Task

    ctx, ctrl, best = plateau_context(tmp_path)
    ctx.control = ctrl
    ctx.gateway.cooldown_until = 0
    worker = SearchController(ctx)

    def defer(action, parent):
        assert action in ("retrospect", "borrow")
        ledger = ctx.gateway.ledger
        if billed:
            attempt = ledger.begin(ctx._local.operation_id, "planner", "plan", "s", .2)
            ledger.finish(attempt, .1, {}, "received")
        raise BudgetDeferred(.5, ledger.ordinary_limit)

    monkeypatch.setattr(worker.ops, "_generate", defer)
    record = StepRecord()
    worker._adaptive_step(Task("search"), record)
    assert record.details["budget_deferred"]["limit"] == 14
    assert not ctrl.leases and record.selected.pending_children == 0
    assert (best.branch_id in ctrl.used_plateau_priority) == billed
    decision = json.loads(ctx.paths.decisions.read_text(encoding="utf-8").splitlines()[-1])
    assert decision["operation_id"] and decision["new_node_id"] is None
    charges = ctx.gateway.ledger.charges([decision["operation_id"]])
    assert charges.get(decision["operation_id"], 0) == pytest.approx(.1 if billed else 0)


def test_plateau_control_allows_two_concurrent_parents_at_same_budget(tmp_path):
    ctx, ctrl, best = plateau_context(tmp_path)
    assert ctx.gateway.ledger.ordinary_limit == 14
    ctrl.policy["limit_plateau_priority"] = False
    state = build_state(ctx)
    first, _ = ctrl.choose(state)
    second, _ = ctrl.choose(state)
    assert first.parent.branch_id == second.parent.branch_id == best.branch_id
    assert first.parent is not second.parent and first.action == second.action == "retrospect"


def test_directed_operation_resumes_its_own_candidate(tmp_path, monkeypatch):
    from superagent.llm.ledger import operation_signature
    from superagent.operators import GenOutcome, Operators

    ctx, _, parent = plateau_context(tmp_path)
    ledger = ctx.gateway.ledger
    ops = Operators(ctx)
    signature = operation_signature("refine", parent, ctx)
    ordinary = ledger.claim(signature)
    ledger.put(ordinary, "candidate", signature,
               dict(kind="refine", plan="ordinary", code="x = 1", structured_plan=None, details={}, fallback=None))
    ledger.state(ordinary, "suspended")

    def generate(action, selected):
        node = ops._new_node(ctx._local.operation_id, action, selected, "directed", "x = 2")
        return GenOutcome(node, action)

    monkeypatch.setattr(ops, "_generate", generate)
    ctx._local.tail_target = {"model_def": "change depth"}
    directed = ops.generate("refine", parent).node
    assert directed.id != ordinary and directed.plan == "directed"
    ledger.state(directed.id, "suspended")
    ctx.tree.discard(directed)
    monkeypatch.setattr(ops, "_generate", lambda *_: pytest.fail("the directed candidate should resume"))
    assert ops.generate("refine", parent).node.id == directed.id


@pytest.mark.parametrize("matches", [False, True])
def test_directed_plan_stops_before_unapproved_paid_codegen(tmp_path, monkeypatch, matches):
    from superagent import operators
    from superagent.codegen import PatchResult

    ctx, _, parent = plateau_context(tmp_path)
    ctx.flags["course"] = True
    ctx._local.tail_target = {"model_def": "change depth"}
    ops = operators.Operators(ctx)
    component = "model_def" if matches else "data_prep"
    monkeypatch.setattr(operators, "structured_plan",
                        lambda *_: {"components": [component], "changes": {component: "alternative"}})
    patch_calls = []
    def patch(*args, **kwargs):
        patch_calls.append(args[0])
        return PatchResult(None, 0, 1, False, "")
    monkeypatch.setattr(ops.codegen, "patch", patch)
    monkeypatch.setattr(ops.codegen, "full_script", lambda *_a, **_kw: pytest.fail("no directed rewrite"))
    prompt = operators.builders.OpPrompt("refine", "", [], "")
    details = {}
    _, code, plan, _ = ops._plan_and_patch(prompt, parent, "directed", False, details)
    assert not code
    if matches:
        assert patch_calls == ["patch_coder"]
        assert plan["changes"] == ctx._local.tail_target
        assert details["fallback"] == "tail_patch_failed"
    else:
        assert not patch_calls and plan is None
        assert details["fallback"] == "tail_target_mismatch"


def test_only_the_suspended_first_rescue_can_resume_at_tail(tmp_path):
    from superagent.llm.ledger import operation_signature

    cfg = course_config()
    ctx = make_ctx(tmp_path)
    ctx.cfg["control"]["cost_cap"] = cfg["control"]["cost_cap"]
    ledger = Ledger(tmp_path / "ops.sqlite")
    ledger.configure_budget(cfg["control"]["cost_cap"])
    ctx.gateway = SimpleNamespace(ledger=ledger)
    ctrl = AdaptiveController(ctx)
    hold = ledger.begin(None, "front", "initial", "s", ledger.ordinary_limit)
    ledger.finish(hold, ledger.ordinary_limit, {}, "received")
    nodes = [mk(ctx.tree, "draft", ctx.tree.root, failed=True, code="x=1", error_type="KeyError",
                error_message="missing x") for _ in range(2)]
    original = nodes[0]
    signature = operation_signature("repair", original, ctx)
    op = ledger.claim(signature)
    attempt = ledger.begin(op, "repair", "c", "s", .1, permit="rescue")
    ledger.finish(attempt, None, {}, "rate_limited")
    ledger.state(op, "suspended", 0)
    choice, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert choice.parent is original and choice.permit == "rescue"
    assert ledger.claim(signature) == op
    assert ledger.begin(op, "repair", "d", "s", .1, permit=choice.permit)
    ledger.state(op, "abandoned")
    assert ctrl.choose(build_state(ctx), reserve=False)[0] is None


def test_first_package_and_curve_include_front_and_keep_first_receipt(tmp_path, monkeypatch):
    from superagent import publication

    cfg = course_config()
    ctx = make_ctx(tmp_path / "ctx")
    ctx.cfg["control"]["cost_cap"] = cfg["control"]["cost_cap"]
    ledger = Ledger(tmp_path / "job.sqlite")
    ledger.configure_budget(cfg["control"]["cost_cap"])
    front = ledger.begin(None, "front", "front", "s", .3)
    ledger.finish(front, .2, {}, "received")
    ledger.begin("worker", "reviewer", "c", "s", .1)
    monkeypatch.setenv("SUPERAGENT_COURSE_LEDGER", str(ledger.path))
    monkeypatch.setenv("SUPERAGENT_COURSE_STARTED", str(monotonic()-3))
    ctx.gateway = SimpleNamespace(ledger=ledger)
    ctrl = AdaptiveController(ctx)
    ctrl.on_step_finished(build_state(ctx), None)
    assert ctrl._cost_curve[-1]["cost"] == .2 and ctrl._cost_curve[-1]["risk_reserve"] == .1
    spec = SimpleNamespace(signature="contract", maximize=True)
    best = SimpleNamespace(node_id="n", score=.5)
    current = []
    monkeypatch.setattr(publication, "latest", lambda root: current[-1] if current else None)
    def stage(score):
        bundle = publication.version(tmp_path)
        (bundle / "final/members/n").mkdir(parents=True)
        info = dict(validation={"score": score}, members=[{"node_id": "n", "dir": "n"}],
                    kind="single", method="single", metric="accuracy")
        return publication.commit_course_bundle(tmp_path, bundle, best, info, spec, None)
    def fail(root, directory):
        raise OSError("interrupted pointer switch")
    monkeypatch.setattr(publication, "publish", fail)
    with pytest.raises(OSError):
        stage(.5)
    assert not current
    monkeypatch.setattr(publication, "publish", lambda root, directory:
                        current.append(json.loads((directory / "source.json").read_text())))
    first = stage(.5)["first_delivery"]
    assert first["known_cost"] == .2 and first["risk_reserve"] == .1 and first["elapsed_seconds"] >= 3
    assert stage(.5)["first_delivery"] == first and len(current) == 1
    assert stage(.7)["first_delivery"] == first and len(current) == 2
