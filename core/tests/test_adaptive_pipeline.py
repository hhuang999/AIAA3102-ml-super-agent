import json
from dataclasses import replace

import yaml
import pytest
from helpers import make_ctx, mk
from superagent.control.adaptive import AdaptiveController
from superagent.control.state import StepTiming, build_state
from superagent.llm.gateway import TransportResponse
from superagent.run import run_task
from test_contract_pipeline import create


def _slow_final(*args, **kwargs):
    import time

    time.sleep(60)


def test_cached_gpu_method_shares_first_wave_and_reaches_codegen(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from superagent import course_baseline
    from superagent.search import SearchController, StepRecord, Task

    ctx = make_ctx(tmp_path, cfg_over={"resources__parallel": 2, "resources__num_gpus": 2,
                                       "execution__draft_launch_stagger_seconds": 0,
                                       "codegen__staged_drafting": False})
    ctx.control = AdaptiveController(ctx)
    ctx.task_spec = SimpleNamespace(columns=["id", "label"], classes=["0", "1"])
    ctx.modalities = ["text"]
    ctx.flags["course_draft_recipes"] = ("baseline", "paired_text_difference")
    ctx.catalog_entries = [
        {"id": name, "title": name, "usage": usage, "modality": mod, "pretrained": True, "snapshot": path}
        for name, usage, mod, path in (("missing", "finetune", "text", None),
                                       ("image_only", "finetune", "image", "/vision"),
                                       ("encoder", "finetune", "text", "/encoder"),
                                       ("other_encoder", "finetune", "text", "/other"),
                                       ("embeddings", "frozen_features", "text", "/embeddings"))
    ]
    (ctx.task_dir / "baseline.py").write_bytes(Path(course_baseline.__file__).read_bytes())
    controller = SearchController(ctx)
    users = []
    def generate(role, system, user, node_id):
        users.append(user)
        return SimpleNamespace(extracted=SimpleNamespace(plan="test", code="pass"), last_reply="")
    monkeypatch.setattr(controller.ops.codegen, "full_script", generate)
    monkeypatch.setattr(controller, "_prerun", lambda *_: None)
    controller._startup()
    assert len(users) == 1
    instruction = users[0].split("The assigned model hypothesis is: ")[1]
    assert "finetune approach" in instruction and "- encoder " in instruction and "- other_encoder " in instruction
    assert "- image_only " not in instruction and "- missing " not in instruction
    assert ctx.flags["course_drafts_claimed"] == {"baseline"}
    assert not ctx.flags["initial_course_drafts"]
    assert len(ctx.flags["tried_model_hypotheses"]) == 1
    assert len(ctx.flags["course_model_hypotheses"]) == 2
    # Drive the subsequent exploration turn through the real draft-generation prompt as well.
    for node in ctx.tree.root.children:
        node.score, node.failed = .7, False
        ctx.tree.append(node)
        ctx.tree.register_ok(node)
    ctx.control.turn = ctx.cfg["control"]["adaptive"]["explore_every"] - 1
    def generate_next(rec, parent, dispatched):
        rec.new_node = controller.ops.generate(dispatched.action, parent).node
        return rec.new_node
    monkeypatch.setattr(controller, "_step", generate_next)
    controller._adaptive_step(Task("search"), StepRecord())
    assert len(users) == 2 and "frozen_features approach" in users[1]
    assert len(ctx.flags["tried_model_hypotheses"]) == 2
    assert ctx._local.selected_hypothesis is None


@pytest.mark.parametrize("higher", [True, False])
def test_exploitation_funds_feasible_refinement_with_observed_gain_range(tmp_path, higher):
    sign = 1 if higher else -1
    ctx = make_ctx(tmp_path, higher=higher, cfg_over={"search__max_drafts": 2, "resources__parallel": 1,
                                                      "plateau__enabled": False})
    ctrl = AdaptiveController(ctx)
    strong = mk(ctx.tree, "draft", ctx.tree.root, score=sign * .80)
    weak = mk(ctx.tree, "draft", ctx.tree.root, score=sign * .70)
    for score in (.801, .802):
        child = mk(ctx.tree, "refine", strong, score=sign * score, parent_gain=score-.80, dead_end=True)
    ctx.tree.best = child
    offer, observed = ctrl.choose(build_state(ctx), reserve=False)
    assert offer.action == "refine" and offer.parent is strong
    assert observed["largest_observed_edit_gain"] == pytest.approx(.002)
    # With no evidence of the scale of achievable gains the unexplored parent still gets a turn.
    for node in strong.children:
        node.parent_gain = None
    offer, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert offer.parent is weak


def test_plateau_closes_admission_but_leaves_current_workers_running(tmp_path):
    ctx = make_ctx(tmp_path, cfg_over={"control__adaptive__patience_fraction": .25,
                                       "control__cost_cap__limit": 20.0, "resources__parallel": 2})
    ctrl = AdaptiveController(ctx)
    st = replace(build_state(ctx), time_limit_secs=1000, elapsed_secs=10, nodes_total=1,
                 best_score=.8, cost=1.0)
    timing = StepTiming(1, "paid", "draft", True, 10, 8)
    ctrl.on_step_finished(st, timing)
    ctrl.on_step_finished(replace(st, nodes_total=4, elapsed_secs=300, cost=7), timing)
    assert ctrl.may_start_step(st).allow  # Wait for two complete parallel waves.
    ctrl.on_step_finished(replace(st, nodes_total=5, elapsed_secs=301, cost=7), timing)
    assert not ctrl.may_start_step(st).allow
    choice, details = ctrl.choose(st)
    assert choice is None and details["reason"] == ctx.stop_reason == "validation_plateau"
    assert not ctx.hard_event.is_set() and not ctx.stop_event.is_set()


def test_vote_resets_patience_and_delayed_snapshot_cannot_rewind_it():
    from superagent.control.patience import Patience

    patience = Patience(.25)
    def observe(nodes, elapsed, cost, vote=None):
        patience.observe({"nodes": nodes, "elapsed_secs": elapsed, "cost": cost,
                          "best_score": .80, "top_three_vote": vote},
                         higher=True, min_gain=.0001, cost_limit=20, time_limit=100, parallel=1)

    observe(1, 5, 1)
    observe(5, 23, 5, vote=.85)
    observe(2, 6, 2)  # Concurrent completion callback arrived late.
    observe(8, 31, 7, vote=.82)
    assert patience.closed is None and patience.last_progress["nodes"] == 5
    observe(10, 49, 8, vote=.85)
    assert patience.closed["at_stop"]["nodes"] == 10  # Wall time can bind before cost.


def test_course_plateau_leases_a_new_root_and_warning_only_records(tmp_path):
    from pathlib import Path
    from superagent.config import build_config
    from superagent.llm.gateway import LLMGateway
    cfg = build_config(Path(__file__).resolve().parents[1] / "configs/course_final_19cny.yaml")
    ctx = make_ctx(tmp_path)
    ctx.cfg = cfg
    ctx.cfg["search"]["max_drafts"] = 1
    ctx.gateway = LLMGateway(cfg["llm"], tmp_path / "calls.jsonl", None)
    ctx.gateway.ledger.limit = 19
    ctrl = AdaptiveController(ctx)
    parent = mk(ctx.tree, "draft", ctx.tree.root, score=.8, plan="regularized classifier")
    ctx.tree.best = parent
    st = replace(build_state(ctx), time_limit_secs=4000, elapsed_secs=10, nodes_total=1,
                 best_score=.8, nodes_ok=1, cost=12, parallel=2)
    timing = StepTiming(1, parent.id, "draft", True, 10, 8)
    ctrl.on_step_finished(st, timing)
    after = replace(st, elapsed_secs=400, nodes_total=9, cost=18.2, active_tasks=4)
    ctrl.on_step_finished(after, timing)
    d = ctrl.should_finish(after)
    assert d.reason == "cost_warning" and not d.allow and d.details["projected"] > 19
    assert ctrl.may_start_step(after).allow and ctx.stop_reason is None
    action, _ = ctrl.choose(after)
    assert action.action == "draft" and "regularized classifier" in action.hypothesis
    assert not ctrl.redirect_due and not ctx.stop_event.is_set()
    next_action, _ = ctrl.choose(after, reserve=False)
    assert next_action is None or next_action.action != "draft"
    assert ctrl.patience.last_progress["nodes"] == 1 and ctrl.patience.window_start["nodes"] == 9
    assert not ctrl.should_finish(replace(after, cost=19)).allow
    assert ctrl.should_finish(replace(after, cost=19.000001)).allow


def test_course_tail_refuses_only_unaffordable_actions_and_reuses_released_room(tmp_path):
    from superagent.search import SearchController, StepRecord
    from superagent.llm.gateway import LLMGateway
    from superagent.llm.ledger import BudgetUnavailable
    ctx = make_ctx(tmp_path, cfg_over={"control__adaptive__search_until_budget": True,
                                       "control__cost_cap__stop_on_warning": False,
                                       "search__max_drafts": 1, "resources__parallel": 2})
    ctx.gateway = LLMGateway(ctx.cfg["llm"], tmp_path / "calls.jsonl", None)
    ctx.gateway.ledger.limit = .08
    ctx.control = ctrl = AdaptiveController(ctx)
    search = SearchController(ctx)
    parent = mk(ctx.tree, "draft", ctx.tree.root, score=.8)
    ctx.tree.best = parent
    state = build_state(ctx)
    # The whole operation is estimated at .10. Its next request can fit.
    offer, _ = ctrl.choose(state, reserve=False)
    assert offer.parent is parent and offer.fee > ctx.gateway.ledger.limit
    offer, details = ctrl.choose(state)
    assert details["serialized_budget_tail"] and ctrl.tail_lease in ctrl.leases
    assert ctrl.choose(state, reserve=False)[1]["reason"] == "wait_for_pending"
    ctrl.leases.remove(ctrl.tail_lease)
    ctrl.tail_lease = None
    parent.pending_children -= 1
    live = ctx.gateway.ledger.begin("peer", "reviewer", "call", "sig", .07)
    ctrl.leases.add(("peer", "refine"))
    rec = StepRecord(action="refine")
    assert search._record_budget_refusal(parent, rec, BudgetUnavailable(.04, .01, .07))
    assert ctrl.choose(state, reserve=False)[1]["reason"] == "wait_for_pending"
    ctx.gateway.ledger.finish(live, .01, {}, "received")
    ctrl.leases.clear()
    assert ctrl.choose(state, reserve=False)[0].parent is parent
    for node, kind in ((parent,"refine"), (ctx.tree.root,"draft")):
        search._record_budget_refusal(node, StepRecord(action=kind), BudgetUnavailable(.09, .07, 0))
    assert ctrl.choose(state, reserve=False)[1]["reason"] == "insufficient_budget"


def test_out_of_order_concurrent_completions_keep_the_later_snapshot(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    ctx = make_ctx(tmp_path, cfg_over={"control__adaptive__patience_fraction": .25,
                                       "control__cost_cap__limit": 20.0, "resources__parallel": 2})
    ctrl = AdaptiveController(ctx)
    entered, release = Event(), Event()
    def slow_vote(ctx, node_id, as_of_step):
        if node_id == "slow":
            entered.set()
            assert release.wait(5)
            return .95
        return None
    monkeypatch.setattr("superagent.control.adaptive.top_three_vote", slow_vote)
    state = replace(build_state(ctx), time_limit_secs=1000, nodes_total=1, elapsed_secs=1,
                    best_score=.8, cost=1)
    def record(nodes, elapsed, cost, score, node_id):
        ctrl.on_step_finished(replace(state, nodes_total=nodes, elapsed_secs=elapsed, cost=cost, best_score=score),
                              StepTiming(nodes, node_id, "refine", True, 10, 5))

    record(1, 1, 1, .8, "first")
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(record, 4, 15, 5, .8, "slow")
        try:
            assert entered.wait(5)
            record(5, 16, 6, .85, "fast")
        finally:
            release.set()
        future.result()
    record(9, 30, 11, .85, "last")
    assert ctrl.patience.closed["last_progress"]["nodes"] == 5
    assert ctrl.patience.best_vote is None and ctrl.patience.best_single == .85


@pytest.mark.parametrize(("metric", "expected"), [
    ("accuracy", .75), ("balanced_accuracy", .5), ("f1_macro", 3 / 7), ("f1_weighted", 9 / 14),
])
def test_patience_vote_uses_declared_metric_and_only_completed_models(tmp_path, metric, expected):
    import pandas as pd
    from superagent.contract import TaskSpec
    from superagent.control.patience import top_three_vote

    ctx = make_ctx(tmp_path)
    ctx.task_spec = TaskSpec(metric, ["A", "B", "C"], ["id", "label"],
                             pd.Series(["A", "A", "A", "C"], index=list("wxyz")), [], "", "sig", False)
    ctx.tree.top_list = [mk(ctx.tree, "draft", ctx.tree.root, score=s) for s in (.8, .7, .6)]
    for node, labels in zip(ctx.tree.top_list, ("ABBA", "BAAB", "CAAC")):
        folder = ctx.executor.run_dir(node.id) / "out"
        folder.mkdir(parents=True)
        pd.DataFrame({"id": list("zyxw"), "label": list(labels[::-1])}).to_csv(folder / "val_predictions.csv", index=False)
    assert top_three_vote(ctx, ctx.tree.top_list[-1].id, 3) == pytest.approx(expected)
    assert top_three_vote(ctx, ctx.tree.top_list[0].id, 2) is None
    assert top_three_vote(ctx, "not-a-member", 3) is None


def test_probability_vote_uses_log_loss_and_smaller_is_better(tmp_path):
    import math
    import pandas as pd
    from superagent.contract import TaskSpec
    from superagent.control.patience import Patience, top_three_vote

    ctx = make_ctx(tmp_path, higher=False)
    ctx.task_spec = TaskSpec("log_loss", ["A", "B"], ["id", "A", "B"],
                             pd.Series(["B"], index=["x"]), [], "", "sig", True)
    ctx.tree.top_list = [mk(ctx.tree, "draft", ctx.tree.root, score=s) for s in (.4, .5, .6)]
    for node, p_b in zip(ctx.tree.top_list, (.9, .6, .6)):
        folder = ctx.executor.run_dir(node.id) / "out"
        folder.mkdir(parents=True)
        pd.DataFrame({"id": ["x"], "A": [1-p_b], "B": [p_b]}).to_csv(folder / "val_predictions.csv", index=False)
    vote = top_three_vote(ctx, ctx.tree.top_list[-1].id, 3)
    assert vote == pytest.approx(-math.log(.7))
    patience = Patience(.25)
    for count, cost, ensemble in [(1, 0, None), (3, 6, vote)]:
        patience.observe({"nodes": count, "elapsed_secs": count, "cost": cost,
                          "best_score": .4, "top_three_vote": ensemble},
                         higher=False, min_gain=.0001, cost_limit=20, time_limit=1000, parallel=1)
    assert patience.closed is None and patience.last_progress["nodes"] == 3


def test_deadline_kills_slow_ensemble_and_preserves_incumbent(tmp_path, monkeypatch):
    from time import monotonic
    from superagent.run import _write_final
    from superagent.publication import version, publish

    ctx = make_ctx(tmp_path)
    ctx.control = AdaptiveController(ctx)
    ctx.cfg["run"]["time_limit_seconds"] = 2
    n = mk(ctx.tree, "draft", ctx.tree.root, score=0.9)
    ctx.tree.top_list = [n]
    dest = version(ctx.paths.root)
    (dest / "source.json").write_text('{"available":true,"kind":"single"}')
    (dest / "predictions.csv").write_text("id,label\\nx,1")
    publish(ctx.paths.root, dest)
    monkeypatch.setattr("superagent.final.build_final", _slow_final)
    ctx.process_start = monotonic()
    assert _write_final(ctx)["kind"] == "single"
    assert 0.9 < ctx.elapsed() < 3.0
    assert (ctx.paths.root / "final/predictions.csv").read_bytes() == (
        dest / "predictions.csv"
    ).read_bytes()


def test_short_deadline_scales_reserve_without_confusing_method_and_code(tmp_path):
    from superagent.control.adaptive import method_shape, code_signature

    ctx = make_ctx(tmp_path)
    ctx.cfg["run"]["time_limit_seconds"] = 120
    ctrl = AdaptiveController(ctx)
    assert ctrl.reserve() == 12
    ctrl.publish_seconds.append(8)
    assert ctrl.reserve() == 16
    assert method_shape("learning_rate = .1") == method_shape("learning_rate=.2")
    assert code_signature("learning_rate = .1") != code_signature("learning_rate=.2")


def test_tail_rejects_edit_but_allows_verified_rung(tmp_path):
    ctx = make_ctx(tmp_path)
    ctrl = AdaptiveController(ctx)
    n = mk(ctx.tree, "draft", ctx.tree.root, score=0.9)
    ctx.tree.best = n
    n.checkpoint = {
        "next_seconds": 12,
        "delivery_seconds": 8,
        "can_continue": True,
        "progress": {
            "optimizer_steps": 1,
            "model_sha256": "a" * 64,
            "optimizer_sha256": "b" * 64,
        },
    }
    st = replace(
        build_state(ctx),
        time_left_secs=360,
        reserve_secs=300,
        step_timings=tuple(
            StepTiming(i, str(i), "refine", True, 800, 600) for i in range(6)
        ),
    )
    choice, log = ctrl.choose(st)
    assert choice.action == "promote"
    assert any(x["action"] == "refine" for x in log["rejected"])
    choice2, _ = ctrl.choose(st)
    assert choice2 is None  # another worker cannot claim the same promotion


def test_observe_does_not_claim_and_budget_preserves_free_continuation(tmp_path):
    from superagent.llm.ledger import Ledger

    ctx = make_ctx(tmp_path)
    from types import SimpleNamespace

    ctx.gateway = SimpleNamespace(ledger=Ledger(tmp_path / "limits.db"))
    ctx.gateway.ledger.limit = 0.01
    ctrl = AdaptiveController(ctx)
    n = mk(ctx.tree, "draft", ctx.tree.root, score=0.5)
    n.checkpoint = {
        "next_seconds": 2,
        "delivery_seconds": 2,
        "can_continue": True,
        "progress": {
            "optimizer_steps": 1,
            "model_sha256": "a" * 64,
            "optimizer_sha256": "b" * 64,
        },
    }
    offer, evidence = ctrl.choose(build_state(ctx), reserve=False)
    assert offer.action == "promote" and offer.fee == 0 and not ctrl.leases
    assert n.pending_children == 0 and any(
        i["estimated_fee"] > 0.01 for i in evidence["rejected"]
    )


def test_legacy_checkpoint_without_progress_does_not_offer_promotion(tmp_path):
    ctx = make_ctx(tmp_path)
    ctrl = AdaptiveController(ctx)
    node = mk(ctx.tree, "draft", ctx.tree.root, score=0.5)
    node.checkpoint = {"can_continue": True, "next_seconds": 1, "delivery_seconds": 1}
    choice, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert choice is None or choice.action != "promote"


def test_settled_course_cap_closes_paid_actions_only(tmp_path):
    from types import SimpleNamespace
    from superagent.llm.ledger import Ledger

    ctx = make_ctx(tmp_path)
    ctx.cfg["control"]["adaptive"]["search_until_budget"] = True
    ctx.cfg["control"]["cost_cap"].update(mode="enforce", limit=19.0, stop_on_warning=False)
    ledger = Ledger(tmp_path / "course.sqlite")
    ledger.limit = 19.0
    attempt = ledger.begin(None, "course_spec_writer", "opening", "synthetic", 19.0)
    ledger.finish(attempt, 19.0, None, "received")
    ctx.gateway = SimpleNamespace(ledger=ledger)
    ctrl = AdaptiveController(ctx)
    node = mk(ctx.tree, "draft", ctx.tree.root, score=0.5)
    node.checkpoint = {
        "next_seconds": 2, "delivery_seconds": 2, "can_continue": True,
        "progress": {
            "optimizer_steps": 1, "model_sha256": "a" * 64, "optimizer_sha256": "b" * 64,
        },
    }
    state = build_state(ctx)
    assert not ctrl.should_finish(state).allow
    offer, evidence = ctrl.choose(state, reserve=False)
    assert offer.action == "promote" and offer.fee == 0
    assert evidence["budget_available"] == 0
    assert evidence["alternatives"] == []


@pytest.mark.parametrize("advance", [True, False])
def test_actual_search_promotes_baseline_without_new_llm_generation(
    tmp_path, monkeypatch, advance
):
    task = tmp_path / "flower"
    create(task)
    if not advance:
        script = task / "baseline.py"
        script.write_text(
            script.read_text().replace(
                'for _, x, y in examples("train"):',
                'for _, x, y in ([] if resumed else examples("train")):',
            )
        )
    config = tmp_path / "cfg.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "experience": {"enabled": False},
                "search": {"initial_drafts": 1},
                "run": {"finalize_reserve_seconds": 5},
                "execution": {"smoke_run": False},
                "resources": {"num_cpus": 1, "parallel": 1, "num_gpus": 0},
            }
        )
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    calls = []

    def transport(self, req):
        calls.append(req["role"])
        assert req["role"] == "reviewer"
        return TransportResponse(
            '{"verdict":"pass","findings":"checked","patch":null}', "stop", 12, 8
        )

    monkeypatch.setattr("superagent.run.OpenAITransport.__call__", transport)
    out = tmp_path / "out"
    result = run_task(task, out, config, time_limit_secs=180, max_steps=2)
    assert result["status"] == "success" and result["num_ok_nodes"] == (
        2 if advance else 1
    )
    assert calls == ["reviewer"]
    decisions = [
        json.loads(l) for l in (out / "logs/decisions.jsonl").read_text().splitlines()
    ]
    assert decisions[-1]["action"] == "promote"
    nodes = json.loads((out / "logs/search_tree.json").read_text())["nodes"]
    promoted = nodes[-1]
    assert promoted["artifact_verification"]["passed"]
    assert promoted["continuation_verification"]["passed"] is advance
    if advance:
        assert (
            promoted["continuation_verification"]["to_steps"]
            > promoted["continuation_verification"]["from_steps"]
        )
    else:
        assert "continuation_no_progress" in promoted["failure_reasons"]
        assert result["best_node_id"] != promoted["id"]
    assert (out / "final/predictions.csv").is_file()
    account = json.loads((out / "logs/accounting.json").read_text())
    assert account["unfinished_nodes"] == [] and account["unassigned_gpu_seconds"] == 0


def test_bad_optional_checkpoint_does_not_discard_verified_single(tmp_path, monkeypatch):
    task = tmp_path / "flower"
    create(task)
    script = task / "baseline.py"
    script.write_text(script.read_text() + """
    if not args.predict_only:
        import os
        (Path(os.environ["SUPERAGENT_CHECKPOINT_DIR"]) / "checkpoint.json").write_text("{bad json")
""")
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump({
        "experience": {"enabled": False}, "search": {"initial_drafts": 1},
        "execution": {"smoke_run": False}, "run": {"finalize_reserve_seconds": 4},
        "review": {"enabled": False}, "final": {"allow_ensemble": False},
    }))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    out = tmp_path / "out"
    status = run_task(task, out, config, time_limit_secs=90, max_steps=1, num_cpus=1, num_gpus=0, parallel=1)
    assert status["status"] == "success"
    node = json.loads((out / "logs/search_tree.json").read_text())["nodes"][-1]
    assert node["artifact_verification"]["passed"] and node["checkpoint"] is None
    assert (out / "final/predictions.csv").read_bytes() == (out / "best/predictions.csv").read_bytes()
