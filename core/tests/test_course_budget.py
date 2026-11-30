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
    old = g.ledger.begin(None, "old", "previous", "s", 10)
    g.ledger.finish(old, 16 - reserve - 1e-8, {}, "received")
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
    first = ledger.begin("previous", "worker", "a", "s", 15.88)
    with pytest.raises(BudgetDeferred):
        ledger.begin("probe", "planner", "b", "s", .2)
    hold = ledger.begin("best", "planner", "c", "s", 3.1, permit="improve")
    with pytest.raises(BudgetDeferred):
        ledger.begin("better", "patch", "d", "s", .12, permit="improve")
    ledger.finish(hold, None, {}, "transport_error")
    assert ledger.summary()["risk_reserve"] == pytest.approx(18.98)
    assert ledger.finish(hold, .02, {}, "late_usage")
    assert not ledger.finish(hold, .01, {}, "received")
    assert ledger.summary()["known_cost"] == .02
    ledger.begin("better","patch","e","s",.12,permit="improve")
    ledger.finish(first, 15.88, {}, "received")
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
    hold = ledger.begin(None, "front", "front", "s", 16)
    ledger.finish(hold,16,{},"received")
    ctrl = AdaptiveController(ctx)
    ids = [str(i) for i in range(8)]
    ctx.task_spec = TaskSpec("accuracy", ["0","1"], ["id","label"], pd.Series(["0"]*8, index=ids),
                             ["test"], "p", "hash", False)
    ctx.task_spec.validation_blocks = [ids[:4],ids[4:]]
    parent = ctx.tree.root
    for rank in range(4):
        n = mk(ctx.tree, "draft" if rank == 0 else "refine", parent, score=rank/4,
               artifact_verification={"passed":True},has_artifacts=True)
        n.structured_plan = {"next_change":{"model_def":"increase tree depth by one"}}
        out = ctx.executor.run_dir(n.id) / "out"
        out.mkdir(parents=True)
        pd.DataFrame({"id":ids, "label":(["0"]*rank + ["1"]*(4-rank))*2}).to_csv(out / "val_predictions.csv",index=False)
        selected, _ = ctrl.choose(build_state(ctx), reserve=False)
        if rank:
            assert selected.parent is n and selected.permit == "improve"
        else:
            assert selected is None
        parent = n
    other = ledger.begin("winner","review","r","s",3,permit="improve")
    ledger.finish(other,3,{},"received")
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
    held = ledger.begin(None, "front", "front", "s", 16)
    ledger.finish(held, None, {}, "transport_error")
    ctrl = AdaptiveController(ctx)
    ids = [str(i) for i in range(8)]
    ctx.task_spec = TaskSpec("accuracy", ["0","1"], ["id","label"], pd.Series(["0"]*8, index=ids),
                             ["test"], "p", "hash", False)
    ctx.task_spec.validation_blocks = [ids[:4], ids[4:]]
    for score, confidence in [(0.75,[.8,.8,.8,.45]), (0.5,[.4,.4,.6,.85])]:
        n = mk(ctx.tree, "draft", ctx.tree.root, score=score,
               has_artifacts=True, artifact_verification={"passed":True})
        n.structured_plan = {"next_change":{"model_def":"test shallower trees and compare residual errors"}}
        values = confidence * 2
        directory = ctx.executor.run_dir(n.id) / "out"
        directory.mkdir(parents=True)
        pd.DataFrame({"id":ids,"label":["0" if x >= .5 else "1" for x in values]}).to_csv(directory/"val_predictions.csv",index=False)
        pd.DataFrame({"id":ids,"0":values,"1":[1-x for x in values]}).to_csv(directory/"val_probabilities.csv",index=False)
        pd.DataFrame({"id":["test"],"0":[.6],"1":[.4]}).to_csv(directory/"test_probabilities.csv",index=False)
    selected, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert selected.parent is n and selected.permit == "complement"
    n.structured_plan = None
    selected, log = ctrl.choose(build_state(ctx), reserve=False)
    assert selected is None and log["reason"] == "no_deliverable_action"
