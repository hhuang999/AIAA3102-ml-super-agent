from pathlib import Path

import pytest

from acceptance.course_budget_probe import exercise
from superagent.config import apply_course_budget, build_config
from superagent.errors import ConfigError
from superagent.experience import make_embedder
from superagent.llm.gateway import LLMGateway, TransportResponse, request_reserve
from superagent.llm.ledger import BudgetUnavailable, DeferredCall, fingerprint


@pytest.mark.parametrize("configured, expected", [(None, 19.0), (1.0, 1.0), (20.0, 19.0)])
def test_course_price_and_ceiling(configured, expected):
    cfg = build_config()
    if configured:
        cfg["control"]["cost_cap"].update(mode="off", limit=configured)
    cfg["llm"]["generation"]["cached_input_price_per_million"] = 0.02
    apply_course_budget(cfg)
    cap = cfg["control"]["cost_cap"]
    assert (cap["limit"], cap["mode"]) == (expected, "enforce")
    assert cfg["llm"]["generation"]["cached_input_price_per_million"] == 1


@pytest.mark.parametrize("role", ["generation", "judgement", "patch_coder"])
def test_unknown_course_model_rejected_before_dispatch(role):
    cfg = build_config()
    container = cfg["llm"] if role in {"generation", "judgement"} else cfg["llm"]["role_policy"]
    container[role]["model"] = "unpriced"
    with pytest.raises(ConfigError, match="course price card unavailable"):
        apply_course_budget(cfg)


def test_course_experience_uses_keyword_retrieval_even_with_cached_weights(tmp_path):
    cfg = build_config()
    assert cfg["experience"]["vector"]["enabled"]
    cfg["experience"]["vector"]["model"] = str(tmp_path)
    apply_course_budget(cfg)
    assert cfg["experience"]["enabled"] and not cfg["experience"]["vector"]["enabled"]
    assert make_embedder(cfg["experience"], str(tmp_path), None) is None


def test_front_core_concurrency_and_lost_response(tmp_path):
    cfg = build_config(Path(__file__).resolve().parents[1] / "configs/course_final_19cny.yaml")
    apply_course_budget(cfg)
    result = exercise(tmp_path / "probe", cfg, lambda req: TransportResponse("OK", "stop", 11, 1))
    assert result["actual_course_cost"] == 0.000015
    assert result["ledger_exposure"] == pytest.approx(18.999915)


def test_isolated_gateway_uses_same_gate_and_settles_final_receipt(tmp_path):
    class Transport:
        def invoke(self, request, cancel, begin, receive, finish):
            attempt = begin()
            receive(attempt, {"input_tokens": 10, "output_tokens": 1, "cached_input_tokens": 5})
            finish(attempt, "received", "stop", 1)
            return TransportResponse("OK", "stop", 10, 1, cached_tokens=5)

    cfg = build_config()
    apply_course_budget(cfg)
    g = LLMGateway(cfg["llm"], tmp_path / "calls.jsonl", Transport(), run_id="test")
    g.ledger.limit = 0.000001
    with pytest.raises(DeferredCall, match="cost limit"):
        g.text("direction_judge", "s", "u", "op")
    assert g.ledger.summary()["unknown_or_inflight"] == 0
    g.ledger.limit = 19
    assert g.text("direction_judge", "s", "u", "op").content == "OK"
    assert g.ledger.summary()["known_cost"] == pytest.approx(0.000014)


def test_tail_reservation_fits_the_sent_request_and_reopens_after_settlement(tmp_path):
    cfg = build_config()
    group = cfg["llm"]["generation"]
    messages = [{"role": "system", "content": "分类"}, {"role": "user", "content": "fit"}]
    request = {"role": "patch_coder", "messages": messages, "max_tokens": 32768}
    gate = LLMGateway(cfg["llm"], tmp_path / "calls.jsonl", None, fit_output_to_budget=True)
    gate.ledger.limit = request_reserve(group, messages, 3000) + 1e-8
    first, signature = gate._reserve_attempt(request, group, "a", "first", 32768)
    assert request["max_tokens"] == 3000 and signature == fingerprint(request)
    with pytest.raises(BudgetUnavailable) as denied:
        gate._reserve_attempt(dict(request), group, "b", "peer", 32768)
    assert denied.value.temporary
    with gate.ledger.db() as db:
        assert db.execute("select fingerprint,reserve from attempts").fetchone() == (
            signature, request_reserve(group, messages, 3000))
    gate.ledger.finish(first, .001, {"prompt_tokens": 200, "completion_tokens": 200}, "received")
    second, _ = gate._reserve_attempt(request, group, "b", "peer", 32768)
    assert 1024 <= request["max_tokens"] < 3000
    gate.ledger.finish(second, None, None, "transport_error")
    with pytest.raises(BudgetUnavailable) as denied:
        gate._reserve_attempt(dict(request), group, "b", "retry", 32768)
    assert not denied.value.temporary
    account = gate.ledger.summary()
    assert account["known_cost"] + account["risk_reserve"] <= gate.ledger.limit
