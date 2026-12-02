"""Exercise the course SDK send, concurrent admission and retry with one tiny paid response.

Run in the project's configured environment. Only a constant public prompt is sent.
The synthetic opening balance makes the test exercise RMB 19 without spending RMB 19.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time

from superagent.config import apply_course_budget, build_config
from superagent.llm.gateway import LLMGateway, OpenAITransport, TransientAPIError, call_cost, request_reserve
from superagent.llm.ledger import DeferredCall, Ledger


def exercise(workspace, cfg, transport):
    workspace.mkdir(parents=True, exist_ok=False)
    llm = cfg["llm"]
    role = "direction_judge"
    llm["role_policy"][role]["max_output_tokens"] = 64
    llm["api_retry_delay_seconds"] = 0
    llm["api_max_retries"] = 1
    system, user = "Reply with OK.", "Check."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    limit = cfg["control"]["cost_cap"]["limit"]
    reserve = request_reserve(llm["judgement"], messages, 64)
    prior = Ledger(workspace / "front" / "logs" / "operations.sqlite")
    prior.limit = limit
    unknown_front = 0.01
    known_front = round(limit - 1.25 * reserve - unknown_front, 8)
    for cost, risk in ((known_front, known_front), (None, unknown_front)):
        attempt = prior.begin(None, "course_spec_writer", "opening", "synthetic", risk)
        prior.finish(attempt, cost, None, "received" if cost is not None else "transport_error")

    peers_denied = threading.Event()
    start = threading.Barrier(4)
    lock = threading.Lock()
    denials = []
    receipts = []

    def lose_receipt(request):
        # Keep the only admitted request in flight until its three peers have tried.
        if not peers_denied.wait(10):
            raise RuntimeError("other workers failed to reach the budget gate")
        sent_at = time.time()
        receipt = transport(request)
        finished_at = time.time()
        receipts.append({"prompt": receipt.prompt_tokens, "output": receipt.completion_tokens,
                         "provider_id": receipt.provider_id, "model": receipt.returned_model,
                         "sent_at": sent_at, "finished_at": finished_at})
        # The provider did run; simulate losing the reply on the client side.
        raise TransientAPIError("injected loss after provider response")

    gate = LLMGateway(llm, workspace / "core" / "logs" / "llm_calls.jsonl", lose_receipt,
                      fit_output_to_budget=cfg["control"]["adaptive"]["search_until_budget"])
    gate.ledger.limit = limit
    gate.ledger.carry_spec_attempts(prior.path)

    def worker(i):
        start.wait(timeout=10)
        try:
            gate.text(role, system, user, f"worker-{i}")
        except DeferredCall as exc:
            if "cost limit" not in str(exc):
                raise
            with lock:
                denials.append(i)
                if len(denials) == 3:
                    peers_denied.set()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))
    summary = gate.ledger.summary()
    if len(receipts) != 1 or len(denials) != 4 or summary["unknown_or_inflight"] != 2:
        raise AssertionError((receipts, denials, summary))
    receipt, = receipts
    actual = call_cost(llm["judgement"], receipt["prompt"], receipt["output"])
    exposure = summary["known_cost"] + summary["risk_reserve"]
    if actual is None or not 0 < actual <= reserve or not exposure <= limit < exposure + reserve:
        raise AssertionError((receipt, actual, reserve, exposure, limit))
    result = {"limit_cny": limit, "synthetic_front_cost": known_front, "synthetic_front_unknown": unknown_front,
              "workers": 4, "peers_denied_in_flight": 3, "retry_denied_after_injected_loss": True,
              "actual_sends": len(receipts), "provider_receipt": receipt, "actual_course_cost": actual,
              "request_reserve": reserve, "ledger_exposure": exposure}
    (workspace / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path, help="a new, separate experiment directory")
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[2] / "configs" / "course_final_19cny.yaml"
    cfg = build_config(config)
    apply_course_budget(cfg)
    llm = cfg["llm"]
    transport = OpenAITransport(llm["base_url"], os.environ[llm["api_key_env"]], timeout=60)
    try:
        print(json.dumps(exercise(args.workspace, cfg, transport), indent=2))
    finally:
        transport.close()


if __name__ == "__main__":
    main()
