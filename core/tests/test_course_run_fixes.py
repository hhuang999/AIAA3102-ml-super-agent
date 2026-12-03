"""Regression tests for bugs discovered during official AIAA 3102 course runs."""
from __future__ import annotations

from pathlib import Path
import sys
import yaml

from superagent.bookkeeping import after_assessment_files, update_rankings
from superagent.control.adaptive import AdaptiveController, Snapshot, rank_proposals
from superagent.control.state import build_state
from superagent.isolation import Bubblewrap
from superagent.prompts.blocks import GPU_HABITS

from helpers import cfg, make_ctx, mk


def _ok_node(ctx, score: float, kind: str = "draft", parent=None):
    return mk(ctx.tree, kind, parent or ctx.tree.root, score=score)


def test_deberta_catalog_and_gpu_prompt_enforce_float32_and_no_silent_fallback():
    cat_path = Path(__file__).resolve().parents[1] / "superagent/resources/method_catalog.yaml"
    entries = yaml.safe_load(cat_path.read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in entries}
    deb = by_id["text_deberta_v3_base_finetune"]
    assert ".float()" in deb["example"]
    assert "float32" in deb["pitfalls"].lower()
    assert "tf-idf" in deb["pitfalls"].lower()
    for tid in ("text_modernbert_base_finetune", "text_xlm_roberta_base_finetune"):
        assert ".float()" in by_id[tid]["example"]
    assert ".float()" in GPU_HABITS
    assert "DeBERTa-v3" in GPU_HABITS
    assert "silently fall back" in GPU_HABITS


def test_checkpoint_retention_prunes_failed_and_non_top_checkpoints(tmp_path):
    ctx = make_ctx(tmp_path, cfg_over={"execution__keep_artifacts_top_k": 1, "search__top_per_branch": 1})
    top_node = _ok_node(ctx, 0.90)
    weak_node = mk(ctx.tree, "refine", top_node, 0.70)
    failed_node = mk(ctx.tree, "refine", top_node, score=None, failed=True)

    for n in (top_node, weak_node, failed_node):
        d = ctx.executor.prepare_run_dir(n.id, "# x\n")
        (d / "out" / "predictions.csv").write_text("id,label\nr0,1\n")
        (d / "out" / "model").mkdir()
        (d / "out" / "model" / "w.bin").write_text("w")
        (d / "checkpoints").mkdir()
        (d / "checkpoints" / "ckpt.pt").write_text("big")
        after_assessment_files(ctx, n)

    # Failed node checkpoints must be removed immediately after assessment.
    assert not (ctx.executor.run_dir(failed_node.id) / "checkpoints").exists()

    update_rankings(ctx, top_node)
    update_rankings(ctx, weak_node)

    # Top node keeps model and checkpoints; weak non-top non-resumable node prunes both.
    assert (ctx.executor.run_dir(top_node.id) / "out" / "model" / "w.bin").exists()
    assert (ctx.executor.run_dir(top_node.id) / "checkpoints" / "ckpt.pt").exists()
    assert not (ctx.executor.run_dir(weak_node.id) / "out" / "model").exists()
    assert not (ctx.executor.run_dir(weak_node.id) / "checkpoints").exists()


def test_checkpoint_retention_clears_can_continue_and_respects_pending(tmp_path):
    ctx = make_ctx(tmp_path, cfg_over={"execution__keep_artifacts_top_k": 1, "search__top_per_branch": 10})
    nodes = [_ok_node(ctx, 0.90 - i * 0.01) for i in range(10)]
    pruned = nodes[-1]
    pending = nodes[-2]
    pruned.checkpoint = {"can_continue": True}
    pending.checkpoint = {"can_continue": True}
    pending.pending_children = 1
    for n in nodes:
        d = ctx.executor.prepare_run_dir(n.id, "# x\n")
        (d / "checkpoints").mkdir(exist_ok=True)
        (d / "checkpoints" / "ckpt.pt").write_text("big")
        update_rankings(ctx, n)
    assert not (ctx.executor.run_dir(pruned.id) / "checkpoints").exists()
    assert pruned.checkpoint["can_continue"] is False
    assert (ctx.executor.run_dir(pending.id) / "checkpoints" / "ckpt.pt").exists()
    assert pending.checkpoint["can_continue"] is True


def test_unrecovered_root_draft_formal_priority_and_second_repair():
    c = cfg()
    assert c["search"]["max_repairs_per_node"] == 1
    ok_d1 = {
        "operation_id": "op_d1",
        "node_id": "n_d1",
        "parent_id": "root",
        "action": "draft",
        "source": "generated",
        "method": "modernbert",
        "deliverable": True,
        "score_verified": True,
        "score": 0.76,
        "gain": None,
        "seed": 42,
        "split_id": "s1",
        "metric": "accuracy",
        "source_sha256": "abc",
        "trial_id": "t1",
        "rung": 0,
        "trial_signature": None,
        "checkpoint": None,
        "seconds": 10.0,
        "status": "completed",
        "branch_id": 1,
    }
    failed_d2 = {
        **ok_d1,
        "operation_id": "op_d2",
        "node_id": "n_d2",
        "method": "deberta",
        "deliverable": False,
        "score_verified": False,
        "score": None,
        "status": "failed",
        "branch_id": 2,
    }
    failed_r1 = {
        **failed_d2,
        "operation_id": "op_r1",
        "node_id": "n_r1",
        "parent_id": "n_d2",
        "action": "repair",
    }
    # Even after first repair on unrecovered root branch 2 fails, a second repair is proposed at Tier 1.
    snap = Snapshot(
        as_of_seq=3,
        facts=(ok_d1, failed_d2, failed_r1),
        tried=frozenset(),
        repairable=None,
        incumbent=0.76,
        api_available=True,
        dispatched=3,
        resumable=frozenset(),
    )
    props, _, _ = rank_proposals(snap, (), c, True)
    r2 = [p for p in props if p.parent_id == "n_r1" and p.action == "repair"]
    assert len(r2) == 1
    # Must outrank ordinary Tier-2 refine on branch 1.
    r2_idx = props.index(r2[0])
    d1_refines = [i for i, p in enumerate(props) if p.parent_id == "n_d1" and p.action == "refine"]
    assert d1_refines and r2_idx < d1_refines[0]
    # After the second repair also fails, stop repairing the broken root branch.
    failed_r2 = {**failed_r1, "operation_id": "op_r2", "node_id": "n_r2", "parent_id": "n_r1"}
    snap3 = Snapshot(
        as_of_seq=4,
        facts=(ok_d1, failed_d2, failed_r1, failed_r2),
        tried=frozenset(),
        repairable=None,
        incumbent=0.76,
        api_available=True,
        dispatched=4,
        resumable=frozenset(),
    )
    props3, _, _ = rank_proposals(snap3, (), c, True)
    assert not any(p.parent_id == "n_r2" and p.action == "repair" for p in props3)


def test_unrecovered_root_draft_nonformal_allows_second_repair_with_boost(tmp_path):
    ctx = make_ctx(tmp_path, cfg_over={"search__max_repairs_per_node": 1, "search__max_drafts": 2})
    ctrl = AdaptiveController(ctx)
    ok_b1 = mk(ctx.tree, "draft", ctx.tree.root, score=0.76)
    d2 = mk(ctx.tree, "draft", ctx.tree.root, score=None, failed=True)
    r1 = mk(ctx.tree, "repair", d2, score=None, failed=True)
    assert ok_b1.branch_id != d2.branch_id
    assert r1.branch_id == d2.branch_id

    state = build_state(ctx)
    with ctx.tree.lock:
        choice, meta = ctrl.choose(state, reserve=False)
    assert choice is not None
    # Verify the boosted unrecovered root repair offer is present with default max_repairs_per_node=1.
    cands = [choice] + list(meta.get("alternatives") or [])
    r2_found = any(
        (getattr(c, "parent", None) is not None and c.parent.id == r1.id and c.action == "repair" and "unrecovered root branch" in c.reason)
        or (isinstance(c, dict) and c.get("parent") == r1.id and c.get("action") == "repair" and "unrecovered root branch" in c.get("reason", ""))
        for c in cands
    )
    assert r2_found
    # After 2 failed repairs, the boost stops and priority drops back to ordinary repair.
    r2 = mk(ctx.tree, "repair", r1, score=None, failed=True)
    ctx.cfg["search"]["max_refinements_per_node"] = 0
    with ctx.tree.lock:
        choice3, _ = ctrl.choose(build_state(ctx), reserve=False)
    assert choice3 is not None and choice3.parent.id == r2.id and choice3.action == "repair"
    assert "unrecovered root branch" not in choice3.reason


def test_bubblewrap_mounts_sys_and_uv_symlink_prefix(tmp_path, monkeypatch):
    bwrap = tmp_path / "bwrap"
    bwrap.write_text("#!/bin/sh\n")
    bwrap.chmod(0o755)

    real_py_dir = tmp_path / "uv" / "cpython-3.12.16"
    (real_py_dir / "bin").mkdir(parents=True)
    real_exe = real_py_dir / "bin" / "python3.12"
    real_exe.write_text("#!/bin/sh\n")
    alias_dir = tmp_path / "uv" / "cpython-3.12"
    alias_dir.symlink_to(real_py_dir)
    venv_dir = tmp_path / "venv"
    (venv_dir / "bin").mkdir(parents=True)
    venv_py = venv_dir / "bin" / "python"
    venv_py.symlink_to(alias_dir / "bin" / "python3.12")

    monkeypatch.setattr("superagent.isolation.shutil.which", lambda name: str(bwrap) if name == "bwrap" else None)
    monkeypatch.setattr("superagent.isolation.sys.platform", "linux")
    monkeypatch.setattr("superagent.isolation.sys.prefix", str(venv_dir))
    monkeypatch.setattr("superagent.isolation.sys.base_prefix", str(real_py_dir))
    monkeypatch.setattr("superagent.isolation.sys.executable", str(venv_py))
    monkeypatch.setattr("superagent.isolation.Bubblewrap._preflight", lambda self, forbidden: None)

    tr, inf, forb = tmp_path / "tr", tmp_path / "inf", tmp_path / "forb"
    for d in (tr, inf, forb):
        d.mkdir(parents=True, exist_ok=True)
    b = Bubblewrap(tr, inf, forb, num_gpus=2)
    rt = b.runtime
    assert "--ro-bind" in rt and "/sys" in rt
    assert "--symlink" in rt and str(alias_dir) in rt
def test_thinking_disable_compat_payload_for_third_party_endpoints(monkeypatch):
    import asyncio
    import json
    import httpx
    import openai
    from superagent.llm.async_transport import AsyncDeepSeekTransport
    from superagent.llm.gateway import OpenAITransport, _needs_compat_thinking_disable

    assert not _needs_compat_thinking_disable("https://api.deepseek.com")
    assert not _needs_compat_thinking_disable("https://api.deepseek.com/v1")
    assert not _needs_compat_thinking_disable("https://fixture.invalid")
    assert not _needs_compat_thinking_disable("http://127.0.0.1:8000/v1")
    assert not _needs_compat_thinking_disable("http://localhost:8000/v1")
    assert _needs_compat_thinking_disable("https://amr-link.open-design.ai/v1")
    assert _needs_compat_thinking_disable("https://aigc-api.hkust-gz.edu.cn/api/v2")

    captured = []

    def handle(req):
        captured.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "id": "r1",
                "model": "deepseek-v4.1-flash",
                "object": "chat.completion",
                "created": 1,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    real_sync = openai.OpenAI
    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: real_sync(http_client=httpx.Client(transport=httpx.MockTransport(handle)), **kw),
    )

    req_off = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0.0, "thinking": False, "stream": False, "json_mode": False}
    req_on = {**req_off, "thinking": True, "reasoning_effort": "high"}

    # Official DeepSeek and local/test fixtures keep original minimal payload.
    OpenAITransport("https://api.deepseek.com", "k", 5)(req_off)
    OpenAITransport("https://fixture.invalid", "k", 5)(req_off)
    OpenAITransport("http://127.0.0.1:8080/v1", "k", 5)(req_off)
    # Non-official gateways (amr_link, hkust_aigc) get unified disable fields when thinking=False, unchanged when thinking=True.
    OpenAITransport("https://amr-link.open-design.ai/v1", "k", 5)(req_off)
    OpenAITransport("https://aigc-api.hkust-gz.edu.cn/api/v2", "k", 5)(req_off)
    OpenAITransport("https://amr-link.open-design.ai/v1", "k", 5)(req_on)

    for idx in (0, 1, 2):
        assert captured[idx]["thinking"] == {"type": "disabled"}
        assert "chat_template_kwargs" not in captured[idx]
        assert "reasoning_effort" not in captured[idx]
    for idx in (3, 4):
        assert captured[idx]["thinking"] == {"type": "disabled"}
        assert captured[idx]["reasoning_effort"] == "none"
        assert captured[idx]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured[5]["thinking"] == {"type": "enabled"}
    assert captured[5]["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in captured[5]

    # Verify AsyncDeepSeekTransport._chat applies the same rule.
    async_captured = []

    async def async_handle(req):
        async_captured.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "id": "r2",
                "model": "deepseek-v4.1-flash",
                "object": "chat.completion",
                "created": 1,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    real_async = openai.AsyncOpenAI
    monkeypatch.setattr(
        openai,
        "AsyncOpenAI",
        lambda **kw: real_async(http_client=httpx.AsyncClient(transport=httpx.MockTransport(async_handle)), **kw),
    )
    limits = {"read_idle_seconds": 5.0, "connect_seconds": 5.0, "pool_seconds": 5.0, "model_idle_seconds": 5.0}
    async def _noop_receive(_):
        return None
    for url in ("https://api.deepseek.com", "https://amr-link.open-design.ai/v1"):
        tr = AsyncDeepSeekTransport(url, "k", limits, 1)
        try:
            asyncio.run_coroutine_threadsafe(tr._chat(req_off, _noop_receive, {}, 5.0), tr.loop).result(timeout=5)
        finally:
            tr.close()
    assert "chat_template_kwargs" not in async_captured[0] and "reasoning_effort" not in async_captured[0]
    assert async_captured[1]["thinking"] == {"type": "disabled"}
    assert async_captured[1]["reasoning_effort"] == "none"
    assert async_captured[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_course_final_19cny_amr_config_schema_and_pricing():
    from superagent.config import build_config

    cfg_path = Path(__file__).resolve().parents[1] / "configs/course_final_19cny_amr.yaml"
    c = build_config(cfg_path, environ={})
    assert c["run"]["time_limit_seconds"] == 604800
    assert c["run"]["max_steps"] == 500
    assert c["resources"] == {"num_gpus": 4, "num_cpus": 32, "parallel": 4}
    assert c["execution"]["script_timeout_seconds"] == 1800
    assert c["llm"]["base_url"] == "https://amr-link.open-design.ai/v1"
    assert c["llm"]["api_key_env"] == "DEEPSEEK_AMR_API_KEY"
    for grp in ("generation", "judgement"):
        g = c["llm"][grp]
        assert g["model"] == "deepseek-v4.1-flash"
        assert (g["input_price_per_million"], g["cached_input_price_per_million"], g["output_price_per_million"]) == (1.0, 1.0, 4.0)
    assert c["llm"]["role_policy"]["patch_coder"]["thinking"] == "disabled"
    assert c["llm"]["role_policy"]["repair_coder"]["thinking"] == "disabled"
    assert c["operators"]["borrow"]["start_fraction"] == 0.0
    assert c["operators"]["synthesis"]["window"] == [0.0, 1.0]
    assert c["pretrained"]["mode"] == "catalog"
    cap = c["control"]["cost_cap"]
    assert cap["mode"] == "enforce" and cap["limit"] == 20.0 and cap["warn_fraction"] == 0.95 and cap["stop_on_warning"] is True


def test_compute_top_deduplicates_prediction_clones_and_keeps_distinct_peers(tmp_path):
    import numpy as np
    import pandas as pd
    from helpers import make_ctx, mk
    from superagent.bookkeeping import compute_top

    ctx = make_ctx(
        tmp_path,
        cfg_over={"search__top_list_size": 3, "search__top_per_branch": 2},
    )
    rng = np.random.default_rng(7)
    n_rows = 60
    ids = [f"v{i}" for i in range(n_rows)]
    y_base = rng.integers(0, 2, n_rows)
    p1_base = np.where(y_base == 1, 0.85, 0.15)

    def _write_node(nid: str, branch: int, score: float, preds, p1):
        node = mk(ctx.tree, "draft", ctx.tree.root, score=score, id=nid, branch_id=branch)
        out = ctx.executor.run_dir(nid) / "out"
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": ids, "target": preds}).to_csv(out / "val_predictions.csv", index=False)
        pd.DataFrame({"id": ids, "0": 1.0 - p1, "1": p1}).to_csv(out / "val_probabilities.csv", index=False)
        return node

    # n1: best node in branch 1
    _write_node("n1", 1, 0.810, y_base, p1_base)
    # n2: exact clone of n1 in branch 1 -> must be skipped without consuming branch 1 quota
    _write_node("n2", 1, 0.809, y_base, p1_base.copy())
    # n3: same discrete argmax as n1, but meaningfully different soft probabilities (prob_mad = 0.08 >= 0.005) -> keep
    p1_cal = np.where(y_base == 1, 0.77, 0.23)
    _write_node("n3", 1, 0.805, y_base, p1_cal)
    # n4: distinct branch 2 model -> pulled into top_list[:3] because n2 was deduplicated
    y_b2 = y_base.copy()
    y_b2[:10] = 1 - y_b2[:10]
    p1_b2 = np.where(y_b2 == 1, 0.80, 0.20)
    _write_node("n4", 2, 0.800, y_b2, p1_b2)

    top_ids = [n.id for n in compute_top(ctx)]
    assert top_ids == ["n1", "n3", "n4"]


def test_dedup_continuous_clones_and_regression_scale(tmp_path):
    import numpy as np
    import pandas as pd
    from superagent.metrics import is_duplicate_signature, load_pred_signature

    rng = np.random.default_rng(11)
    n_rows = 80
    ids = [f"r{i}" for i in range(n_rows)]

    # Multiclass probabilities
    logits = rng.normal(0, 1, (n_rows, 3))
    p = np.exp(logits)
    p = p / p.sum(axis=1, keepdims=True)
    p_near = np.clip(p + rng.normal(0, 1e-5, p.shape), 1e-6, 1.0)
    p_near = p_near / p_near.sum(axis=1, keepdims=True)
    p_diff = np.clip(p + rng.normal(0, 0.06, p.shape), 1e-6, 1.0)
    p_diff = p_diff / p_diff.sum(axis=1, keepdims=True)

    for name, mat in (("p0", p), ("p_near", p_near), ("p_diff", p_diff)):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame({"id": ids, "A": mat[:, 0], "B": mat[:, 1], "C": mat[:, 2]}).to_csv(
            d / "val_predictions.csv", index=False
        )
    s0 = load_pred_signature(tmp_path / "p0")
    s_near = load_pred_signature(tmp_path / "p_near")
    s_diff = load_pred_signature(tmp_path / "p_diff")
    assert is_duplicate_signature(s0, s_near) is True
    assert is_duplicate_signature(s0, s_diff) is False

    # Small-scale regression (std ~ 0.002): mad = 0.0005 is 25% of std -> must NOT be flagged duplicate
    y_reg = rng.normal(0.0, 0.002, n_rows)
    y_reg_distinct = y_reg + rng.normal(0.0, 0.0006, n_rows)
    y_reg_clone = y_reg + rng.normal(0.0, 1e-7, n_rows)
    for name, arr in (("r0", y_reg), ("r_distinct", y_reg_distinct), ("r_clone", y_reg_clone)):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame({"id": ids, "val": arr}).to_csv(d / "val_predictions.csv", index=False)
    sr0 = load_pred_signature(tmp_path / "r0")
    sr_dist = load_pred_signature(tmp_path / "r_distinct")
    sr_clone = load_pred_signature(tmp_path / "r_clone")
    assert is_duplicate_signature(sr0, sr_clone) is True
    assert is_duplicate_signature(sr0, sr_dist) is False


def test_build_final_deduplicates_clones_before_ensembling(tmp_path):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import log_loss
    from superagent.final import Candidate, build_final

    rng = np.random.default_rng(21)
    rows = 400
    ids = [f"v{i}" for i in range(rows)]
    y = rng.integers(0, 3, rows)
    classes = ["A", "B", "C"]
    cols = ["id"] + classes
    onehot = np.eye(3)[y].astype(int)
    tid = [f"t{i}" for i in range(40)]

    def _mk_cand(name: str, rank: int, noise: float, copy_from=None):
        out = tmp_path / name / "out"
        out.mkdir(parents=True)
        if copy_from is not None:
            for f in copy_from.iterdir():
                if f.is_file():
                    (out / f.name).write_bytes(f.read_bytes())
            (out / "model").mkdir()
            (out / "model" / "w.bin").write_text("x")
            return out, None
        logits = rng.normal(0, 1, (rows, 3))
        logits[np.arange(rows), y] += 2.0
        logits += rng.normal(0, noise, logits.shape)
        p = np.exp(logits)
        p = p / p.sum(axis=1, keepdims=True)
        tlogits = rng.normal(0, 1, (len(tid), 3))
        tp = np.exp(tlogits)
        tp = tp / tp.sum(axis=1, keepdims=True)
        pd.DataFrame(np.c_[ids, p], columns=cols).to_csv(out / "val_predictions.csv", index=False)
        pd.DataFrame(np.c_[ids, onehot], columns=cols).to_csv(out / "val_labels.csv", index=False)
        pd.DataFrame(np.c_[tid, tp], columns=cols).to_csv(out / "predictions.csv", index=False)
        (out / "model").mkdir()
        (out / "model" / "w.bin").write_text("x")
        return out, float(log_loss(y, p, labels=[0, 1, 2]))

    m0_out, s0 = _mk_cand("m0", 1, 1.0)
    m1_out, s1 = _mk_cand("m1", 2, 1.1)
    m2_out, s2 = _mk_cand("m2", 3, 1.2)
    distinct = sorted([(m0_out, s0, "n0"), (m1_out, s1, "n1"), (m2_out, s2, "n2")], key=lambda x: x[1])
    clone_out, _ = _mk_cand("clone_of_best", 2, 0.0, copy_from=distinct[0][0])

    cands = [
        Candidate(rank=1, node_id=distinct[0][2], score=distinct[0][1], out_dir=distinct[0][0], code="print(1)"),
        Candidate(rank=2, node_id="clone_best", score=distinct[0][1], out_dir=clone_out, code="print(1)"),
        Candidate(rank=3, node_id=distinct[1][2], score=distinct[1][1], out_dir=distinct[1][0], code="print(1)"),
        Candidate(rank=4, node_id=distinct[2][2], score=distinct[2][1], out_dir=distinct[2][0], code="print(1)"),
    ]
    cfg = {"enabled": True, "allow_ensemble": True, "min_validation_rows": 50, "member_overlap": 0.9,
           "min_gain": 0.0001, "greedy_rounds": 20}
    info = build_final(tmp_path / "run", cands, False, cfg)
    assert info["kind"] == "ensemble"
    assert info["validation"]["deduplicated_members"] == ["clone_best"]
    assert "clone_best" not in info["validation"]["members_considered"]
    assert all(m["node_id"] != "clone_best" for m in info["members"])
