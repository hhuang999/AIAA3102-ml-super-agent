"""Publish a complete directory through one atomic POSIX symlink replacement."""

import json
import os
import shutil
import tempfile
from pathlib import Path

from .artifacts import payload_hash
from .utils import atomic_write_json, new_id, now_iso


def version(root):
    versions = Path(root) / "submissions"
    versions.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="version-", dir=versions))


def publish(root, directory):
    if (
        not (directory / "predictions.csv").is_file()
        or not (directory / "source.json").is_file()
    ):
        raise ValueError("incomplete submission version")
    link = Path(root) / (".publish-" + new_id())
    try:
        link.symlink_to(directory.relative_to(root), target_is_directory=True)
        os.replace(link, Path(root) / "final")
    finally:
        link.unlink(missing_ok=True)


def commit_course_bundle(root, bundle, best, info, spec, deadline):
    """Switch the single course pointer only after best, members and their receipts agree."""
    import time
    from .final import _write_member
    final = bundle / "final"
    previous = latest(root)
    score = info["validation"]["score"]
    if previous and previous.get("task_contract_hash") == spec.signature:
        prior_score = previous["validation"]["score"]
        if (score - prior_score) * (1 if spec.maximize else -1) <= 1e-12:
            return previous
    elif previous:
        raise ValueError("existing course publication uses a different task contract")
    member = next((m for m in info["members"] if m["node_id"] == best.node_id), None)
    if member is None:
        stage = bundle / "champion"
        name = _write_member(stage, best, materialize=True)
        (stage / "members" / name).rename(bundle / "best")
        shutil.rmtree(stage)
    else:
        # Both names belong to the same immutable version. No second copy of its weights.
        shutil.copytree(final / "members" / member["dir"], bundle / "best", copy_function=os.link)
    best_meta = {"node_id": best.node_id, "score": best.score, "higher_is_better": spec.maximize}
    atomic_write_json(bundle / "best/score.json", best_meta)
    info.update(task_contract_hash=spec.signature, version_id=bundle.name)
    atomic_write_json(final / "source.json", info)
    fields = dict(interface_version="1.1", higher_is_better=spec.maximize, best_node_id=best.node_id,
                  best_score=best.score, best_has_artifacts=True, final_available=True, final_kind=info["kind"],
                  final_method=info["method"], final_metric=info["metric"], final_validation_score=score)
    atomic_write_json(bundle / "status.json", fields)
    manifest = {p.relative_to(bundle).as_posix(): payload_hash(p, deadline)
                for p in bundle.rglob("*") if p.is_file()}
    # This receipt becomes visible with the pointer. Carry it through later versions
    # even when retention removes the first version's weights.
    first = (previous or {}).get("first_delivery")
    if first is None and previous is None:
        from .llm.ledger import Ledger
        ledger_path = Path(os.environ.get("SUPERAGENT_COURSE_LEDGER", root / "logs/operations.sqlite"))
        account = Ledger(ledger_path).summary() if ledger_path.is_file() else {}
        started = os.environ.get("SUPERAGENT_COURSE_STARTED")
        first = dict(version_id=bundle.name, score=score, sealed_at=now_iso(),
                     elapsed_seconds=time.monotonic() - float(started) if started is not None else None,
                     known_cost=account.get("known_cost"), risk_reserve=account.get("risk_reserve"))
    if first is not None:
        info["first_delivery"] = first
        atomic_write_json(final / "source.json", info)
        manifest["final/source.json"] = payload_hash(final / "source.json", deadline)
    atomic_write_json(bundle / "manifest.json", manifest)
    if deadline is not None and time.monotonic() >= deadline:
        return previous or {"available": False, "reason": "publication deadline"}
    publish(root, final)
    # Publications are serialized by the ranking lock; the final worker runs after ranking closes.
    # Keep the preceding verified version while removing older complete versions from this run.
    keep = {bundle.name, (previous or {}).get("version_id")}
    for old in bundle.parent.glob("version-*"):
        if old.name not in keep and not old.is_symlink() and (old / "manifest.json").is_file():
            shutil.rmtree(old, ignore_errors=True)
    return info


def incumbent(ctx, node):
    if getattr(ctx, "flags", {}).get("course"):
        from .final import Candidate, build_final
        candidate = Candidate(1, node.id, node.score, ctx.executor.run_dir(node.id) / "out",
                              node.code, node.artifact_verification)
        return build_final(ctx.paths.root, [candidate], ctx.direction.higher_is_better, ctx.cfg["final"],
                           spec=ctx.task_spec, deadline=ctx.deadline)
    dest = version(ctx.paths.root)
    shutil.copyfile(
        ctx.executor.run_dir(node.id) / "out/predictions.csv", dest / "predictions.csv"
    )
    spec = getattr(ctx, "task_spec", None)
    atomic_write_json(
        dest / "source.json",
        {
            "available": True,
            "kind": "single",
            "method": "single",
            "node_id": node.id,
            "score": node.score,
            "score_source": node.score_source,
            "metric": spec.metric if spec else None,
        },
    )
    publish(ctx.paths.root, dest)


def latest(root):
    path = Path(root) / "final"
    if (path / "predictions.csv").is_file() and (path / "source.json").is_file():
        return json.loads((path / "source.json").read_text(encoding="utf-8"))
    return None


def publish_if_better(ctx, node):
    """Commit a verified bundle. The atomic link is the authority after a crash."""
    receipt = node.artifact_verification or {}
    if not node.ok or node.score is None or not receipt.get("passed"):
        raise ValueError("single-model publication requires independent scoring and reload")
    root = ctx.paths.root
    spec = ctx.task_spec
    stop_ev = getattr(ctx, "stop_event", None)
    if stop_ev is not None and stop_ev.is_set():
        return None
    previous = latest(root)
    if previous and not ctx.direction.better(node.score, previous["score"]):
        return None
    source = ctx.executor.run_dir(node.id)
    dest = version(root)
    linked = False
    try:
        shutil.copyfile(source / "solution.py", dest / "solution.py")
        for name in ("predictions.csv", "val_predictions.csv"):
            shutil.copyfile(source / "out" / name, dest / name)
        shutil.copytree(source / "out/model", dest / "model", symlinks=True)
        expected = {"solution.py": receipt["code_sha256"], **receipt["predictions_sha256"]}
        expected.update({f"model/{k}": v for k, v in receipt["package_sha256"].items()})
        actual = {
            p.relative_to(dest).as_posix(): payload_hash(p)
            for p in dest.rglob("*") if p.is_file() and not p.is_symlink()
        }
        if expected != actual or any(p.is_symlink() for p in dest.rglob("*")):
            raise ValueError("source, predictions or model changed after verification")
        info = {
            "schema_version": 1, "available": True, "kind": "single", "method": "single",
            "version_id": dest.name, "node_id": node.id, "experiment_id": node.id,
            "metric": spec.metric, "score": node.score, "score_source": "task_contract",
            "task_contract_hash": spec.signature, "split_id": spec.signature,
            "protocol": "isolated-single-model-v1",
            "validation": {"score": node.score, "rows": len(spec.truth)},
            "submission_sha256": actual["predictions.csv"],
        }
        atomic_write_json(dest / "source.json", info)
        atomic_write_json(dest / "verification.json", receipt)
        atomic_write_json(dest / "inference_inputs.json", ctx.flags["input_manifest"].payload(inference=True))
        atomic_write_json(dest / "environment.json", ctx.flags["runtime_environment"])
        manifest = {
            p.relative_to(dest).as_posix(): {"sha256": payload_hash(p), "bytes": p.stat().st_size}
            for p in dest.rglob("*") if p.is_file()
        }
        atomic_write_json(dest / "manifest.json", {"schema_version": 1, "files": manifest})
        with ctx.flags["publish_lock"]:
            if ctx.stop_event.is_set():
                return None
            previous = latest(root)
            if previous:
                if (previous["task_contract_hash"], previous["split_id"], previous["protocol"]) != (spec.signature, spec.signature, info["protocol"]):
                    raise ValueError("incumbent uses a different task, split or verification protocol")
                if not ctx.direction.better(node.score, previous["score"]):
                    return None
            from .utils import now_iso

            publish(root, dest)
            linked = True
            atomic_write_json(root / "logs/publication.json", {**info, "switched_at": now_iso()})
            if previous:
                older = root / "logs/previous_version.json"
                if older.is_file():
                    old = root / "submissions" / json.loads(older.read_text(encoding="utf-8"))["id"]
                    for name in ("model",):
                        if (old / name).is_dir():
                            shutil.rmtree(old / name)
                atomic_write_json(older, {"id": previous["version_id"]})
        return info
    finally:
        if not linked:
            shutil.rmtree(dest)
