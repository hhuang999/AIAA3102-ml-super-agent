import errno
import json
import os
import shutil

import pytest

from superagent_adapter.course.back.core11 import _plain_tree, _verify_member_receipt


def test_sealed_weights_do_not_require_a_second_allocation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "weights").write_bytes(b"model")
    real_copy = shutil.copy2
    def disk_full(*args):
        raise OSError(errno.ENOSPC, "disk full")
    monkeypatch.setattr(shutil, "copy2", disk_full)
    _plain_tree(source, tmp_path / "linked", immutable_artifacts=source)
    assert (tmp_path / "linked/weights").samefile(source / "weights")
    monkeypatch.setattr(shutil, "copy2", real_copy)
    def cross_device(*args):
        raise OSError(errno.EXDEV, "different devices")
    monkeypatch.setattr(os, "link", cross_device)
    _plain_tree(source, tmp_path / "copied", immutable_artifacts=source)
    assert not (tmp_path / "copied/weights").samefile(source / "weights")
    shutil.rmtree(source)
    assert (tmp_path / "linked/weights").read_bytes() == (tmp_path / "copied/weights").read_bytes() == b"model"


@pytest.mark.parametrize("damaged", ["weights", "solution.py", "test_probabilities.csv", "val_predictions.csv"])
def test_replay_receipt_must_match_committed_files(tmp_path, damaged):
    member = tmp_path / "member"
    member.mkdir()
    outputs = ["predictions.csv", "val_predictions.csv", "val_probabilities.csv", "test_probabilities.csv"]
    sealed = {"member/" + name: "ok" for name in [*outputs, "solution.py", "artifacts/weights"]}
    receipt = dict(passed=True, reloaded_predictions_match=True, corrupt_weights_rejected=True,
                   probabilities_verified=True, code_sha256="ok", package_sha256={"weights": "ok"},
                   predictions_sha256={name: "ok" for name in outputs})
    (member / "artifact_verification.json").write_text(json.dumps(receipt))
    _verify_member_receipt(tmp_path, "member", sealed, uses_sidecars=True)
    sealed["member/" + ("artifacts/weights" if damaged == "weights" else damaged)] = "changed"
    with pytest.raises(ValueError, match="differ"):
        _verify_member_receipt(tmp_path, "member", sealed, uses_sidecars=True)
