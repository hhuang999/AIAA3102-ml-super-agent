from types import SimpleNamespace

import numpy as np
import pandas as pd

from superagent.contract import TaskSpec
from superagent.course_selection import choose, retain_complement
from superagent.final import Candidate
from superagent.publication import commit_course_bundle
from superagent.training import prune_obsolete_checkpoints


def fixture(tmp_path):
    ids = [str(i) for i in range(100)]
    truth = np.asarray(["01", "1"] * 50)
    spec = TaskSpec("accuracy", ["01", "1"], ["id", "label"], pd.Series(truth, index=ids),
                    ["t"], "", "contract", False, course=True, validation_blocks=[ids[:50], ids[50:]])
    def node(i, errors, weak=False):
        out = tmp_path / str(i) / "out"
        out.mkdir(parents=True)
        pred = truth.copy()
        pred[errors] = np.where(pred[errors] == "1", "01", "1")
        p = np.where(pred == "1", .95, .05)
        if weak:
            p[errors] = np.where(pred[errors] == "1", .51, .49)
        pd.DataFrame({"id": ids, "label": pred}).to_csv(out / "val_predictions.csv", index=False)
        pd.DataFrame({"id": ids, "01": 1-p, "1": p}).to_csv(out / "val_probabilities.csv", index=False)
        pd.DataFrame({"id": ["t"], "01": [.3], "1": [.7]}).to_csv(out / "test_probabilities.csv", index=False)
        return SimpleNamespace(id=str(i), score=np.mean(pred == truth), has_artifacts=True,
                               artifact_verification={"passed": True, "probabilities_verified": True})
    return spec, node


def test_only_a_duplicate_loses_its_seat(tmp_path):
    spec, node = fixture(tmp_path)
    pool = [node(i, [0, 50] if i < 2 else [i, 50+i], True) for i in range(6)]
    outsider = node(6, [7, 57], True)
    context = SimpleNamespace(task_spec=spec, executor=SimpleNamespace(run_dir=lambda i: tmp_path/i),
                              cfg={"final": {"min_gain": .001}})
    assert retain_complement(context, pool+[outsider], 6)[1] == outsider
    # Equal hard outputs and different confidences are distinct members.
    path = tmp_path / "1/out/val_probabilities.csv"
    frame = pd.read_csv(path, dtype=str)
    frame.loc[0, ["01", "1"]] = ["0.4", "0.6"]
    frame.to_csv(path, index=False)
    assert retain_complement(context, pool+[outsider], 6) == pool


def test_real_champion_beats_sidecar_blend(tmp_path):
    spec, node = fixture(tmp_path)
    a = node(0, [], True)
    b = node(1, [10, 60], True)
    # Deliberately degrade only the champion's sidecar. Its official hard predictions remain perfect.
    path = tmp_path / "0/out/val_probabilities.csv"
    frame = pd.read_csv(path, dtype=str)
    frame.loc[[0, 50, 4], ["01", "1"]] = ["0.49", "0.51"]
    frame.to_csv(path, index=False)
    cands = [Candidate(i+1, n.id, n.score, tmp_path/n.id/"out", verification=n.artifact_verification)
             for i, n in enumerate([a,b])]
    cfg = {"min_validation_rows": 2, "greedy_rounds": 3, "min_gain": .001}
    chosen, info = choose(cands, {"strategy": "string_vote"}, cfg, {"candidates":[]}, spec)
    assert chosen == [(cands[0], 1.)] and info["validation"]["score"] == 1.


def test_keep_published_ensemble_and_prune_old_generation(tmp_path, monkeypatch):
    import superagent.publication as publication
    prior = {"task_contract_hash": "contract", "validation": {"score": .83}, "kind": "ensemble"}
    monkeypatch.setattr(publication, "latest", lambda _: prior)
    spec = SimpleNamespace(signature="contract", maximize=True)
    assert commit_course_bundle(tmp_path, tmp_path/"version-new", SimpleNamespace(score=.81),
                                {"validation": {"score": .82}}, spec, None) == prior
    import json
    ck = tmp_path/"checkpoints"
    ck.mkdir()
    for name in ("a"*64, "b"*64):
        (ck/name).write_text("payload")
    (ck/"checkpoint.json").write_text(json.dumps({"sha256":"b"*64}))
    prune_obsolete_checkpoints(ck)
    assert not (ck/("a"*64)).exists() and (ck/("b"*64)).is_file()


def test_content_gate_only_uses_validation_and_complete_probability_vectors(tmp_path):
    from superagent.assessment import _validate_course_content

    spec, node = fixture(tmp_path)
    n = node(0, [], True)
    out = tmp_path / n.id / "out"
    # A different test cohort can legitimately receive one class throughout.
    pd.DataFrame({"id": list("abcde"), "label": ["1"] * 5}).to_csv(out / "predictions.csv", index=False)
    _validate_course_content(spec, out, .95)
    spec.probability = True
    spec.metric = "log_loss"
    spec.classes = ["01", "1", "z"]
    spec.columns = ["id", *spec.classes]
    p = np.tile([[.8, .1, .1], [.1, .8, .1]], (50, 1))
    frame = pd.DataFrame(p, columns=spec.classes, index=spec.truth.index.rename("id"))
    frame.to_csv(out / "val_predictions.csv")
    _validate_course_content(spec, out, .95)  # constant last probability column is valid
    frame.loc[:, :] = [.1, .8, .1]
    frame.to_csv(out / "val_predictions.csv")
    import pytest
    with pytest.raises(ValueError, match="constant validation probability"):
        _validate_course_content(spec, out, .95)
