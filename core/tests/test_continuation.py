import pytest
from superagent.executor import Executor
from superagent.training import checkpoint, verify_continuation
from test_contract_pipeline import create
from superagent.contract import load_spec


def test_checkpoint_replacement_preserves_last_commit_and_reclaims_space(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from superagent import training

    directory = tmp_path / "checkpoints"
    monkeypatch.setenv("SUPERAGENT_CHECKPOINT_DIR", str(directory))
    monkeypatch.setenv("SUPERAGENT_TRIAL_SIGNATURE", "trial")
    monkeypatch.setenv("SUPERAGENT_RUNG", "0")
    monkeypatch.delenv("SUPERAGENT_SMOKE", raising=False)

    def save(i):
        payload = tmp_path / f"epoch{i}"
        payload.write_bytes(bytes([i]) * 1024)
        training.save_checkpoint(payload, epoch=i, next_seconds=1, delivery_seconds=1)

    save(1)
    previous = checkpoint(directory, "trial")

    def disk_full(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(training, "atomic_write_json", disk_full)
        with pytest.raises(OSError, match="disk full"):
            save(2)
    assert checkpoint(directory, "trial") == previous
    assert not (directory / ".checkpoint.pending").exists()
    assert [p.name for p in directory.iterdir() if len(p.name) == 64] == [previous["sha256"]]
    note = directory / "trainer.log"
    note.touch()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, range(3, 9)))
    record = checkpoint(directory, "trial")
    blobs = [p for p in directory.iterdir() if len(p.name) == 64]
    assert len(blobs) == 1 and blobs[0].name == record["sha256"]
    assert blobs[0].read_bytes() == (tmp_path / f"epoch{record['epoch']}").read_bytes()
    assert note.exists()


def test_two_real_subprocess_rungs_and_stale_checkpoint(tmp_path):
    task = tmp_path / "task"
    create(task)
    spec = load_spec(task, task / "data")
    ex = Executor(tmp_path / "runs", task / "data", 1, 1, 0, {})
    code = (task / "baseline.py").read_text()
    previous = None
    previous_record = None
    for i in range(2):
        directory = ex.run_dir(str(i)) / "checkpoints"
        env = dict(
            SUPERAGENT_TRIAL_SIGNATURE=spec.signature,
            SUPERAGENT_CHECKPOINT_DIR=str(directory),
            SUPERAGENT_RUNG=str(i),
            SUPERAGENT_DELIVERY_SECONDS="2",
        )
        if previous:
            env["SUPERAGENT_RESUME_DIR"] = str(previous)
        result = ex.run(str(i), code, 30, trial_env=env)
        assert result.exit_code == 0, result.output
        assert 0 <= spec.grade(ex.run_dir(str(i)) / "out") <= 1
        info = checkpoint(directory, spec.signature)
        assert info["epoch"] == i + 1 and info["rung"] == i
        if previous_record:
            assert verify_continuation(previous_record, info)["passed"]
        previous_record = info
        previous = directory
    with pytest.raises(ValueError, match="does not match"):
        checkpoint(previous, "changed")
    (previous / info["sha256"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        checkpoint(previous, spec.signature)
