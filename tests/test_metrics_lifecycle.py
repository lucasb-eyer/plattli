from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from plattli import CompactingWriter, DirectWriter, Reader
from plattli.metrics import BatchError


def _start(path, seed=1):
    writer = DirectWriter(path, step=2, write_threads=0, config={"seed": seed})
    writer.write(loss=1.0)
    writer.end_step()
    return writer


def _check_loss(db, steps, values):
    assert db.values(["a"], ["loss"])["a"]["loss"] == (steps[-1], values[-1])
    assert db.tail(["a"], ["loss"])["a"]["loss"] == (steps[-1], values[-1], len(steps))
    x, y = db.columns(["a"], ["loss"])["a"]["loss"]
    assert x.tolist() == steps
    assert y.tolist() == values
    x, cols = db.table("a", "loss")["a"]
    assert x.tolist() == steps
    assert cols["loss"].tolist() == values


def test_append_hot_row(metrics_factory, tmp_path):
    with (CompactingWriter(tmp_path / "a", step=2, hotsize=10, config={}) as writer,
          metrics_factory(tmp_path) as db):
        writer.write(loss=1.0)
        writer.end_step()
        _check_loss(db, [2], [1.0])
        writer.step = 9
        writer.write(loss=0.25)
        writer.end_step()
        _check_loss(db, [2, 9], [1.0, 0.25])


@pytest.mark.parametrize("zipped", [False, True])
def test_finish_changes_config_and_names(metrics_factory, tmp_path, zipped):
    writer = _start(tmp_path / "a")
    _start(tmp_path / "b").finish()
    _start(tmp_path / "c").finish()
    with metrics_factory(tmp_path) as db:
        before = db.info(["a", "b"])["a"]
        assert before["metrics"] == ["loss"]
        assert before["config"] == {"seed": 1}
        assert not db.what_varies(["a", "b"])

        writer.write(accuracy=0.75)
        writer.finish(zip=zipped, config_overrides={"seed": 2})
        for runs in (["a", "b"], ["c", "a"]):
            after = db.info(runs)["a"]
            assert set(after["metrics"]) == {"loss", "accuracy"}
            assert after["config"] == {"seed": 2}
            assert "seed" in db.what_varies(runs)


def test_resume_replaces_history(metrics_factory, tmp_path):
    path = tmp_path / "a"
    writer = _start(path)
    for step, loss in [(4, 0.5), (9, 0.25)]:
        writer.step = step
        writer.write(loss=loss)
        writer.end_step()
    writer.finish(zip=False)
    with metrics_factory(tmp_path) as db:
        _check_loss(db, [2, 4, 9], [1.0, 0.5, 0.25])
        assert db.info(["a"])["a"]["config"] == {"seed": 1}

        writer = DirectWriter(path, step=4, write_threads=0, allow_resume_finalized=True, config={"seed": 2})
        writer.write(loss=0.75)
        writer.end_step()
        _check_loss(db, [2, 4], [1.0, 0.75])
        with Reader(path) as reader:
            assert db.info(["a"])["a"]["config"] == reader.config() == {"seed": 2}


def test_replace_archive_keeping_manifest(metrics_factory, tmp_path):
    _start(tmp_path / "a").finish()
    _start(tmp_path / "b", seed=2).finish()
    with metrics_factory(tmp_path) as db:
        before = db.info(["a"])["a"]
        (tmp_path / "b/metrics.plattli").replace(tmp_path / "a/metrics.plattli")
        after = db.info(["a"])["a"]
        assert before["version"] == after["version"]
        assert before["config"] == {"seed": 1}
        assert after["config"] == {"seed": 2}


def test_move_to_hidden_root(metrics_factory, tmp_path):
    visible, hidden = tmp_path / "live", tmp_path / "archive"
    _start(visible / "a").finish()
    hidden.mkdir()
    with metrics_factory(visible, hidden_roots=[hidden]) as db:
        assert db.runs() == ["a"]
        _check_loss(db, [2], [1.0])
        (visible / "a").rename(hidden / "a")
        _check_loss(db, [2], [1.0])
        assert db.runs() == []
        assert db.runs(include_hidden=True) == ["a"]
        assert db.runs() == []


def test_duplicate_before_and_after_listing(metrics_factory, tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _start(left / "a").finish(zip=False)
    _start(right / "a", seed=2).finish()
    for visible, hidden in [(left, right), (right, left)]:
        with metrics_factory(visible, hidden_roots=[hidden]) as db:
            for warm in (False, True):
                if warm:
                    assert db.runs() == ["a"]
                with pytest.raises(BatchError) as error:
                    db.info(["a"])
                assert error.value.errors[0]["code"] == "ambiguous_run"


def test_old_read_cannot_undo_refresh(metrics_factory, tmp_path, monkeypatch):
    visible, hidden = tmp_path / "live", tmp_path / "archive"
    writer = _start(visible / "a")
    hidden.mkdir()
    barrier = Barrier(2, timeout=10)
    tail = Reader.tail

    def pause_old_read(reader, *args, **kwargs):
        sample = tail(reader, *args, **kwargs)
        if sample[0] == 2:
            barrier.wait()
            barrier.wait()
        return sample

    monkeypatch.setattr(Reader, "tail", pause_old_read)
    with metrics_factory(visible, hidden_roots=[hidden]) as db, ThreadPoolExecutor(1) as pool:
        assert db.runs() == ["a"]
        (visible / "a").rename(hidden / "a")
        old = pool.submit(db.tail, ["a"], ["loss"])
        barrier.wait()
        try:
            (hidden / "a").rename(visible / "a")
            writer.write(loss=0.5)
            writer.end_step()
            db.refresh(prefixes=["a"])
            assert db.tail(["a"], ["loss"])["a"]["loss"] == (3, 0.5, 2)
        finally:
            barrier.wait()
        assert old.result()["a"]["loss"] == (2, 1.0, 1)
        assert db.runs() == ["a"]
        assert db.tail(["a"], ["loss"])["a"]["loss"] == (3, 0.5, 2)
