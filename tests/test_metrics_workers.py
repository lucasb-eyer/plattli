from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock, current_thread
from unittest.mock import patch

import pytest

from plattli import BulkWriter, Reader
from plattli.metrics import BatchError, Metrics


@pytest.fixture
def runs(tmp_path):
    ids = ["z", "a", "c", "b"]
    for i, run in enumerate(ids):
        writer = BulkWriter(tmp_path / run, config={})
        writer.write(loss=i, score=10 + i)
        writer.end_step()
        writer.finish()
    return ids


@pytest.mark.parametrize("method", ["columns", "table"])
def test_tail_can_run_during_blocked_and_queued_reads(tmp_path, runs, monkeypatch, method):
    metric = Reader.metric
    busy, queued, release = Event(), Event(), Event()
    started = []
    lock = Lock()

    def blocked(reader, name, **kwargs):
        with lock:
            started.append(name)
            if len(started) == 2:
                busy.set()
        assert release.wait(10)
        return metric(reader, name, **kwargs)

    monkeypatch.setattr(Reader, "metric", blocked)
    with Metrics(tmp_path, workers=3) as db, ThreadPoolExecutor(3) as clients:
        def second_batch():
            queued.set()
            return db.columns(runs, ["score"])

        first = clients.submit(getattr(db, method), runs, ["loss"])
        try:
            assert busy.wait(5)
            second = clients.submit(second_batch)
            assert queued.wait(5)
            poll = clients.submit(db.tail, runs, ["loss"])
            assert poll.result(timeout=5)["z"]["loss"] == (0, 0, 1)
            assert started == ["loss", "loss"]
        finally:
            release.set()
        assert list(first.result(timeout=5)) == list(second.result(timeout=5)) == runs
        assert started == ["loss"] * len(runs) + ["score"] * len(runs)


def test_concurrent_polls_share_workers_and_preserve_order(tmp_path, runs, monkeypatch):
    tail = Reader.tail
    clients_ready = Barrier(2, timeout=5)
    workers = set()
    lock = Lock()
    full, release = Event(), Event()

    def record(reader, name, **kwargs):
        with lock:
            workers.add(current_thread())
            if len(workers) == 3:
                full.set()
        assert release.wait(10)
        return tail(reader, name, **kwargs)

    monkeypatch.setattr(Reader, "tail", record)
    with Metrics(tmp_path, workers=3) as db, ThreadPoolExecutor(2) as clients:
        def poll(ids):
            clients_ready.wait()
            return list(db.tail(ids, ["loss"]))

        forward = clients.submit(poll, runs)
        backward = clients.submit(poll, runs[::-1])
        try:
            assert full.wait(5)
        finally:
            release.set()
        assert forward.result(timeout=5) == runs
        assert backward.result(timeout=5) == runs[::-1]
        assert len(workers) == 3


def test_slow_first_poll_does_not_block_later_runs(tmp_path, runs, monkeypatch):
    release, last = Event(), Event()
    tail = Reader.tail

    def delay(reader, name, **kwargs):
        sample = tail(reader, name, **kwargs)
        if sample[1] == 0:
            assert release.wait(10)
        if sample[1] == len(runs) - 1:
            last.set()
        return sample

    monkeypatch.setattr(Reader, "tail", delay)
    with Metrics(tmp_path, workers=2) as db, ThreadPoolExecutor(1) as client:
        poll = client.submit(db.tail, runs, "loss")
        try:
            assert last.wait(5)
        finally:
            release.set()
        result = poll.result(timeout=5)
        assert list(result) == runs
        assert [result[r]["loss"][1] for r in runs] == list(range(len(runs)))


def test_single_worker_closes_after_batch_failure(tmp_path, runs):
    with pytest.raises(BatchError):
        with Metrics(tmp_path, workers=1) as db:
            db.columns(runs, ["missing"])
    db.close()
    with pytest.raises(RuntimeError, match="closed"):
        db.tail(runs, ["loss"])


def test_single_worker_rechecks_sibling_archive_during_discovery(tmp_path, runs):
    # A listing may need a reader to resolve a collision. The scan task must
    # release its own slot before the listing claims one for the reader.
    (tmp_path / "z/metrics.plattli").rename(tmp_path / "z.plattli")
    (tmp_path / "z/plattli.json").write_text("{}")
    with Metrics(tmp_path, workers=1) as db:
        assert db.runs() == sorted(runs)
        assert db.tail("z", "loss")["z"]["loss"] == (0, 0, 1)


def test_invalid_discovery_options_close_worker_pool(tmp_path):
    with patch("plattli._workers.ThreadPoolExecutor") as pool:
        with pytest.raises(ValueError, match="max_depth"):
            Metrics(tmp_path, max_depth=-1)
        pool.return_value.shutdown.assert_called_once()
