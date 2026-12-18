import json

import pytest

from plattli import _remote
from plattli.metrics import BatchError, Metrics, RunError


def _run(path, value, name="loss"):
    path.mkdir(parents=True)
    spec = {"indices": [{"start": 2, "step": 2}], "dtype": "u8"}
    (path / "plattli.json").write_text(json.dumps({name: spec}))
    (path / "config.json").write_text(json.dumps({"seed": value, "same": None}))
    (path / f"{name}.u8").write_bytes(bytes([value]))
    (path / "hot.jsonl").write_text(json.dumps({"step": 9, name: value + 1}) + "\n")


def test_sources_listing_and_targeted_refresh(metrics_server, tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    _run(local / "s/2", 2)
    _run(remote / "s/1", 1)
    _run(remote / "sibling", 0)
    with metrics_server(remote) as url, Metrics(local, url) as db:
        assert db.runs() == ["s/1", "s/2", "sibling"]
        _run(local / "s/4", 4)
        _run(remote / "s/3", 3)
        assert db.runs(prefix="s") == ["s/1", "s/2"]
        db.refresh(prefixes=iter(["s"]))
        assert db.runs(prefix="s") == ["s/1", "s/2", "s/3", "s/4"]
    with pytest.raises(RuntimeError, match="closed"):
        db.runs()


def test_sources_metadata_and_global_comparison(metrics_server, tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    for root, seed in [(local, 1), (remote, 2)]:
        _run(root / "duplicate", seed)
        _run(root / f"run{seed}", seed)
    _run(local / "broken", 4)
    (remote / "broken.plattli").write_bytes(b"corrupt")
    ids = ["run2", "missing", "duplicate", "run1", "broken", "", "run2"]
    with metrics_server(remote) as url, Metrics(local, url, chunk_size=1) as db:
        info, errors = db.info(iter(ids), errors="collect")
        assert list(info) == ["run2", "run1"]
        assert [(e["run"], e["code"]) for e in errors] == [
            ("missing", "run_not_found"), ("duplicate", "ambiguous_run"),
            ("broken", "run_read_failed"), ("", "invalid_run_id"),
        ]
        assert errors[2]["source"] == url
        with pytest.raises(BatchError) as caught:
            db.what_varies(ids)
        assert caught.value.results == {"seed": {"run2": 2, "run1": 1}}
        assert [e["code"] for e in caught.value.errors] == [e["code"] for e in errors]


def test_vanished_source_cannot_confirm_another_owner(tmp_path):
    _run(tmp_path / "healthy/a", 1)
    other = tmp_path / "other"
    other.mkdir()
    with Metrics(tmp_path / "healthy", other) as db:
        other.rmdir()
        rows, errors = db.info("a", errors="collect")
        assert not rows
        assert [(e["source"], e["code"]) for e in errors] == [(str(other), "run_read_failed")]


def test_source_outage_cannot_confirm_local_owner(metrics_server, tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    _run(local / "a", 1)
    remote.mkdir()
    with metrics_server(remote) as url:
        pass
    with Metrics(local, url) as db:
        with pytest.raises(RunError):
            db.runs()
        rows, errors = db.info(["a", "missing"], errors="collect")
        assert not rows
        assert [(e["run"], e["code"], e["source"]) for e in errors] == [
            ("a", "request_failed", url), ("missing", "request_failed", url),
        ]


@pytest.mark.parametrize("policy", ["include", "auto"])
def test_scattered_reads_use_only_data_requests(metrics_server, tmp_path, monkeypatch, policy):
    a, b = tmp_path / "a", tmp_path / "b"
    for i in range(8):
        _run((a, b)[i % 2] / str(i), i)
    ids = [str(i) for i in reversed(range(8))]
    requests = []
    original = _remote.urlopen

    def record(request, **kwargs):
        requests.append((request.full_url, json.loads(request.data or "{}").get("runs")))
        return original(request, **kwargs)

    monkeypatch.setattr(_remote, "urlopen", record)
    with metrics_server(a) as first, metrics_server(b) as second, Metrics(first, second) as db:
        for query, route in [(db.columns, "/plattli/columns/bundle"), (db.table, "/runs/table"),
                             (db.tail, "/runs/values"), (db.values, "/runs/values")]:
            result = query(iter(ids + ids), iter(["loss"]), hot_tail=policy)
            assert sorted(requests) == sorted([(first + route, ids), (second + route, ids)])
            requests.clear()
            assert list(result) == ids
            assert result.hot_tail == dict.fromkeys(ids, "include")
            for run, data in result.items():
                value = int(run)
                if query in (db.columns, db.table):
                    steps, values = data["loss"] if query == db.columns else (data[0], data[1]["loss"])
                    assert steps.tolist() == [2, 9]
                    assert values.tolist() == [value, value + 1]
                else:
                    assert data["loss"] == ((9, value + 1, 2) if query == db.tail else (9, value + 1))


def test_scattered_reads_use_each_sources_budget_across_chunks(metrics_server, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a / "x", 1)
    _run(a / "z", 2)
    _run(b / "y", 3)
    with (metrics_server(a, hot_tail_metric_budget=1) as first,
          metrics_server(b, hot_tail_metric_budget=1) as second,
          Metrics(first, second, chunk_size=1) as db):
        for query in (db.columns, db.table):
            rows = query(["x", "y", "z", "y"], "loss", hot_tail="auto")
            assert rows.hot_tail == {"x": "exclude", "y": "include", "z": "exclude"}
            for run, row in rows.items():
                steps = row[0] if query == db.table else row["loss"][0]
                assert steps.tolist() == ([2, 9] if run == "y" else [2])


@pytest.mark.parametrize("method", ["values", "tail", "columns", "table"])
def test_scattered_reads_distinguish_missing_metrics_from_missing_runs(metrics_server, tmp_path, method):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a / "dup", 1)
    _run(b / "dup", 2, "other")
    _run(b / "no_loss", 3, "other")
    _run(a / "ok", 4)
    with metrics_server(b) as url, Metrics(a, url) as db:
        rows, errors = getattr(db, method)(["no_loss", "ok", "dup", "absent"], "loss", errors="collect")
        assert list(rows) == (["ok"] if method == "table" else ["no_loss", "ok"])
        assert [(e["run"], e["code"]) for e in errors] == [
            ("no_loss", "column_not_found"), ("dup", "ambiguous_run"), ("absent", "run_not_found"),
        ]
        assert errors[0]["metric"] == "loss" and errors[0]["source"] == url


def test_source_construction_and_cleanup(tmp_path):
    from plattli.server import MetricsAPI

    with pytest.raises(ValueError, match="distinct"):
        Metrics(tmp_path, tmp_path / ".")
    with pytest.raises(ValueError, match="distinct"):
        Metrics("http://one/api", "http://one/api/")
    with pytest.raises(ValueError, match="roots"):
        Metrics(tmp_path, "http://one/api", hidden_roots=[tmp_path])
    with Metrics(tmp_path, "http://one/api") as db:
        assert not db.columns([], ["x"])
        with pytest.raises(ValueError, match="local dataset"):
            MetricsAPI(db)
    with pytest.raises(RuntimeError, match="closed"):
        db.info([])


def test_sources_read_in_parallel_and_recheck_moves(tmp_path, monkeypatch):
    from threading import Barrier
    from plattli import Reader

    left, right = tmp_path / "left", tmp_path / "right"
    _run(left / "a", 1)
    _run(right / "b", 2)
    with Metrics(left, right) as db:
        start = Barrier(2, timeout=5)
        metric = Reader.metric

        def concurrent(*args, **kwargs):
            start.wait()
            return metric(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(Reader, "metric", concurrent)
            assert list(db.columns(["b", "a"], "loss")) == ["b", "a"]
        (left / "a").rename(right / "a")
        assert db.tail("a", "loss")["a"]["loss"] == (9, 2, 2)
        _run(left / "a", 8)
        with pytest.raises(BatchError, match="ambiguous_run"):
            db.table("a", "loss")
