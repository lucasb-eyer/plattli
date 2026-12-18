import io
import json
import zipfile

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


def test_resolved_reads_contact_only_the_owner(metrics_server, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a / "one", 1)
    _run(b / "two", 2)
    requests = []
    original = _remote.urlopen

    def record(request, **kwargs):
        body = json.loads(request.data)
        requests.append((request.full_url, body["runs"], body.get("field")))
        return original(request, **kwargs)

    monkeypatch.setattr(_remote, "urlopen", record)
    with metrics_server(a) as first, metrics_server(b) as second, Metrics(first, second) as db:
        empty = db.resolve([])
        assert db.info(empty) == db.tail(empty, "loss") == {}
        assert db.columns(empty, "loss") == db.table(empty, "loss") == {}
        assert not requests

        ids = ["two", "one"]
        runs = db.resolve(iter(ids + ids))
        assert list(runs) == ids and len(runs) == 2
        assert "one" in runs and "missing" not in runs
        assert repr(runs) == "<2 resolved runs>"
        assert sorted(requests) == sorted((url + "/runs/info", ids, "metric_count") for url in [first, second])
        requests.clear()
        for query in [db.info, db.what_varies, db.values, db.tail, db.columns, db.table]:
            rows = query(runs) if query in (db.info, db.what_varies) else query(runs, "loss")
            if query == db.what_varies:
                assert rows == {"seed": {"two": 2, "one": 1}}
            else:
                assert list(rows) == ids
            assert len(requests) == 2
            for url, selected, _ in requests:
                assert selected == (["one"] if url.startswith(first) else ["two"])
            requests.clear()


def test_resolve_pins_only_the_source(metrics_server, tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    _run(local / "r", 1)
    remote.mkdir()
    with metrics_server(remote) as url, Metrics(local, url) as db:
        runs = db.resolve("r")
        _run(remote / "r", 5)
        with pytest.raises(BatchError, match="ambiguous_run"):
            db.resolve(runs)
        (local / "r/hot.jsonl").write_text('{"step":12,"loss":3}\n')
        assert db.tail(runs, "loss")["r"]["loss"] == (12, 3, 2)
        (local / "r").rename(local / "old")
        with pytest.raises(BatchError, match="run_not_found") as caught:
            db.info(runs)
        assert caught.value.errors[0]["source"] == str(local)
        assert db.tail(db.resolve(runs), "loss")["r"]["loss"] == (9, 6, 2)
        _run(local / "r", 8)
        assert db.tail(runs, "loss")["r"]["loss"] == (9, 9, 2)


def test_resolve_partial_results_and_source_outage(metrics_server, tmp_path, monkeypatch):
    local, remote = tmp_path / "local", tmp_path / "remote"
    _run(local / "ok", 1)
    _run(local / "dup", 2)
    _run(remote / "dup", 3)
    (remote / "broken.plattli").write_bytes(b"broken")
    with metrics_server(remote) as url:
        with Metrics(local, url) as db:
            ids = ["missing", "ok", "dup", "broken"]
            runs, errors = db.resolve(ids, errors="collect")
            assert list(runs) == ["ok"]
            assert [e["code"] for e in errors] == ["run_not_found", "ambiguous_run", "run_read_failed"]
            with pytest.raises(BatchError) as caught:
                db.resolve(ids)
            assert db.info(caught.value.results)["ok"]["config"]["seed"] == 1
            monkeypatch.setattr(_remote, "urlopen", lambda *a, **kw: pytest.fail("Unexpected HTTP request"))
            assert db.tail(runs, "loss")["ok"]["loss"] == (9, 2, 2)
    with Metrics(local) as other:
        with pytest.raises(ValueError, match="different"):
            other.info(runs)
    with pytest.raises(RuntimeError, match="closed"):
        db.columns(runs, "loss")


def test_resolve_empty_manifest_and_recompute_budget(metrics_factory, tmp_path):
    _run(tmp_path / "r", 1)
    manifest = tmp_path / "r/plattli.json"
    original = manifest.read_text()
    manifest.write_text("{}")
    (tmp_path / "r/config.json").unlink()
    with metrics_factory(tmp_path, hot_tail_metric_budget=0) as db:
        runs = db.resolve("r")
        assert db.tail(runs, "loss", hot_tail="auto")["r"]["loss"] == (9, 2, 1)
        manifest.write_text(original)
        assert db.tail(runs, "loss", hot_tail="auto")["r"]["loss"] == (2, 1, 1)


def test_failed_http_chunk_preserves_completed_reads(metrics_server, tmp_path, monkeypatch):
    local, remote = tmp_path / "local", tmp_path / "remote"
    _run(local / "a", 1)
    _run(remote / "b", 2)
    _run(local / "c", 3)
    ids = ["b", "a", "c"]
    original = _remote.urlopen

    def fail_last(request, **kwargs):
        if json.loads(request.data)["runs"] == ["c"]:
            raise TimeoutError("last chunk timed out")
        return original(request, **kwargs)

    monkeypatch.setattr(_remote, "urlopen", fail_last)
    with metrics_server(remote) as url, Metrics(local, url, chunk_size=2) as db:
        for query in [db.info, db.resolve, db.columns, db.tail, db.table]:
            args = () if query in (db.info, db.resolve) else ("loss",)
            rows, errors = query(ids, *args, errors="collect")
            assert list(rows) == ["b", "a"]
            assert [(e["source"], e["run"], e["code"]) for e in errors] == [(url, "c", "request_failed")]
        varying, errors = db.what_varies(ids, errors="collect")
        assert varying == {"seed": {"b": 2, "a": 1}}
        assert [(e["run"], e["code"]) for e in errors] == [("c", "request_failed")]
        rows, errors = db.table(ids, "loss", hot_tail="auto", errors="collect")
        assert rows.hot_tail == {"b": "include", "a": "include"}
        assert [e["run"] for e in errors] == ["c"]
        with Metrics(url, chunk_size=2) as single, pytest.raises(RunError, match="timed out"):
            single.info(ids, errors="collect")


def test_corrupt_bundle_metadata_preserves_completed_chunks(metrics_server, tmp_path, monkeypatch):
    local, remote = tmp_path / "local", tmp_path / "remote"
    _run(remote / "a", 1)
    _run(local / "b", 2)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("meta.json", "{}")
    data = bytearray(buf.getvalue())
    # Set the first DEFLATE block type to the reserved value.
    data[data.index(b"meta.json") + len(b"meta.json")] |= 0x06
    original = _remote._Remote._request

    def corrupt_last(self, path, body, **kwargs):
        if body["runs"] == ["b"]:
            return data, {"X-Plattli-Hot-Tail": "include"}
        return original(self, path, body, **kwargs)

    monkeypatch.setattr(_remote._Remote, "_request", corrupt_last)
    with metrics_server(remote) as url, Metrics(local, url, chunk_size=1) as db:
        rows, errors = db.columns(["a", "b"], "loss", errors="collect")
        assert list(rows) == ["a"]
        assert [(e["run"], e["code"]) for e in errors] == [("b", "request_failed")]
        with Metrics(url) as single, pytest.raises(RunError) as caught:
            single.table("b", "loss")
        assert caught.value.code == "request_failed"


@pytest.mark.parametrize("remote_first", [False, True])
def test_invalid_id_does_not_depend_on_source_order(metrics_server, tmp_path, remote_first):
    with metrics_server(tmp_path) as url:
        pass
    sources = (url, tmp_path) if remote_first else (tmp_path, url)
    with Metrics(*sources) as db:
        rows, errors = db.info("../bad", errors="collect")
        assert not rows
        assert [e["code"] for e in errors] == ["invalid_run_id"]
