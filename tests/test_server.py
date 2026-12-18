import json

import pytest

from plattli import BulkWriter
from plattli.metrics import Metrics
from plattli.server import MetricsAPI


def request(api, method, url, body=None, status=200):
    path, _, query = url.partition("?")
    raw = json.dumps(body).encode() if body is not None else b""
    with api.dispatch(method, path, query, raw) as (code, headers, data):
        assert code == status, data
        if "json" in headers.get("Content-Type", ""):
            return json.loads(data)
        return data


def test_mount_subset_matches_discovery(tmp_path):
    with Metrics(tmp_path) as db:
        api = MetricsAPI(db, prefix="/team/api", operations=["runs", "health"])
        description = request(api, "GET", "/team/api")
        assert description["links"]["runs"] == "/team/api/runs"
        assert description["capabilities"] == {"runs": True, "health": True}
        assert "refresh" not in description["links"]
        assert request(api, "HEAD", "/team/api/health", status=204) == b""
        assert request(api, "GET", "/team/api/runs")["runs"] == []
        for url in ("/api/runs", "/team/api/doc/refresh", "/team/api/doc/cache/drop-runs"):
            assert request(api, "GET", url, status=404)["error"]["code"] == "api_route_not_found"
        for url in ("/team/api/refresh", "/team/api/cache/drop-runs"):
            request(api, "POST", url, status=404)
        doc = request(api, "GET", "/llms.txt")
        assert b"/team/api/runs" in doc and b"refresh" not in doc and b"drop-runs" not in doc
        assert request(api, "GET", "/.well-known/api-catalog")["linkset"][1]["anchor"] == "/team/api"
        request(api, "POST", "/team/api/runs", status=405)
        with pytest.raises(ValueError):
            MetricsAPI(db, operations=["typo"])


def test_metadata_and_maintenance(tmp_path):
    for i in range(2):
        writer = BulkWriter(tmp_path / str(i), config={"seed": i})
        writer.write(loss=2)
        writer.end_step()
        writer.finish()
    with Metrics(tmp_path, hide_prefixes=["1"]) as db:
        api = MetricsAPI(db)
        assert request(api, "GET", "/api/runs")["runs"] == ["0"]
        assert request(api, "GET", "/api/runs?include_hidden=1") == {
            "runs": ["1", "0"], "hidden_runs": ["1"], "hidden_available": True}
        assert request(api, "GET", "/api/runs?prefix=..", status=400)["error"]["code"] == "invalid_run_id"
        body = {"runs": ["1", "missing", "0"]}
        info = request(api, "POST", "/api/runs/info", body)
        assert list(info) == body["runs"]
        assert info["0"] == {"ok": True, "info": db.info("0")["0"]}
        assert info["missing"]["error"]["code"] == "run_not_found"
        result = request(api, "POST", "/api/runs/what_varies", body)
        assert result["varying"] == {"seed": {"1": 1, "0": 0}}
        assert result["errors"] == {"missing": info["missing"]["error"]}
        assert request(api, "POST", "/api/refresh", {"prefixes": ["0"]})["runs"] == ["0"]
        assert request(api, "POST", "/api/cache/drop-runs", body) == {"dropped": [], "missing": ["missing"]}
        for bad in ([], {}, {"runs": "0"}, {"runs": ["0", "0"]}, {"runs": [4]}):
            request(api, "POST", "/api/runs/info", bad, status=400)
        with api.dispatch("POST", "/api/runs/info", body=b"{") as (status, _, data):
            assert status == 400 and json.loads(data)["error"]["code"] == "invalid_request"


def test_count_and_hot_policy_validation(tmp_path):
    with Metrics(tmp_path) as db:
        api = MetricsAPI(db)
        for invalid in ({"include_count": 1}, {"include_count": True, "index": 0},
                        {"index": False}, {"hot_tail": "cold"}, {"hot_metric_count": -1}):
            body = {"runs": ["r"], "metrics": ["loss"], **invalid}
            request(api, "POST", "/api/runs/values", body, status=400)


def test_individual_columns_and_archive_stream(tmp_path):
    for i, run in enumerate(["a/b", "a%2Fb", "live"]):
        writer = BulkWriter(tmp_path / run, config={})
        writer.write(loss=i, blob=[1, i])
        writer.end_step()
        writer.finish(zip=run != "live")
    with Metrics(tmp_path) as db:
        api = MetricsAPI(db)
        columns = "/api/plattli/columns"
        with api.dispatch("GET", columns + "/values", "run=a%252Fb&column=blob") as (code, headers, data):
            assert code == 200 and headers["X-Plattli-Dtype"] == "jsonl"
            assert json.loads(data) == [[1, 1]]
        assert request(api, "GET", columns + "/indices?run=a%2Fb&column=loss") == bytes(4)
        assert request(api, "GET", columns + "/values?run=a%2Fb&column=unknown", status=404)["error"]["code"] == "column_not_found"
        files = "/api/plattli/files/"
        request(api, "GET", files + "a/b/", status=400)
        request(api, "GET", files + "missing", status=404)
        request(api, "GET", files + "live", status=404)
        with api.dispatch("GET", files + "a%252Fb") as (status, headers, stream):
            expected = (tmp_path / "a%2Fb/metrics.plattli").read_bytes()
            assert status == 200 and headers["Content-Length"] == len(expected)
            assert stream.read() == expected
        assert stream.closed
        request(MetricsAPI(db, operations=["runs"]), "GET", files + "a/b", status=404)


@pytest.mark.parametrize("path,field", [("/api/plattli/columns/bundle", "columns"), ("/api/runs/table", "metrics")])
def test_zip_slot_spans_delivery_and_releases_on_disconnect(tmp_path, path, field):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    writer = BulkWriter(tmp_path / "a", config={})
    writer.write(loss=1)
    writer.end_step()
    writer.finish()
    with Metrics(tmp_path, workers=2) as db, ThreadPoolExecutor(2) as clients:
        api = MetricsAPI(db)
        body = {"runs": ["a"], "columns": ["loss"]}
        started = Event()

        def queued():
            started.set()
            return request(api, "POST", "/api/plattli/columns/bundle", body)

        with pytest.raises(BrokenPipeError):
            with api.dispatch("POST", path, body=json.dumps({"runs": ["a"], field: ["loss"]}).encode()) as response:
                assert response[0] == 200 and api.bulk_slot.locked()
                second = clients.submit(queued)
                assert started.wait(5)
                poll = clients.submit(request, api, "POST", "/api/runs/values", {"runs": ["a"], "metrics": ["loss"]})
                assert poll.result(timeout=5)["a"]["values"]["loss"]["value"] == 1
                assert not second.done()
                raise BrokenPipeError
        assert second.result(timeout=5).startswith(b"PK")
        assert not api.bulk_slot.locked()


def test_first_hidden_listing_after_move(tmp_path):
    visible, hidden = tmp_path / "live", tmp_path / "hidden"
    hidden.mkdir()
    writer = BulkWriter(visible / "a", config={})
    writer.write(x=2)
    writer.end_step()
    writer.finish()
    with Metrics(visible, hidden_roots=[hidden]) as db:
        api = MetricsAPI(db)
        assert request(api, "GET", "/api/runs")["runs"] == ["a"]
        (visible / "a").rename(hidden / "a")
        assert request(api, "GET", "/api/runs?include_hidden=1")["hidden_runs"] == ["a"]
        assert request(api, "GET", "/api/runs")["runs"] == []


def test_invalid_utf8_does_not_alias_another_id(tmp_path):
    with Metrics(tmp_path) as db:
        api = MetricsAPI(db)
        for suffix in ("runs?prefix=a%FF", "plattli/files/a%FF", "plattli/columns/values?run=a%FF&column=x"):
            assert request(api, "GET", "/api/" + suffix, status=400)["error"]["code"] == "invalid_request"


def test_table_options_and_discovery(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "r/plattli.json").write_text('{"x":{"indices":[],"dtype":"u8"}}')
    with Metrics(tmp_path, hot_tail_metric_budget=0) as db:
        api = MetricsAPI(db, prefix="/v1", operations=["run_table"])
        assert api.describe()["links"]["run_table"] == "/v1/runs/table"
        assert "vstart" in api.documentation("/runs/table")
        assert "/runs/table" not in MetricsAPI(db, operations=["runs"]).documentation()
        body = {"runs": ["r"], "metrics": ["absent"], "hot_tail": "auto"}
        for invalid in ({"metrics": []}, {"metrics": ["x", "x"]}, {"on": 4}, {"istart": False},
                        {"vstop": 1}, {"start": 0, "istop": 1}, {"start": []}, {"typo": 1}):
            request(api, "POST", "/v1/runs/table", {**body, **invalid}, status=400)
        with api.dispatch("POST", "/v1/runs/table", body=json.dumps(body).encode()) as (status, headers, data):
            assert status == 200 and data.startswith(b"PK")
            assert headers["X-Plattli-Hot-Tail"] == "exclude"
