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
