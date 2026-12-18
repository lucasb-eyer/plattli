import io
import json
import math
from urllib.request import urlopen

import numpy as np
import pytest

from plattli import BulkWriter, Reader
from plattli.metrics import BatchError, Metrics, RunError


def test_sample_encoding_and_dtype(metrics_server, tmp_path):
    writer = BulkWriter(tmp_path / "a", config={})
    writer.write(wide=10**29, text="nan", loss=np.float32(1.5), obj=[{}, None],
                 pos=float("inf"), neg=-float("inf"), quiet=float("nan"))
    writer.end_step()
    writer.finish()
    names = ["wide", "text", "loss", "obj", "pos", "neg", "quiet"]
    with metrics_server(tmp_path) as url, Metrics(url) as db:
        with urlopen(url + "/runs/values", json.dumps({"runs": ["a"], "metrics": names}).encode()) as response:
            samples = json.load(response)["a"]["values"]
            assert samples["wide"] == {"step": 0, "value": str(10**29), "encoding": "decimal_int"}
            assert samples["text"] == {"step": 0, "value": "nan"}
            assert samples["quiet"]["encoding"] == "nonfinite_float"
        row = db.tail("a", names)["a"]
        assert row["text"] == (0, "nan", 1)
        assert row["wide"] == (0, 10**29, 1)
        assert row["obj"] == (0, [{}, None], 1)
        assert math.isnan(row["quiet"][1])
        assert row["pos"][1] == math.inf and row["neg"][1] == -math.inf
        with Reader(tmp_path / "a") as r:
            assert type(db.values("a", "loss", dtype="storage")["a"]["loss"][1]) is type(r.metric("loss", idx=-1, dtype="storage")[1])
        with pytest.raises(BatchError) as caught:
            db.tail("a", ["wide", "loss"], dtype="i8")
        assert [e["code"] for e in caught.value.errors] == ["column_read_failed"] * 2
        assert all(e["source"] == url for e in caught.value.errors)


def test_table_rejects_nonfinite_json_but_preserves_numeric_nan(metrics_server, tmp_path):
    for run, value in (("bad", math.nan), ("ok", None)):
        writer = BulkWriter(tmp_path / run, config={})
        writer.write(tags=[value], loss=math.nan)
        writer.finish()
    with metrics_server(tmp_path) as url, Metrics(url) as db:
        tables, errors = db.table(["bad", "ok"], ["tags", "loss"], errors="collect")
        assert [(e["run"], e["code"]) for e in errors] == [("bad", "table_read_failed")]
        assert list(tables) == ["ok"]
        assert tables["ok"][1]["tags"].tolist() == [[None]]
        assert math.isnan(tables["ok"][1]["loss"][0])


def test_chunking_preserves_comparison_and_policy(metrics_server, tmp_path):
    for i in range(3):
        path = tmp_path / str(i)
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"seed": i, "same": 1}))
        (path / "plattli.json").write_text('{"loss":{"indices":[],"dtype":"u8"}}')
        (path / "hot.jsonl").write_text('{"step":2,"loss":7}\n')
    with metrics_server(tmp_path, hot_tail_metric_budget=2) as url, Metrics(url + "/", chunk_size=1) as db:
        ids = ["2", "0", "1", "2"]
        assert db.what_varies(ids) == {"seed": {"2": 2, "0": 0, "1": 1}}
        samples, errors = db.tail(ids + ["missing"], "loss", hot_tail="auto", errors="collect")
        assert list(samples) == ids[:3]
        assert samples.hot_tail == dict.fromkeys(ids, "exclude")
        assert [e["run"] for e in errors] == ids[:3] + ["missing"]
        assert db.tail(ids[:2], "loss", hot_tail="auto").hot_tail == {"2": "include", "0": "include"}
        for query in (db.columns, db.values):
            for selection, policy in ((ids, "exclude"), (ids[:2], "include")):
                batch, issues = query(["missing", *selection, ""], ["unknown", "loss"],
                                      hot_tail="auto", errors="collect")
                assert batch.hot_tail == dict.fromkeys(selection, policy)
                assert [e["run"] for e in issues if e.get("metric") != "loss"] == [
                    "missing", *dict.fromkeys(selection), ""]
                if query == db.columns:
                    steps, values = batch["2"]["loss"]
                    assert steps.tolist() == ([2] if policy == "include" else [])
                    assert values.tolist() == ([7] if policy == "include" else [])
                elif policy == "include":
                    assert batch["2"]["loss"] == (2, 7)
                else:
                    assert batch["2"] == {}
        for selection, policy in ((ids, "exclude"), (ids[:2], "include")):
            tables, errors = db.table(["missing", *selection, ""], "loss", hot_tail="auto", errors="collect")
            assert list(tables) == list(dict.fromkeys(selection))
            assert tables.hot_tail == dict.fromkeys(selection, policy)
            assert [e["run"] for e in errors] == ["missing", ""]
            assert tables["2"][0].tolist() == ([2] if policy == "include" else [])
        assert db.tail(ids, "loss")["1"]["loss"] == (2, 7, 1)
        assert list(db.info(iter(ids))) == ids[:3]
    with Metrics(url) as db, pytest.raises(RunError) as raised:
        db.runs()
    assert raised.value.code == "request_failed"


@pytest.mark.parametrize("options", [{"chunk_size": 0}, {"timeout": -1}, {"exclude": ["tmp"]}, {"workers": 1}])
def test_bad_remote_options(options):
    with pytest.raises(ValueError):
        Metrics("http://localhost/api", **options)


def test_promoted_live_sample_uses_observed_storage(metrics_server, tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    (path / "plattli.json").write_text('{"x":{"dtype":"i64","indices":"indices","values":"sequence"}}')
    (path / "x.indices").write_bytes(np.array([2, 4], dtype=np.uint32).tobytes())
    (path / "x.values").write_text(json.dumps({"dtype": "i128", "values": {"start": 10**25, "step": 1}}))
    with metrics_server(tmp_path) as url, Metrics(url) as db:
        for dtype in ("storage", "standard"):
            assert db.table("run", "x", dtype=dtype)["run"][1]["x"].tolist() == [10**25, 10**25 + 1]
            assert db.tail("run", "x", dtype=dtype)["run"]["x"] == (4, 10**25 + 1, 2)
            assert db.values("run", "x", index=0, dtype=dtype)["run"]["x"] == (2, 10**25)


def test_incompatible_server_fails_loudly(monkeypatch):
    from plattli._remote import _Remote

    with Metrics("http://127.0.0.1/api") as db:
        monkeypatch.setattr(_Remote, "_request", lambda *a, **kw: ({"r": {"values": {"loss": {"step": 0, "value": 1}}}}, {}))
        with pytest.raises(RunError, match="Incompatible metrics response"):
            db.runs()
        with pytest.raises(RunError, match="Incompatible metrics response"):
            db.tail("r", "loss")
        monkeypatch.setattr(_Remote, "_request", lambda *a, **kw: (b"<!doctype html>", {}))
        with pytest.raises(RunError, match="Incompatible metrics response"):
            db.columns("r", "loss")
        with pytest.raises(RunError, match="Incompatible metrics response"):
            db.table("r", "loss")


@pytest.mark.parametrize("encoding", ["gzip", "zstd"])
def test_bad_compressed_response_is_a_request_failure(encoding, monkeypatch):
    response = io.BytesIO(b"\x1f\x8b\x08\x00" + bytes(6) + b"\xff")
    response.headers = {"Content-Encoding": encoding}
    monkeypatch.setattr("plattli._remote.urlopen", lambda *args, **kw: response)
    with Metrics("http://127.0.0.1/api") as db, pytest.raises(RunError) as raised:
        db.runs()
    assert raised.value.code == "request_failed"
