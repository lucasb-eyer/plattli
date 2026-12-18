import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from plattli import BulkWriter, DirectWriter, Reader
from plattli.metrics import BatchError, Metrics, RunError


def _run(path, config=None, zipped=False):
    writer = BulkWriter(path, config=config or {})
    for step in (2, 4, 9):
        writer.step = step
        writer.write(loss=1 / step, wide=10**30 + step, obj=[step, {"label": "NaN"}], nullable=None)
        if step != 4:
            writer.write(sparse=np.int16(step))
        writer.end_step()
    writer.finish(zip=zipped)


@pytest.mark.parametrize("zipped", [False, True])
def test_batch_matches_fresh_reader(metrics_factory, tmp_path, zipped):
    runs = ["s/2", "s/1"]
    names = ["wide", "obj", "nullable", "sparse", "loss"]
    for run in runs:
        _run(tmp_path / run, {"seed": run}, zipped=zipped)
    with metrics_factory(tmp_path) as db:
        info = db.info(runs)
        assert list(info) == runs
        for dtype in ("standard", "storage"):
            columns = db.columns(runs, names, dtype=dtype)
            latest = db.tail(runs, names, dtype=dtype)
            first = db.values(runs, names, index=0, dtype=dtype)
            for result in (columns, latest, first):
                assert list(result) == runs
                assert result.hot_tail == {run: "include" for run in runs}
                assert all(list(row) == names for row in result.values())
            for run in runs:
                with Reader(tmp_path / run) as reader:
                    encoded = json.dumps(reader.manifest(), sort_keys=True, separators=(",", ":")).encode()
                    assert info[run] == dict(id=run, config={"seed": run}, metrics=list(reader.manifest()),
                                             rows=reader.approx_max_rows(), when_exported=reader.when_exported(),
                                             version=hashlib.sha256(encoded).hexdigest())
                    for name in names:
                        assert first[run][name] == reader.metric(name, idx=0, dtype=dtype)
                        assert latest[run][name] == reader.tail(name, dtype=dtype)
                        for actual, expected in zip(columns[run][name], reader.metric(name, dtype=dtype)):
                            assert actual.dtype == expected.dtype
                            assert actual.tolist() == expected.tolist()
        assert db.values("s/1", "nullable") == {"s/1": {"nullable": (9, None)}}
        assert db.tail("s/1", "wide")["s/1"]["wide"] == (9, 10**30 + 9, 3)


def test_varies_distinguishes_missing_from_null_and_compares_objects(metrics_factory, tmp_path):
    _run(tmp_path / "a", {"foo": 1, "obj": {"a": 2, "b": 1}, "extra": None})
    _run(tmp_path / "b", {"foo": 2, "obj": {"b": 1, "a": 2}})
    with metrics_factory(tmp_path) as db:
        expected = {"extra": {"a": None}, "foo": {"a": 1, "b": 2}}
        assert db.what_varies(["a", "b"]) == expected
        with pytest.raises(BatchError) as err:
            db.what_varies(["a", "absent", "b"])
        assert err.value.results == expected
        assert err.value.errors[0]["code"] == "run_not_found"
        assert db.what_varies(["b"]) == {}


def test_partial_results_and_error_order(metrics_factory, tmp_path):
    _run(tmp_path / "r")
    (tmp_path / "bad.plattli").write_bytes(b"broken")
    runs = ["r", "bad", "", "../bad", "missing"]
    with metrics_factory(tmp_path) as db:
        with pytest.raises(BatchError) as err:
            db.values(runs, ["unknown", "sparse", "obj", "nullable"], index=2)
        partial, problems = db.values(runs, ["unknown", "sparse", "obj", "nullable"], index=2, errors="collect")
        assert err.value.errors == problems
        assert err.value.results == partial == {"r": {"obj": (9, [9, {"label": "NaN"}]), "nullable": (9, None)}}
        assert [(e["run"], e.get("metric"), e["code"]) for e in problems] == [
            ("r", "unknown", "column_not_found"), ("r", "sparse", "index_out_of_range"),
            ("bad", None, "run_read_failed"), ("", None, "invalid_run_id"),
            ("../bad", None, "invalid_run_id"), ("missing", None, "run_not_found"),
        ]
        assert all(e["source"] and e["message"] for e in problems)


@pytest.mark.parametrize("zipped", [False, True])
def test_missing_storage_isolated_from_other_columns(metrics_factory, tmp_path, zipped):
    path = tmp_path / "r"
    path.mkdir()
    data = {"plattli.json": json.dumps({"run_rows": 1,
            "bad": {"dtype": "u8", "indices": [{"start": 2, "step": 1}]},
            "good": {"dtype": "u8", "indices": [{"start": 2, "step": 1}]}}),
            "good.u8": b"\x05"}
    if zipped:
        with zipfile.ZipFile(path / "metrics.plattli", "w") as z:
            for name, content in data.items():
                z.writestr(name, content)
    else:
        (path / "plattli.json").write_text(data["plattli.json"])
        (path / "good.u8").write_bytes(data["good.u8"])
    with metrics_factory(tmp_path) as db:
        for method in (db.values, db.tail, db.columns):
            result, errors = method(["r"], ["bad", "good"], errors="collect")
            assert list(result["r"]) == ["good"]
            assert [e["code"] for e in errors] == ["column_read_failed"]
        result, errors = db.table("r", ["bad", "good"], errors="collect")
        assert not result
        assert [e["code"] for e in errors] == ["table_read_failed"]


@pytest.mark.parametrize("zipped", [False, True])
def test_known_ids_open_one_reader_per_run_without_discovery(tmp_path, zipped, monkeypatch):
    _run(tmp_path / "r", zipped=zipped)
    opened = []
    original = Reader.__init__

    def record(reader, *args, **kwargs):
        opened.append(reader)
        original(reader, *args, **kwargs)

    monkeypatch.setattr(Reader, "__init__", record)
    monkeypatch.setattr(os, "scandir", lambda *_: pytest.fail("unexpected listing"))
    with Metrics(tmp_path) as db:
        db.values([], ["loss"])
        db.info([])
        db.what_varies([])
        assert not opened
        db.tail(["r", "r"], ["loss", "sparse", "loss"])
        assert len(opened) == 1
        db.info("r")
        db.values("r", "loss")
        db.columns("r", "loss")
        db.table(["r", "r"], ["loss", "sparse"])
        assert len(opened) == 5
        _, problems = db.info(["missing"], errors="collect")
        assert problems[0]["source"] == str(tmp_path)


def test_selections_validation_and_close(metrics_factory, tmp_path):
    _run(tmp_path / "r")
    with metrics_factory(tmp_path) as db:
        assert db.values([], ["loss"]) == db.info([]) == db.what_varies([]) == {}
        assert list(db.tail(["r", "r"], ["loss", "sparse", "loss"])["r"]) == ["loss", "sparse"]
        assert db.columns(["r"], []) == {"r": {}}
        with pytest.raises(RunError):
            db.runs(prefix="..")
        with pytest.raises(TypeError):
            db.values(["r"], ["loss"], index=True)
        with pytest.raises(ValueError):
            db.tail(["r"], ["loss"], errors="ignore")
    with pytest.raises(RuntimeError, match="closed"):
        db.runs()


@pytest.mark.parametrize("method", ["values", "tail", "columns"])
def test_dtype_checked_before_reads_even_for_empty_batches(metrics_factory, tmp_path, method):
    _run(tmp_path / "r")
    with metrics_factory(tmp_path) as db:
        read = getattr(db, method)
        for runs in ([], ["r"]):
            for dtype in (None, "not_a_dtype"):
                with pytest.raises(TypeError):
                    read(runs, "loss", dtype=dtype, errors="collect")
        values, errors = read("r", ["loss", "obj"], dtype=np.float64, errors="collect")
        assert values["r"]["loss"][1].dtype == np.float64
        assert [(e["metric"], e["code"]) for e in errors] == [("obj", "column_read_failed")]


def test_finalization_between_archive_and_directory_probes(tmp_path, monkeypatch):
    writer = DirectWriter(tmp_path / "metrics", config={}, write_threads=0)
    writer.write(loss=1.)
    writer.end_step()
    stat = Path.stat
    with Metrics(tmp_path) as db:
        assert db.runs() == ["metrics"]

        def finalize(path, *args, **kwargs):
            if path == tmp_path / "metrics/plattli.json":
                monkeypatch.setattr(Path, "stat", stat)
                writer.finish()
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", finalize)
        assert db.tail("metrics", "loss")["metrics"]["loss"] == (0, 1., 1)
        assert db.runs() == ["metrics"]


@pytest.mark.parametrize("method", ["values", "tail", "columns", "table"])
def test_finalization_removes_column_before_manifest(tmp_path, monkeypatch, method):
    writer = DirectWriter(tmp_path / "r", config={}, write_threads=0)
    writer.write(loss=1.)
    writer.end_step()
    # Pause cleanup after the archive is published, with plattli.json still present.
    monkeypatch.setattr("plattli.writer.rmtree", lambda root: (root / "loss.indices").unlink())
    original = Reader.manifest
    seen = []

    def finalize(reader):
        manifest = original(reader)
        if not seen:
            writer.finish(optimize=False)
        seen.append(reader.kind)
        return manifest

    monkeypatch.setattr(Reader, "manifest", finalize)
    with Metrics(tmp_path) as db:
        row = getattr(db, method)("r", "loss")["r"]
        assert seen == ["dir", "zip"]
        sample = (row[0], row[1]["loss"]) if method == "table" else row["loss"]
        if method in ("columns", "table"):
            assert sample[0].tolist() == [0]
            assert sample[1].tolist() == [1.]
        else:
            assert sample[:2] == (0, 1.)


def test_literal_ids_and_prefixes(metrics_factory, tmp_path):
    for run in ("a/b", "a/bb", "a%2Fb"):
        _run(tmp_path / run, {"id": run})
    with metrics_factory(tmp_path) as db:
        assert db.runs(prefix="a/b") == ["a/b"]
        assert db.runs(prefix="a%2Fb") == ["a%2Fb"]
        for run in ("a/b", "a%2Fb"):
            assert db.info(run)[run]["config"] == {"id": run}
        _run(tmp_path / "a/c")
        _run(tmp_path / "other")
        db.refresh(prefixes=["a"])
        assert db.runs() == ["a%2Fb", "a/b", "a/bb", "a/c"]
        db.refresh()
        assert "other" in db.runs()


def test_targeted_refresh_keeps_descendants_of_sibling_archives(metrics_factory, tmp_path):
    _run(tmp_path / "a/b", zipped=True)
    _run(tmp_path / "other", zipped=True)
    (tmp_path / "other/metrics.plattli").rename(tmp_path / "a.plattli")
    with metrics_factory(tmp_path) as db:
        assert db.runs() == ["a", "a/b"]
        db.refresh(prefixes=["a"])
        assert db.runs() == ["a", "a/b"]


def test_failed_hot_snapshot_does_not_leak_to_next_metric(metrics_factory, tmp_path):
    writer = DirectWriter(tmp_path / "r", write_threads=0, config={})
    writer.write(a=1, b=2)
    writer.end_step()
    hot = tmp_path / "r/plattli/hot.jsonl"
    hot.write_text('{"step":3,"a":3,"b":4}\n{"missing_step":4}\n')
    with metrics_factory(tmp_path) as db:
        for method in (db.values, db.tail, db.columns):
            results, failures = method("r", ["a", "b", "unlisted"], errors="collect")
            assert results == {"r": {}}
            assert [error["metric"] for error in failures] == ["a", "b", "unlisted"]
            assert all(e["code"] == "column_read_failed" and "step" in e["message"] for e in failures)
    with Reader(tmp_path / "r") as reader, pytest.raises(ValueError, match="step"):
        reader.tail("unlisted")
    hot.unlink()
    writer.finish()


def test_parent_archive_does_not_mask_child_named_metrics(metrics_factory, tmp_path):
    _run(tmp_path / "a", {"id": "parent"}, zipped=True)
    _run(tmp_path / "a/metrics", {"id": "child"})
    with metrics_factory(tmp_path) as db:
        info = db.info(["a", "a/metrics"])
        assert info["a"]["config"] == {"id": "parent"}
        assert info["a/metrics"]["config"] == {"id": "child"}
