import io
import json
import struct
import zipfile

import numpy as np
import pytest

from plattli import BulkWriter, Reader, encode_numeric
from plattli._bundle import build_bundle, column_payload, decode_bundle
from plattli.metrics import Metrics


def test_archive_sequences_stay_compact_and_exact(tmp_path, monkeypatch):
    writer = BulkWriter(tmp_path / "r", config={})
    steps = [0, 100, 200, 251]
    for i, step in enumerate(steps):
        writer.step = step
        writer.write(zero=np.float32(-0.), count=10 - i, tokens=10**20 + 1 + step * 2)
        writer.end_step()
    writer.finish()

    def no_expansion(*args, **kwargs):
        pytest.fail("expanded an archived sequence on the server")

    monkeypatch.setattr(Reader, "_read_value_slice", no_expansion)
    names = ["tokens", "count", "zero"]
    with Metrics(tmp_path) as db:
        data, _ = build_bundle(db, ["r"], names, "include")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        row = json.loads(archive.read("meta.json"))["r"]
        assert all(item["values"] is None for item in row.values())
        assert row["tokens"]["spec"]["values"]["on"] == "step"
    result, errors = decode_bundle(data, ["r"], names, "storage")
    assert not errors
    assert result["r"]["tokens"][0].tolist() == steps
    assert result["r"]["tokens"][1].tolist() == [10**20 + 1 + step * 2 for step in steps]
    assert result["r"]["count"][1].tolist() == [10, 9, 8, 7]
    assert np.signbit(result["r"]["zero"][1]).all()


@pytest.mark.parametrize("zipped", [False, True])
def test_raw_i128_never_goes_through_numpy_on_server(tmp_path, monkeypatch, zipped):
    values = [10**23 + 2, -(10**23 + 7), -1]
    writer = BulkWriter(tmp_path / "r", config={})
    for step, value in zip([0, 3, 7], values):
        writer.step = step
        writer.write(counter=value)
        writer.end_step()
    writer.finish(optimize=False, zip=zipped)
    monkeypatch.setattr("plattli.reader._decode_numeric", lambda *_: pytest.fail("decoded raw i128"))
    with Reader(tmp_path / "r") as reader:
        assert column_payload(reader, "counter", "values") == ("i128", encode_numeric(values, "i128"))
    with Metrics(tmp_path) as db:
        data, _ = build_bundle(db, ["r"], ["counter"], "include")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.read("columns/0/0.i128") == encode_numeric(values, "i128")
        assert archive.read("columns/0/0.indices") == struct.pack("<3I", 0, 3, 7)


def test_numbered_members_and_ordered_errors(tmp_path):
    # Both would be a/b/loss.u8 if we concatenated IDs and metric names.
    with zipfile.ZipFile(tmp_path / "a.plattli", "w") as archive:
        archive.writestr("plattli.json", json.dumps({"b/loss": {"dtype": "u8", "indices": "indices"}}))
        archive.writestr("b/loss.u8", b"\x01")
        archive.writestr("b/loss.indices", struct.pack("<I", 5))
    other = tmp_path / "a/b"
    other.mkdir(parents=True)
    (other / "plattli.json").write_text(json.dumps({"loss": {"dtype": "u8", "indices": "indices"}}))
    (other / "loss.u8").write_bytes(b"\x02")
    (other / "loss.indices").write_bytes(struct.pack("<I", 9))
    runs, names = ["a", "missing", "a/b"], ["loss", "b/loss"]
    with Metrics(tmp_path) as db:
        data, _ = build_bundle(db, runs, names, "include")
        empty, _ = build_bundle(db, runs, [], "include")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ["columns/0/1.u8", "columns/0/1.indices",
                                      "columns/2/0.u8", "columns/2/0.indices", "meta.json"]
        meta = json.loads(archive.read("meta.json"))
        assert list(meta) == runs
        assert all(list(row) == names for row in meta.values())
    results, errors = decode_bundle(data, runs, names, "standard")
    assert [(e["run"], e.get("metric"), e["code"]) for e in errors] == [
        ("a", "loss", "column_not_found"),
        ("missing", None, "run_not_found"),
        ("a/b", "b/loss", "column_not_found"),
    ]
    assert [a.tolist() for a in results["a"]["b/loss"]] == [[5], [1]]
    assert [a.tolist() for a in results["a/b"]["loss"]] == [[9], [2]]
    assert decode_bundle(empty, runs, [], "standard") == ({"a": {}, "a/b": {}}, errors[1:2])


def test_hot_steps_heads_ranges_and_json(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    (root / "plattli.json").write_text(json.dumps({
        "inline": {"dtype": "i128", "indices": {"start": 2, "step": 2},
                   "values": {"start": 10**25, "step": 1, "count": 2}},
        "head": {"dtype": "i64", "indices": "indices", "values": "sequence"},
        "ranges": {"dtype": "u8", "indices": "ranges"},
    }))
    (root / "head.indices").write_bytes(struct.pack("<2I", 2, 4))
    (root / "head.values").write_text(json.dumps({"dtype": "i128", "values": {"start": 10**25, "step": 1}}))
    (root / "ranges.ranges").write_bytes(struct.pack("<II", 2, 2))
    (root / "ranges.u8").write_bytes(b"\x01\x02")
    (root / "hot.jsonl").write_text(json.dumps(
        {"step": 9, "inline": 10**25 + 7, "head": 10**25 + 7, "ranges": 3, "new": [1, None]}) + "\n")
    names = ["inline", "head", "ranges", "new"]
    with Metrics(tmp_path, hot_tail_metric_budget=2) as db:
        with Reader(root) as reader:
            assert column_payload(reader, "ranges", "indices") == ("u32", struct.pack("<3I", 2, 4, 9))
            assert column_payload(reader, "head", "values")[0] == "i128"
        data, policy = build_bundle(db, ["r"], names, "include")
        assert policy == "include"
        values_only, _ = build_bundle(db, ["r"], names, "include", include_indices=False)
        cold, policy = build_bundle(db, ["r"], names, "auto")
        assert policy == "exclude"
    with zipfile.ZipFile(io.BytesIO(values_only)) as archive:
        row = json.loads(archive.read("meta.json"))["r"]
        assert all("indices" not in item and item["spec"]["indices"] == "indices" for item in row.values())
        assert not any(path.endswith(".indices") for path in archive.namelist())
    result, errors = decode_bundle(data, ["r"], names, "storage")
    assert not errors
    for name in ["inline", "head"]:
        assert result["r"][name][0].tolist() == [2, 4, 9]
        assert result["r"][name][1].tolist() == [10**25, 10**25 + 1, 10**25 + 7]
    assert result["r"]["ranges"][1].tolist() == [1, 2, 3]
    assert result["r"]["new"][1].tolist() == [[1, None]]
    result, errors = decode_bundle(cold, ["r"], names, "standard")
    assert [(e["metric"], e["code"]) for e in errors] == [("new", "column_not_found")]
    assert all(steps.tolist() == [2, 4] for steps, _ in result["r"].values())


def test_promotion_retries_metadata_together_with_bytes(tmp_path, monkeypatch):
    path = tmp_path / "r"
    path.mkdir()
    manifest = path / "plattli.json"
    manifest.write_text('{"x":{"dtype":"u8","indices":{"start":0,"step":1}}}')
    (path / "x.u8").write_bytes(bytes([1, 2]))
    read = Reader._read_numeric_bytes

    def promote(reader, *args):
        monkeypatch.setattr(Reader, "_read_numeric_bytes", read)
        (path / "x.i64").write_bytes(struct.pack("<3q", 1, 2, 300))
        manifest.write_text('{"x":{"dtype":"i64","indices":{"start":0,"step":1}}}')
        (path / "x.u8").unlink()
        return read(reader, *args)

    monkeypatch.setattr(Reader, "_read_numeric_bytes", promote)
    with Metrics(tmp_path) as db:
        data, _ = build_bundle(db, ["r"], ["x"], "include")
    result, errors = decode_bundle(data, ["r"], ["x"], "storage")
    assert not errors
    steps, values = result["r"]["x"]
    assert steps.tolist() == [0, 1, 2]
    assert values.dtype == np.int64
    assert values.tolist() == [1, 2, 300]


def test_compacted_only_reads_keep_matching_steps_during_append(tmp_path, monkeypatch):
    path = tmp_path / "r"
    path.mkdir()
    (path / "plattli.json").write_text('{"x":{"dtype":"u8","indices":"indices"}}')
    (path / "x.indices").write_bytes(struct.pack("<2I", 2, 4))
    (path / "x.u8").write_bytes(bytes([1, 2]))
    read = Reader._read_numeric_bytes

    def append(reader, *args):
        data = read(reader, *args)
        (path / "x.indices").write_bytes(struct.pack("<3I", 2, 4, 9))
        (path / "x.u8").write_bytes(bytes([1, 2, 3]))
        return data

    monkeypatch.setattr(Reader, "_read_numeric_bytes", append)
    with Metrics(tmp_path) as db:
        data, _ = build_bundle(db, ["r"], ["x"], "exclude")
    result, errors = decode_bundle(data, ["r"], ["x"], "storage")
    assert not errors
    assert [a.tolist() for a in result["r"]["x"]] == [[2, 4], [1, 2]]


def test_table_writes_shared_steps_and_rechecks_sequences_after_alignment(tmp_path):
    writer = BulkWriter(tmp_path / "a/b", config={})
    for i, step in enumerate([2, 4, 7, 10]):
        writer.step = step
        writer.write(**{"train/row": 10**24 + i, "tokens": 10**25 + 2 * step})
        if step != 7:
            writer.write(tags=[step, None])
        writer.end_step()
    writer.finish()
    names = ["train/row", "tokens", "tags"]
    with Metrics(tmp_path) as db:
        data, policy = build_bundle(db, ["a/b", "bad"], names, "include", table={})
    assert policy == "include"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        meta = json.loads(archive.read("meta.json"))
        assert meta["bad"]["error"]["code"] == "run_not_found"
        table = meta["a/b"]
        assert archive.read(table["steps"]["path"]) == struct.pack("<3I", 2, 4, 10)
        columns = table["columns"]
        assert columns["tokens"]["values"] == {"on": "step", "start": 10**25, "step": 2, "count": 3}
        # [0, 1, 3] is no longer a sequence on either rows or steps.
        raw = columns["train/row"]
        assert raw["dtype"] == "i128"
        assert archive.read(raw["path"]) == encode_numeric([10**24 + i for i in (0, 1, 3)], "i128")
        assert len(archive.namelist()) == 4
    result, errors = decode_bundle(data, ["a/b", "bad"], names, "standard", table=True)
    assert [e["run"] for e in errors] == ["bad"]
    assert result["a/b"][1]["tags"].tolist() == [[2, None], [4, None], [10, None]]


def test_table_fetches_only_the_requested_value_window(tmp_path, monkeypatch):
    path = tmp_path / "r"
    path.mkdir()
    (path / "plattli.json").write_text(json.dumps({
        "loss": {"dtype": "f32", "indices": {"start": 0, "step": 1, "stop": 20_000}},
        "run_rows": 20_000,
    }))
    np.arange(20_000, dtype=np.float32).tofile(path / "loss.f32")
    reads = []
    original = Reader._read_numeric_bytes

    def record(reader, name, dtype, offset, count):
        reads.append((offset, count))
        return original(reader, name, dtype, offset, count)

    monkeypatch.setattr(Reader, "_read_numeric_bytes", record)
    with Metrics(tmp_path) as db:
        data, _ = build_bundle(db, ["r"], ["loss"], "include", table={"start": 19000, "stop": 19199})
    assert reads == [(19000, 200)]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        table = json.loads(archive.read("meta.json"))["r"]
        assert table["steps"]["values"] == {"start": 19000, "step": 1, "count": 200}
        assert table["columns"]["loss"]["bytes"] == 800
