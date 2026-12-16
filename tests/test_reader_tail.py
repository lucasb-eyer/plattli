import json
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from plattli import BulkWriter, DirectWriter, Reader


@pytest.mark.parametrize("zipped", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_tail_matches_last_scalar_and_per_metric_count(tmp_path, zipped, optimize):
    writer = BulkWriter(tmp_path, config={})
    # Five runs of five steps produce ranges when optimized and explicit indices otherwise.
    steps = [step for step in range(50) if step % 10 < 5]
    for row, step in enumerate(steps):
        writer.step = step
        writer.write(raw=10**30 + row**2, by_row=10**30 + 3 * row, by_step=10**30 + 7 * step,
                     large=np.uint64(2**63 + row**2), small=np.int16(row**2), loss=1 / (step + 1),
                     payload=[step, {"row": row}], nullable=None)
        if step in (2, 4, 12):
            writer.write(sparse=step)
        writer.end_step()
    writer.finish(optimize=optimize, zip=zipped)

    with Reader(tmp_path) as reader:
        for name in reader.metrics():
            for dtype in ("standard", "storage"):
                # Use the range reader as an independent reference for both APIs.
                steps, values = reader.metric(name, istart=-1, dtype=dtype)
                step, value, count = reader.tail(name, dtype=dtype)
                assert (step, value, count) == (steps[0], values[0], reader.rows(name)), name
                assert type(step) is np.uint32
                assert type(value) is type(values[0]), name
                assert type(count) is int
                sample = reader.metric(name, idx=-1, dtype=dtype)
                assert sample == (step, value)
                assert type(sample[1]) is type(value)
        assert reader.tail("raw") == (44, 10**30 + 24**2, 25)
        assert reader.tail("by_row") == (44, 10**30 + 3 * 24, 25)
        assert reader.tail("by_step") == (44, 10**30 + 7 * 44, 25)
        assert reader.tail("sparse") == (12, 12, 3)
        assert reader.tail("payload") == (44, [44, {"row": 24}], 25)
        assert reader.tail("nullable") == (44, None, 25)


def test_tail_merges_only_newer_hot_samples_and_respects_exclusion(tmp_path):
    (tmp_path / "plattli.json").write_text(json.dumps({
        "loss": {"dtype": "f32", "indices": [{"start": 2, "step": 2}]},
        "committed": {"dtype": "u8", "indices": [{"start": 4, "step": 1}]},
        "new": {"dtype": "i128", "indices": []},
        "empty": {"dtype": "jsonl", "indices": []},
    }))
    np.asarray([1, 0.5], dtype=np.float32).tofile(tmp_path / "loss.f32")
    (tmp_path / "committed.u8").write_bytes(bytes([7]))
    (tmp_path / "hot.compacting.jsonl").write_text('{"step":4,"loss":0.5,"committed":6}\n{"step":6,"new":1}\n')
    (tmp_path / "hot.jsonl").write_text(
        '{"step":9,"loss":0.25,"new":100000000000000000001}\n'
        '{"step":10,"other":[1,2]}\n'
        '{"step":11,"loss":'
    )
    with Reader(tmp_path) as reader:
        assert reader.tail("loss") == (9, 0.25, 3)
        assert type(reader.tail("loss")[1]) is np.float32
        assert type(reader.tail("loss", dtype=np.float64)[1]) is np.float64
        assert type(reader.metric("loss", idx=-1, dtype=np.float64)[1]) is np.float64
        for bounds in ({"stop": 4}, {"istop": 2}, {"vstart": 0.5}):
            assert reader.metric("loss", idx=-1, **bounds) == (4, 0.5)
        assert reader.tail("committed") == (4, 7, 1)
        assert reader.tail("new") == (9, 10**20 + 1, 2)
        with pytest.raises(OverflowError):
            reader.tail("new", dtype=np.int64)
        assert reader.tail("other") == (10, [1, 2], 1)
        with pytest.raises(TypeError):
            reader.tail("other", dtype=np.int64)
        with pytest.raises(IndexError):
            reader.tail("empty")
        with pytest.raises(KeyError):
            reader.tail("missing")
    with Reader(tmp_path, exclude_hot=True) as reader:
        assert reader.tail("loss") == (4, 0.5, 2)
        with pytest.raises(IndexError):
            reader.tail("new")
        with pytest.raises(KeyError):
            reader.tail("other")


def test_tail_uses_last_complete_index_value_pair(tmp_path):
    (tmp_path / "plattli.json").write_text(json.dumps({
        "loss": {"dtype": "f32", "indices": "indices"},
        "note": {"dtype": "jsonl", "indices": "indices"},
    }))
    for name in ("loss", "note"):
        np.asarray([2, 4, 9], dtype=np.uint32).tofile(tmp_path / f"{name}.indices")
    (tmp_path / "loss.f32").write_bytes(np.asarray([1, 0.5, 0.25], dtype=np.float32).tobytes()[:-1])
    (tmp_path / "note.jsonl").write_text('null\n{"ok":true}\n{"partial":')
    with Reader(tmp_path) as reader:
        assert reader.tail("loss") == (4, 0.5, 2)
        assert reader.tail("note") == (4, {"ok": True}, 2)


def test_tail_follows_live_step_sequence_growth(tmp_path):
    writer = DirectWriter(tmp_path, write_threads=0)
    for step in (2, 4, 9):
        writer.step = step
        writer.write(counter=10**23 + 7 * step)
        writer.end_step()
    with Reader(tmp_path) as reader:
        assert reader.tail("counter") == (9, 10**23 + 63, 3)
        writer.write(counter=10**23 + 70)
        writer.end_step()
        reader.refresh()
        assert reader.tail("counter") == (10, 10**23 + 70, 4)
    writer.finish(zip=False)


@pytest.mark.parametrize("source", ["cold", "hot", "sequence"])
def test_latest_sample_reads_only_the_last_index_and_at_most_one_value(tmp_path, source, monkeypatch):
    count = 100_000
    spec = {"dtype": "f32", "indices": "indices"}
    np.arange(count, dtype=np.uint32).tofile(tmp_path / "loss.indices")
    if source == "sequence":
        spec.update(dtype="i64", values="sequence")
        (tmp_path / "loss.values").write_text(json.dumps({
            "dtype": "i64", "values": {"start": 0, "step": 1, "on": "step"},
        }))
    else:
        np.arange(count, dtype=np.float32).tofile(tmp_path / "loss.f32")
    (tmp_path / "plattli.json").write_text(json.dumps({"loss": spec}))
    if source == "hot":
        (tmp_path / "hot.jsonl").write_text('{"step":100000,"loss":100000}\n')
    reads = []
    original_open = Path.open

    def track_open(path, *args, **kwargs):
        fh = original_open(path, *args, **kwargs)
        if path.suffix in (".indices", ".f32"):
            read = fh.read

            def track_read(size=-1):
                reads.append((path.name, fh.tell(), size))
                return read(size)

            fh.read = track_read
        return fh

    expected = [("loss.indices", (count - 1) * 4, 4)]
    if source == "cold":
        expected.append(("loss.f32", (count - 1) * 4, 4))
    monkeypatch.setattr(Path, "open", track_open)
    with Reader(tmp_path) as reader:
        last = count if source == "hot" else count - 1
        assert reader.tail("loss") == (last, last, last + 1)
        assert reads == expected
        reads.clear()
        assert reader.metric("loss", idx=np.int64(-1)) == (last, last)
        assert reads == expected


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_latest_sample_seeks_in_zip_members(tmp_path, compression):
    count = 100_000
    with zipfile.ZipFile(tmp_path / "metrics.plattli", "w", compression=compression) as archive:
        archive.writestr("plattli.json", '{"loss":{"indices":"indices","dtype":"f32"}}')
        archive.writestr("loss.indices", np.arange(count, dtype=np.uint32).tobytes())
        # Force a ZIP64 extra field in the local header only.
        with archive.open("loss.f32", "w", force_zip64=True) as member:
            member.write(np.arange(count, dtype=np.float32).tobytes())
    with Reader(tmp_path) as reader:
        reader.manifest()
        # Include the work zipfile does to seek, not just the requested slice.
        with mock.patch.object(reader._zip_fh, "read", wraps=reader._zip_fh.read) as read:
            assert reader.tail("loss") == (count - 1, count - 1, count)
            assert reader.metric("loss", idx=-1) == (count - 1, count - 1)
        if compression == zipfile.ZIP_STORED:
            sizes = [call.args[0] for call in read.call_args_list]
            assert min(sizes) >= 0 and sum(sizes) < 512  # Two headers and two scalars per call.


@pytest.mark.parametrize("short_member", ["loss.indices", "loss.f32"])
def test_short_zip_members_fail_without_retry(tmp_path, short_member):
    with zipfile.ZipFile(tmp_path / "metrics.plattli", "w") as archive:
        archive.writestr("plattli.json", '{"loss":{"indices":"indices","dtype":"f32"}}')
        for name, dtype in (("loss.indices", np.uint32), ("loss.f32", np.float32)):
            archive.writestr(name, np.arange(2 if name == short_member else 3, dtype=dtype).tobytes())
        # The central directory advertises a third row that was never stored.
        archive.getinfo(short_member).file_size += 4
    with Reader(tmp_path) as reader, mock.patch.object(reader, "refresh") as refresh:
        with pytest.raises(zipfile.BadZipFile):
            reader.tail("loss")
        with pytest.raises(zipfile.BadZipFile):
            reader.metric("loss", idx=-1)
        refresh.assert_not_called()


def test_tail_keeps_the_captured_count_when_a_new_row_lands(tmp_path, monkeypatch):
    with DirectWriter(tmp_path, write_threads=0) as writer:
        for loss in (1.0, 0.5):
            writer.write(loss=loss)
            writer.end_step()
        with Reader(tmp_path) as reader:
            read = reader._read_numeric_bytes

            def append_during_read(*args):
                writer.write(loss=0.25)
                writer.end_step()
                return read(*args)

            with monkeypatch.context() as patch:
                patch.setattr(reader, "_read_numeric_bytes", append_during_read)
                assert reader.tail("loss") == (1, 0.5, 2)
            reader.refresh()
            assert reader.tail("loss") == (2, 0.25, 3)


def test_tail_restarts_if_the_selected_value_disappears(tmp_path, monkeypatch):
    (tmp_path / "plattli.json").write_text('{"loss":{"indices":"indices","dtype":"f32"}}')
    np.asarray([2, 4, 9], dtype=np.uint32).tofile(tmp_path / "loss.indices")
    values = tmp_path / "loss.f32"
    np.asarray([1, 0.5, 0.25], dtype=np.float32).tofile(values)
    with Reader(tmp_path) as reader:
        assert reader.rows("loss") == 3
        read = reader._read_value_slice

        def truncate_before_read(name, spec, offset, count):
            if offset == 2:
                with values.open("r+b") as f:
                    f.truncate(8)
            return read(name, spec, offset, count)

        monkeypatch.setattr(reader, "_read_value_slice", truncate_before_read)
        assert reader.tail("loss") == (4, 0.5, 2)
