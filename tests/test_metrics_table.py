import numpy as np
import pytest

from plattli import BulkWriter, CompactingWriter, Reader
from plattli.metrics import BatchError


def test_table_matches_reader_per_run(metrics_factory, tmp_path):
    runs = ["s/2", "s/1"]
    for i, run in enumerate(runs):
        writer = BulkWriter(tmp_path / run, config={})
        for step in (2, 4, 9, 15 + i):
            writer.step = step
            writer.write(counter=10**30 + step, tags=[step, {"run": run}], dense=256 if step == 4 else step)
            if step != 4:
                writer.write(sparse=step)
            writer.end_step()
        writer.finish(zip=i == 0)

    # The out-of-range dense value at step 4 disappears before the uint8 cast.
    names = ["sparse", "dense", "tags", "counter"]
    dtype = {"dense": np.uint8, "sparse": "storage"}
    with metrics_factory(tmp_path) as db:
        for selector in ({}, {"start": np.uint32(2), "stop": np.float32(9)}, {"istart": 1, "istop": 2},
                         {"on": "counter", "istart": 1, "istop": 2}, {"istart": np.int64(-2), "istop": -1}):
            tables = db.table(runs + runs, iter(names), dtype=dtype, **selector)
            assert list(tables) == runs
            assert tables.hot_tail == dict.fromkeys(runs, "include")
            for run, (steps, columns) in tables.items():
                with Reader(tmp_path / run) as reader:
                    expected, values = reader.table(names, dtype=dtype, **selector)
                assert steps.dtype == np.uint32
                assert steps.tolist() == expected.tolist()
                assert list(columns) == names
                for name in names:
                    assert columns[name].dtype == values[name].dtype
                    assert columns[name].tolist() == values[name].tolist()

        steps, columns = db.table("s/2", "dense", on="counter", vstart=10**30 + 4, vstop=10**30 + 9)["s/2"]
        assert steps.tolist() == [4, 9]
        assert list(columns) == ["dense"]
        assert columns["dense"].tolist() == [256, 9]


def test_table_failures_drop_only_the_affected_run(metrics_factory, tmp_path):
    for run in ("ok", "missing", "overflow"):
        writer = BulkWriter(tmp_path / run, config={})
        writer.write(a=256 if run == "overflow" else 3)
        if run != "missing":
            writer.write(b=4)
        writer.finish()
    runs = ["missing", "ok", "absent", "overflow"]
    with metrics_factory(tmp_path) as db:
        with pytest.raises(BatchError) as err:
            db.table(runs, ["a", "b"], dtype=np.uint8)
        partial, problems = db.table(runs, ["a", "b"], dtype=np.uint8, errors="collect")
        assert err.value.errors == problems
        assert list(err.value.results) == list(partial) == ["ok"]
        assert partial["ok"][1]["a"].tolist() == [3]
        assert [(e["run"], e["code"]) for e in problems] == [
            ("missing", "column_not_found"), ("absent", "run_not_found"), ("overflow", "table_read_failed"),
        ]
        assert problems[0]["metric"] == "b"
        result, errors = db.table("missing", "a", on="b", errors="collect")
        assert not result
        assert errors[0]["code"] == "column_not_found" and errors[0]["metric"] == "b"


def test_table_reloads_hot_rows(metrics_factory, tmp_path):
    with CompactingWriter(tmp_path / "a", hotsize=10, config={}) as writer, metrics_factory(tmp_path) as db:
        for step, expected in [(2, [2]), (4, [2]), (9, [2, 9])]:
            writer.step = step
            writer.write(loss=1 / step)
            if step != 4:
                writer.write(tokens=10**30 + step)
            writer.end_step()
            steps, values = db.table("a", ["loss", "tokens"])["a"]
            assert steps.tolist() == expected
            assert values["tokens"].tolist() == [10**30 + s for s in expected]


def test_table_validates_before_reading(metrics_factory, tmp_path):
    with metrics_factory(tmp_path) as db:
        assert db.table([], "loss") == {}
        with pytest.raises(ValueError, match="at least one"):
            db.table(["r"], [])
        for invalid in ({"on": ""}, {"start": 2, "istop": 3}, {"vstop": 1},
                        {"dtype": {"unknown": float}}, {"stop": np.inf}, {"hot_tail": "sometimes"}):
            with pytest.raises(ValueError):
                db.table([], "loss", **invalid)
        for invalid in ({"istart": 0.5}, {"istop": True}, {"dtype": {"loss": None}}):
            with pytest.raises(TypeError):
                db.table(["r"], "loss", errors="collect", **invalid)
