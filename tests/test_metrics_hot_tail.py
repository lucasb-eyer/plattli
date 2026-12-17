import json

import pytest

from plattli import Reader
from plattli.metrics import Metrics


@pytest.fixture
def live(tmp_path):
    for run in ("a", "b"):
        path = tmp_path / run
        path.mkdir()
        (path / "plattli.json").write_text(json.dumps({
            "loss": {"indices": [{"start": 2, "step": 2}], "dtype": "u8"},
            "new": {"indices": [], "dtype": "u8"},
        }))
        (path / "loss.u8").write_bytes(bytes([4, 2]))
        (path / "hot.jsonl").write_text('{"step":9,"loss":1,"new":3}\n')
    return tmp_path


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("budget,policy", [(3, "exclude"), (4, "include")])
def test_auto_uses_distinct_run_width_before_scheduling(metrics_factory, live, workers, budget, policy):
    with metrics_factory(live, workers=workers, hot_tail_metric_budget=budget) as db:
        runs = ["b", "a", "b"]
        tail = db.tail(runs, ["loss"], hot_tail="auto")
        values = db.values(runs, ["loss"], hot_tail="auto")
        columns = db.columns(runs, ["loss"], hot_tail="auto")
        for batch in (tail, values, columns):
            assert list(batch) == ["b", "a"]
            assert batch.hot_tail == {"b": policy, "a": policy}
        for run in ("b", "a"):
            expected = (4, 2, 2) if policy == "exclude" else (9, 1, 3)
            assert tail[run]["loss"] == expected
            assert values[run]["loss"] == expected[:2]
            steps, data = columns[run]["loss"]
            assert (steps[-1], data[-1], len(data)) == expected
        assert db.tail("a", "new", hot_tail="auto")["a"]["new"] == (9, 3, 1)
        assert db.columns("a", "new", hot_tail="exclude")["a"]["new"][0].size == 0
        result, issues = db.tail("a", "new", hot_tail="exclude", errors="collect")
        assert result.hot_tail == {"a": "exclude"}
        assert issues[0]["code"] == "index_out_of_range"


def test_explicit_policies_and_auto_with_missing_runs(metrics_factory, live):
    with metrics_factory(live, hot_tail_metric_budget=0) as db:
        assert db.tail(["a", "b"], "loss")["a"]["loss"] == (9, 1, 3)
        assert db.tail(["a", "b"], "loss", hot_tail="exclude")["a"]["loss"] == (4, 2, 2)
        assert db.values("a", "loss", hot_tail="auto")["a"]["loss"] == (4, 2)
        result, issues = db.tail(["missing", "a", "a"], "loss", hot_tail="auto", errors="collect")
        assert result == {"a": {"loss": (4, 2, 2)}}
        assert [e["code"] for e in issues] == ["run_not_found"]
        with pytest.raises(ValueError):
            db.tail("a", "loss", hot_tail="sometimes")


def test_explicit_policies_and_single_run_auto_need_one_reader(live, monkeypatch):
    opened = []
    original = Reader.__init__

    def record(reader, *args, **kwargs):
        opened.append(reader)
        original(reader, *args, **kwargs)

    monkeypatch.setattr(Reader, "__init__", record)
    with Metrics(live, hot_tail_metric_budget=0) as db:
        db.tail(["a", "b"], "loss")
        assert len(opened) == 2
        db.tail(["a", "b"], "loss", hot_tail="exclude")
        assert len(opened) == 4
        db.values("a", "loss", hot_tail="auto")
        assert len(opened) == 5
        db.tail(["missing", "a", "a"], "loss", hot_tail="auto", errors="collect")
        assert len(opened) == 7
