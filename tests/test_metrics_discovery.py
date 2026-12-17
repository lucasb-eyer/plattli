import os
import zipfile
from pathlib import Path

import pytest

from plattli._dataset import _Dataset, _RunError


def _run(path):
    path.mkdir(parents=True)
    (path / "plattli.json").write_text("{}")


def _zip(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("plattli.json", "{}")


def _scans(monkeypatch):
    scans = []
    original = os.scandir

    def record(path):
        scans.append(Path(path))
        return original(path)

    monkeypatch.setattr(os, "scandir", record)
    return scans


def test_discovery_lazy_visible_hidden_and_exact_prefix(tmp_path, monkeypatch):
    visible, hidden = tmp_path / "v", tmp_path / "h"
    _run(visible / "a/1/plattli")
    _run(visible / "a/11")
    _zip(visible / "a%2F1.plattli")
    _zip(hidden / "a/11.plattli")
    _zip(hidden / "b/metrics.plattli")
    scans = _scans(monkeypatch)
    db = _Dataset(visible, hidden_roots=[hidden])
    assert not scans
    assert db.runs() == ["a%2F1", "a/1", "a/11"]
    assert not any(p.is_relative_to(hidden) for p in scans)
    scans.clear()
    assert db.runs(prefix="a/1") == ["a/1"]
    assert not scans
    assert db.runs(prefix="a/1", include_hidden=True) == ["a/1"]
    assert db.runs(prefix="b", include_hidden=True) == ["b"]
    assert not any(p.is_relative_to(visible) for p in scans)
    with pytest.raises(_RunError) as error:
        db.runs(include_hidden=True)
    assert error.value.code == "ambiguous_run"


def test_masks_depth_and_symlinks_apply_to_refresh_but_not_explicit_reads(tmp_path):
    _run(tmp_path / "good/r/plattli")
    _zip(tmp_path / "good/s/metrics.plattli")
    _zip(tmp_path / "good/t/t.plattli")
    _run(tmp_path / "good/deep/r")
    _run(tmp_path / "skip-this/r")
    _run(tmp_path / "good/secret")
    (tmp_path / "link").symlink_to(tmp_path / "good")
    db = _Dataset(tmp_path, exclude=["plattli", "metrics.plattli", "skip-*", "good/secret"])
    assert db.runs() == ["good/r", "good/s", "good/t"]
    masked = ["good/deep/r", "skip-this/r", "good/secret"]
    db.refresh(prefixes=masked + ["link/r", "good/r/plattli"])
    assert db.runs() == ["good/r", "good/s", "good/t"]
    for name in masked:
        assert db.read(name, lambda reader: reader.manifest()) == {}


def test_targeted_refresh_prunes_only_selected_subtrees(tmp_path, monkeypatch):
    _zip(tmp_path / "a/old.plattli")
    _zip(tmp_path / "aa/old.plattli")
    db = _Dataset(tmp_path)
    db.refresh()
    (tmp_path / "a/old.plattli").unlink()
    _zip(tmp_path / "a/new.plattli")
    _zip(tmp_path / "aa/new.plattli")
    scans = _scans(monkeypatch)
    db.refresh(prefixes=["a/new", "a"])
    assert db.runs() == ["a/new", "aa/old"]
    assert scans == [tmp_path / "a"]
    db.refresh(prefixes="aa/new")
    assert db.runs() == ["a/new", "aa/new", "aa/old"]


def test_nested_hides_prune_without_rescanning_and_unhide_only_changed_prefix(tmp_path, monkeypatch):
    _zip(tmp_path / "a/1.plattli")
    _run(tmp_path / "a/2")
    _run(tmp_path / "b")
    scans = _scans(monkeypatch)
    db = _Dataset(tmp_path, hide_prefixes=["a"])
    assert db.runs() == ["b"]
    assert tmp_path / "a" not in scans
    assert db.runs(prefix="a/2", include_hidden=True) == ["a/2"]
    scans.clear()
    db.set_hide_prefixes(["a", "a/1", "b"])
    assert db.runs() == []
    assert not scans
    db.set_hide_prefixes(["a/1", "b"])
    assert db.runs() == ["a/2"]
    assert tmp_path / "b" not in scans
    assert db.runs(include_hidden=True) == ["a/1", "a/2", "b"]
    assert db.runs() == ["a/2"]


@pytest.mark.parametrize("read_first", [False, True])
def test_move_to_hidden_rechecks_duplicates_and_removes_stale_visible_id(tmp_path, read_first):
    visible, hidden = tmp_path / "v", tmp_path / "h"
    _run(visible / "r")
    hidden.mkdir()
    db = _Dataset(visible, hidden_roots=[hidden])
    assert db.runs() == ["r"]
    (visible / "r").rename(hidden / "r")
    if read_first:
        assert db.read("r", lambda reader: reader.manifest()) == {}
        assert db.runs() == []
    assert db.runs(include_hidden=True) == ["r"]
    assert db.runs() == []


def test_incomplete_scan_fails_and_retries(tmp_path, monkeypatch):
    _run(tmp_path / "a")
    _run(tmp_path / "b/plattli")
    db = _Dataset(tmp_path)
    original = os.scandir

    def denied(path):
        if Path(path) == tmp_path / "b/plattli":
            raise PermissionError("no access")
        return original(path)

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", denied)
        with pytest.raises(_RunError, match="no access") as error:
            db.runs()
        assert error.value.code == "incomplete_scan"
    assert db.runs() == ["a", "b"]


def test_refresh_does_not_introduce_marker_aliases(tmp_path):
    _zip(tmp_path / "x/x.plattli")
    _zip(tmp_path / "y/metrics.plattli")
    _run(tmp_path / "z/plattli")
    db = _Dataset(tmp_path)
    assert db.runs() == ["x", "y", "z"]
    db.refresh(prefixes=["x/x", "y/metrics", "z/plattli"])
    assert db.runs() == ["x", "y", "z"]


def test_targeted_discovery_stops_at_ancestor_runs(tmp_path):
    _zip(tmp_path / "a/metrics.plattli")
    _zip(tmp_path / "b/b.plattli")
    _run(tmp_path / "c")
    _run(tmp_path / "d/plattli")
    prefixes = ["a/child", "a/metrics", "b/child", "c/child", "d/plattli/sub"]
    for prefix in prefixes:
        _run(tmp_path / prefix)

    db = _Dataset(tmp_path, max_depth=None)
    assert db.runs() == ["a", "b", "c", "d"]
    db.refresh(prefixes=prefixes)
    assert db.runs() == ["a", "b", "c", "d"]
    hidden = _Dataset(roots=[], hidden_roots=[tmp_path], max_depth=None)
    for prefix in prefixes:
        assert hidden.runs(prefix=prefix, include_hidden=True) == []


def test_old_explicit_lookup_cannot_prune_refreshed_listing(tmp_path):
    _run(tmp_path / "r")
    db = _Dataset(tmp_path)
    assert db.runs() == ["r"]
    before = db._index.snapshot()
    db.refresh(prefixes=["r"])
    db._index.discard("r", before)
    assert db.runs() == ["r"]


def test_warm_lookup_still_probes_all_roots_and_fresh_archives(tmp_path, monkeypatch):
    visible, hidden = tmp_path / "v", tmp_path / "h"
    _run(visible / "r/plattli")
    hidden.mkdir()
    db = _Dataset(visible, hidden_roots=[hidden])
    assert db.runs() == ["r"]
    _zip(visible / "r/metrics.plattli")
    assert db.runs() == ["r"]
    scans = _scans(monkeypatch)
    assert db.read("r", lambda reader: reader.kind) == "zip"
    _run(hidden / "r")
    with pytest.raises(_RunError) as error:
        db.read("r", lambda reader: reader.kind)
    assert error.value.code == "ambiguous_run"
    assert not scans


def test_archive_and_live_directory_do_not_trigger_hidden_lookup(tmp_path):
    visible, hidden = tmp_path / "v", tmp_path / "h"
    _run(visible / "r/plattli")
    _zip(visible / "r.plattli")
    _run(hidden / "r")
    db = _Dataset(visible, hidden_roots=[hidden])
    assert db.runs() == ["r"]
    with pytest.raises(_RunError) as error:
        db.runs(include_hidden=True)
    assert error.value.code == "ambiguous_run"
