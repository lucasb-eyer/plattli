import json
import os
import zipfile
from pathlib import Path

import pytest

from plattli import Reader
from plattli._dataset import _Dataset, _RunError


def _directory(path, value="dir"):
    path.mkdir(parents=True)
    (path / "plattli.json").write_text("{}")
    (path / "config.json").write_text(json.dumps({"value": value}))


def _archive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("plattli.json", "{}")
        z.writestr("config.json", '{"value": "zip"}')


def _error(db, run, code):
    with pytest.raises(_RunError) as err:
        db.read(run, Reader.config)
    assert err.value.code == code


def test_direct_ids_are_literal_and_never_scan(tmp_path, monkeypatch):
    _directory(tmp_path / "a/b/plattli", 1)
    _directory(tmp_path / "a%2Fb", 2)
    _archive(tmp_path / "third.plattli")
    monkeypatch.setattr(os, "scandir", lambda *_: pytest.fail("unexpected scan"))
    db = _Dataset(tmp_path)
    assert db.read("a/b", Reader.config) == {"value": 1}
    assert db.read("a%2Fb", Reader.config) == {"value": 2}
    assert db.read("third", Reader.config) == db.read("third.plattli", Reader.config)
    for invalid in ("", "/a/b", "../b", "a/./b", "a//b", "a/b/", "a\\b", "a\0b"):
        _error(db, invalid, "invalid_run_id")
    _error(db, "missing", "run_not_found")


@pytest.mark.parametrize("name", ["run/metrics.plattli", "run/run.plattli", "run.plattli"])
def test_archive_wins_even_when_corrupt(tmp_path, name):
    _directory(tmp_path / "run/plattli")
    db = _Dataset(tmp_path)
    assert db.read("run", Reader.config) == {"value": "dir"}
    _archive(tmp_path / name)
    assert db.read("run", Reader.config) == {"value": "zip"}
    (tmp_path / name).write_bytes(b"corrupt")
    _error(db, "run", "run_read_failed")


def test_two_archives_in_one_root(tmp_path):
    _archive(tmp_path / "run/metrics.plattli")
    _archive(tmp_path / "run.plattli")
    _error(_Dataset(tmp_path), "run", "ambiguous_run")


@pytest.mark.parametrize("reverse", [True, False])
def test_unreadable_owner_is_never_a_miss(tmp_path, reverse, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    _directory(a / "run")
    _directory(b / "run")
    db = _Dataset(roots=[b, a] if reverse else [a, b])
    _error(db, "run", "ambiguous_run")
    (b / "run/plattli.json").write_text("{")
    _error(db, "run", "run_read_failed")
    (b / "run.plattli").symlink_to("missing")
    _error(db, "run", "run_read_failed")
    (b / "run.plattli").unlink()
    (b / "run.plattli").write_bytes(b"corrupt")
    _error(db, "run", "run_read_failed")

    original = Path.stat
    def denied(path, *args, **kwargs):
        if b in path.parents:
            raise PermissionError("access denied")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", denied)
    _error(db, "run", "run_read_failed")
    _error(db, "missing", "run_read_failed")


def test_vanished_root_cannot_confirm_absence(tmp_path):
    _directory(tmp_path / "visible/run")
    other = tmp_path / "hidden"
    other.mkdir()
    db = _Dataset(tmp_path / "visible", hidden_roots=[other])
    other.rmdir()
    _error(db, "run", "run_read_failed")


def test_move_during_probe_is_not_a_duplicate(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    _directory(a / "run")
    b.mkdir()
    db = _Dataset(a, hidden_roots=[b])
    original = Path.stat
    def move(path, *args, **kwargs):
        if path == b / "run" and (a / "run").exists():
            (a / "run").rename(b / "run")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", move)
    assert db.read("run", Reader.config) == {"value": "dir"}


def test_finalization_reopens_once(tmp_path):
    _directory(tmp_path / "run/plattli")
    seen = []
    def read(reader):
        seen.append(reader.kind)
        if reader.kind == "dir":
            _archive(tmp_path / "run/metrics.plattli")
            (reader.root / "config.json").unlink()
        return reader.config()

    assert _Dataset(tmp_path).read("run", read) == {"value": "zip"}
    assert seen == ["dir", "zip"]


def test_run_directory_links_do_not_escape_root(tmp_path):
    _directory(tmp_path / "outside/r")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    _error(_Dataset(root), "link/r", "run_read_failed")
