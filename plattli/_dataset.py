"""Strict lookup for a dataset of local Plättli runs."""

import stat
from pathlib import Path

from ._workers import _Workers
from .reader import Reader


class RunError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _validate_id(run_id):
    if (not isinstance(run_id, str) or "\\" in run_id or "\0" in run_id
            or Path(run_id).drive or any(part in ("", ".", "..") for part in run_id.split("/"))):
        raise RunError("invalid_run_id", f"Invalid run ID: {run_id!r}")


def _roots(paths):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    roots = tuple(Path(path).expanduser().resolve() for path in paths)
    for root in roots:
        if not stat.S_ISDIR(root.stat().st_mode):
            raise NotADirectoryError(root)
    return roots


def _mode(path):
    # Path.is_file() can hide permission and I/O failures. A dangling link or
    # malformed marker must not send the caller to another copy of the run.
    try:
        return path.stat(follow_symlinks=False).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def _marker(path):
    mode = _mode(path)
    if mode and not stat.S_ISREG(mode):
        raise OSError(f"Expected a regular file at {path}")
    return mode


def _has_sibling_archive(root, run):
    # Inside a run these names identify its archive, not a child run.
    return run.parent == root or run.name not in ("metrics", run.parent.name)


def _entries(root, run_id):
    run = root
    for part in run_id.split("/"):
        run /= part
        mode = _mode(run)
        if stat.S_ISLNK(mode):
            raise OSError(f"Symlink in run path: {run}")
        if not stat.S_ISDIR(mode):
            break
    if run == root / run_id:
        archives = [run.with_name(run.name + ".plattli")] if _has_sibling_archive(root, run) else []
        if stat.S_ISDIR(mode):
            archives.append(run / "metrics.plattli")
            if run.name != "metrics":
                archives.append(run / (run.name + ".plattli"))
        elif run.suffix == ".plattli" and mode:
            archives.append(run)
        found = [(root, path, "zip") for path in archives if _marker(path)]
        if found:
            return found
        if stat.S_ISDIR(mode):
            if _marker(run / "plattli.json"):
                return [(root, run, "dir")]
            nested = run / "plattli"
            if stat.S_ISLNK(_mode(nested)):
                raise OSError(f"Symlink in run path: {nested}")
            if _marker(nested / "plattli.json"):
                return [(root, nested, "dir")]
    # A vanished dataset root cannot confirm absence.
    if not stat.S_ISDIR(root.stat().st_mode):
        raise NotADirectoryError(root)
    return []


class _Dataset:
    def __init__(self, root=None, *, roots=None, hidden_roots=(), max_depth=2, exclude=(),
                 hide_prefixes=(), workers=8):
        from ._discovery import _Index

        if (root is None) == (roots is None):
            raise ValueError("Specify either root or roots")
        self.roots = _roots(roots if root is None else root)
        self.hidden_roots = _roots(hidden_roots)
        self._all_roots = self.roots + self.hidden_roots
        if not self._all_roots or len(set(self._all_roots)) != len(self._all_roots):
            raise ValueError("Dataset roots must be nonempty and distinct")

        self.workers = _Workers(workers)
        try:
            self._index = _Index(self.roots, self.hidden_roots, max_depth, exclude, hide_prefixes,
                                 self.workers, self._owner)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.workers.close()

    def runs(self, prefix=None, include_hidden=False):
        return self._index.runs(prefix, include_hidden)

    def refresh(self, prefixes=None):
        self._index.refresh(prefixes)

    def set_hide_prefixes(self, prefixes):
        self._index.set_hide_prefixes(prefixes)

    def _owner(self, run_id, include_hidden):
        roots = self._all_roots if include_hidden else self.roots
        return self._read(run_id, Reader.manifest, True, roots)[0]

    def _find(self, run_id, roots):
        # A move or finalization between probes can look like a duplicate
        # or a miss. Confirm either before changing the visible listing.
        for _ in range(2):
            matches = [entry for root in roots for entry in _entries(root, run_id)]
            if len(matches) == 1:
                return matches[0]
        if not matches:
            raise RunError("run_not_found", f"No such run: {run_id!r}")
        for _, path, kind in matches:
            with Reader(path, kind=kind) as reader:
                reader.manifest()
        paths = ", ".join(str(path) for _, path, _ in matches)
        raise RunError("ambiguous_run", f"Multiple owners of {run_id!r}: {paths}")

    def replaced(self, run_id, reader):
        _, path, kind = self._find(run_id, self._all_roots)
        return (path, kind) != (reader.root, reader.kind)

    def read(self, run_id, operation, *, exclude_hot=False):
        return self._read(run_id, operation, exclude_hot, self._all_roots)[1]

    def _read(self, run_id, operation, exclude_hot, roots):
        _validate_id(run_id)
        snapshot = self._index.snapshot()
        for attempt in (0, 1):
            try:
                root, path, kind = self._find(run_id, roots)
                with Reader(path, kind=kind, exclude_hot=exclude_hot) as reader:
                    reader.manifest()
                    result = operation(reader)
                if root in self.hidden_roots:
                    self._index.discard(run_id, snapshot)
                return root, result
            except RunError as exc:
                if exc.code == "run_not_found":
                    self._index.discard(run_id, snapshot)
                raise
            except Exception as exc:
                # Finalization can remove the live directory during a read.
                if not attempt and isinstance(exc, (FileNotFoundError, NotADirectoryError)):
                    continue
                raise RunError("run_read_failed", f"Failed to read {run_id!r}: {exc}") from exc
