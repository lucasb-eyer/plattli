"""Lazy run discovery. Only visible IDs are retained, never reader paths."""

import fnmatch
import os
import stat
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from ._dataset import RunError, _has_sibling_archive, _mode, _validate_id


def _under(name, prefix):
    return not prefix or name == prefix or name.startswith(prefix + "/")


def _prefixes(values):
    if isinstance(values, str):
        values = [values]
    result = set()
    for prefix in values:
        _validate_id(prefix)
        result.add(prefix)
    return result


class _Index:
    def __init__(self, roots, hidden_roots, max_depth, exclude, hide_prefixes, workers, resolve):
        self.roots = roots
        self.hidden_roots = hidden_roots
        if max_depth is not None and (not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0):
            raise ValueError("max_depth must be a non-negative integer or None")
        self.max_depth = max_depth
        self.exclude = [exclude] if isinstance(exclude, str) else tuple(exclude)
        self.hides = _prefixes(hide_prefixes)
        self.workers = workers
        self.resolve = resolve
        self._scan_lock = threading.Lock()
        self._lock = threading.Lock()
        self._visible = None

    def snapshot(self):
        # A refresh replaces the entire set. An older lookup can only prune its own generation.
        return self._visible

    def discard(self, run_id, snapshot):
        if snapshot is not None:
            with self._lock:
                snapshot.discard(run_id)

    def runs(self, prefix=None, include_hidden=False):
        if prefix is not None:
            _validate_id(prefix)
        else:
            prefix = ""
        with self._scan_lock:
            if self._visible is None:
                self._reload({""}, self.hides)
            with self._lock:
                found = {name for name in self._visible if _under(name, prefix)}
            if include_hidden:
                hidden = {max(prefix, h, key=len) for h in self.hides if _under(h, prefix) or _under(prefix, h)}
                self._scan(found, self.roots, hidden, ())
                self._scan(found, self.hidden_roots, {prefix}, ())
            return sorted(found)

    def refresh(self, prefixes=None):
        prefixes = {""} if prefixes is None else _prefixes(prefixes)
        with self._scan_lock:
            self._reload({""} if self._visible is None else prefixes, self.hides)

    def set_hide_prefixes(self, prefixes):
        hides = _prefixes(prefixes)
        with self._scan_lock:
            if self._visible is not None:
                self._reload(self.hides - hides, hides)
            self.hides = hides

    def _reload(self, prefixes, hides):
        found = set()
        self._scan(found, self.roots, prefixes, hides)
        with self._lock:
            if "" not in prefixes:
                pruned = prefixes | hides
                found.update(name for name in self._visible if not any(_under(name, p) for p in pruned))
            self._visible = found

    def _excluded(self, rel):
        return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(rel.rsplit("/", 1)[-1], p) for p in self.exclude)

    def _scan(self, found, roots, prefixes, hides):
        # Start at each outermost selected subtree, including a possible sibling archive.
        prefixes = [p for p in prefixes if not any(p != q and _under(p, q) for q in prefixes)]
        if not prefixes or not roots:
            return
        queue = [(root, p, True) for root in roots for p in prefixes]
        try:
            with ThreadPoolExecutor(self.workers) as pool:
                pending = set()
                while queue or pending:
                    while queue and len(pending) < self.workers:
                        pending.add(pool.submit(self._directory, *queue.pop(), hides))
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        names, children = future.result()
                        queue.extend(children)
                        for name in names:
                            if not any(_under(name, h) for h in hides):
                                self._add(found, name, roots is self.hidden_roots)
        except OSError as exc:
            raise RunError("incomplete_scan", f"Could not list runs: {exc}") from exc

    def _add(self, found, name, include_hidden):
        if name in found:
            # A cached visible ID may already have moved to a hidden root.
            try:
                self.resolve(name, include_hidden)
            except RunError as exc:
                if exc.code != "run_not_found":
                    raise
                found.discard(name)
                return
        found.add(name)

    def _directory(self, root, rel, targeted, hides):
        path = root / rel
        depth = rel.count("/") + 1 if rel else 0
        names, children = [], []
        if targeted and rel:
            if (self.max_depth is not None and depth > self.max_depth) or any(_under(rel, h) for h in hides):
                return names, children
            # Don't bypass excludes or follow symlinks when starting below the root.
            current = root
            for part in rel.split("/"):
                current /= part
                if current == path and _has_sibling_archive(root, path):
                    try:
                        if not self._excluded(rel + ".plattli") and stat.S_ISREG(os.lstat(f"{path}.plattli").st_mode):
                            names.append(rel)
                    except FileNotFoundError:
                        pass
                if self._excluded(current.relative_to(root).as_posix()):
                    return names, children
                try:
                    if not stat.S_ISDIR(os.lstat(current).st_mode):
                        return names, children
                except FileNotFoundError:
                    root.stat()  # A missing subtree is fine, a missing dataset is not.
                    return names, children
                if current != path:
                    # Full scans stop at runs. Probe just the ancestor markers
                    # here so a targeted refresh never lists every sibling.
                    markers = ("metrics.plattli", current.name + ".plattli", "plattli.json")
                    if any(stat.S_ISREG(_mode(current / name)) for name in markers):
                        return names, children
                    nested = current / "plattli"
                    if stat.S_ISDIR(_mode(nested)) and stat.S_ISREG(_mode(nested / "plattli.json")):
                        return names, children
        descend = self.max_depth is None or depth < self.max_depth
        archives = ("metrics.plattli", path.name + ".plattli")
        is_run = False
        sibling = len(names)
        named = []
        with os.scandir(path) as entries:
            for item in entries:
                name = item.name
                if rel and name in archives and item.is_file(follow_symlinks=False):
                    names.append(rel)
                    continue
                if rel and name == "plattli.json" and item.is_file(follow_symlinks=False):
                    is_run = True
                    continue
                if rel and name == "plattli" and item.is_dir(follow_symlinks=False):
                    with os.scandir(item.path) as nested:
                        if any(e.name == "plattli.json" and e.is_file(follow_symlinks=False) for e in nested):
                            is_run = True
                            continue
                if not descend:
                    continue
                child = rel + "/" + name if rel else name
                if self._excluded(child) or any(_under(child, h) for h in hides):
                    continue
                if name.endswith(".plattli") and name != ".plattli" and item.is_file(follow_symlinks=False):
                    named.append(child.removesuffix(".plattli"))
                elif item.is_dir(follow_symlinks=False):
                    children.append((root, child, False))
        # A sibling r.plattli can coexist with runs under r/. Only an
        # in-directory marker ends descent, including on targeted refresh.
        if is_run or len(names) > sibling:
            return names or [rel], []
        return names + named, children
