"""Query metrics across runs in a local or remote dataset."""

import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Integral, Real
from types import MappingProxyType

from ._dataset import RunError, _Dataset
from .reader import Reader, _UnknownMetric, _numpy_dtype

__all__ = ("Metrics", "BatchError", "RunError")


class BatchError(Exception):
    """One or more reads failed. Successful reads remain in results."""

    def __init__(self, results, errors):
        self.results = results
        self.errors = errors
        first = errors[0]
        super().__init__(f"{len(errors)} read error(s), first in {first['run']!r}: "
                         f"{first['code']} ({first['message']})")


class _Results(dict):
    def __init__(self):
        super().__init__()
        self.hot_tail = {}


class _Resolved:
    """Ordered IDs with fixed sources. Never retain data or manifest widths."""

    def __init__(self, db, owners):
        self._db = db
        self._owners = MappingProxyType(owners)

    def __repr__(self):
        count = len(self)
        return f"<{count} resolved run{'s' if count != 1 else ''}>"

    def __contains__(self, run):
        return run in self._owners

    def __iter__(self):
        return iter(self._owners)

    def __len__(self):
        return len(self._owners)


def _names(names, *, run_ids=False):
    if isinstance(names, str):
        names = [names]
    result = {}
    for name in names:
        if not isinstance(name, str):
            raise ValueError("Expected string names")
        # Invalid IDs, including "", are reported per run by the dataset.
        if not run_ids and not name:
            raise ValueError("Expected a nonempty metric name")
        result[name] = None
    return list(result)


def _is_url(root):
    return isinstance(root, str) and root.startswith(("http://", "https://"))


def _check_hot_tail(hot_tail):
    if hot_tail not in ("include", "exclude", "auto"):
        raise ValueError("hot_tail must be 'include', 'exclude' or 'auto'")


def _dtype(dtype):
    if isinstance(dtype, str) and dtype in ("standard", "storage"):
        return dtype
    return _numpy_dtype(dtype)


def _table_options(names, on="step", **bounds):
    if not names:
        raise ValueError("table() needs at least one metric name")
    if not isinstance(on, str) or not on:
        raise ValueError("on must be 'step' or a metric name")
    kind = Reader._selector_kind(**bounds)
    if kind == "value" and on == "step":
        raise ValueError("vstart/vstop need a metric as the `on` column")
    # Convert NumPy scalars once for both backends. Never round an integer
    # bound through float, even for a value selector on an i128 column.
    options = {"on": on}
    for key, value in bounds.items():
        if value is None:
            continue
        if isinstance(value, Integral) and not isinstance(value, bool):
            options[key] = int(value)
        elif kind == "position":
            raise TypeError(f"{key} must be an integer")
        elif (isinstance(value, Real) and not isinstance(value, bool)
              and math.isfinite(value) and float(value) == value):
            options[key] = float(value)
        else:
            raise ValueError(f"{key} must be an integer or a finite float64 value")
    return options


def _info(run, reader):
    manifest = reader.manifest()
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {
        "id": run,
        "config": reader.config(),
        "metrics": list(manifest),
        "rows": reader.approx_max_rows(),
        "when_exported": reader.when_exported(),
        "version": hashlib.sha256(encoded).hexdigest(),
    }, []


def _config(run, reader):
    value = reader.config()
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object for the run config")
    return value, []


def _varying(configs):
    varying = {}
    for key in sorted(set().union(*(config.keys() for config in configs.values()))):
        observed = {run: cfg[key] for run, cfg in configs.items() if key in cfg}
        if len(observed) != len(configs) or len({json.dumps(v, sort_keys=True) for v in observed.values()}) > 1:
            varying[key] = observed
    return varying


def _finish(results, failures, errors):
    if errors == "collect":
        return results, failures
    if failures:
        raise BatchError(results, failures)
    return results


class Metrics:
    """Query local or remote datasets by run ID. Listing and refreshing are optional."""

    def __init__(self, root=None, *sources, roots=None, hidden_roots=(), max_depth=2, exclude=(),
                 hide_prefixes=(), workers=8, hot_tail_metric_budget=4096, chunk_size=256, timeout=60):
        self._closed = False
        self._remote = None
        self._sources = None
        paths = (root, *sources)
        if not any(map(_is_url, paths)) and (chunk_size != 256 or timeout != 60):
            raise ValueError("chunk_size and timeout are only available for HTTP")
        if all(map(_is_url, paths)) and (roots is not None or hidden_roots or exclude or hide_prefixes
                                        or max_depth != 2 or workers != 8 or hot_tail_metric_budget != 4096):
            raise ValueError("Configure dataset and worker options on the server")
        if sources:
            from ._sources import _Sources

            if roots is not None or hidden_roots:
                raise ValueError("Use roots and hidden_roots only for a single local dataset")
            local = dict(max_depth=max_depth, workers=workers, hot_tail_metric_budget=hot_tail_metric_budget,
                         exclude=exclude if isinstance(exclude, str) else tuple(exclude),
                         hide_prefixes=hide_prefixes if isinstance(hide_prefixes, str) else tuple(hide_prefixes))
            self._sources = _Sources(paths, local, dict(chunk_size=chunk_size, timeout=timeout))
            return
        if _is_url(root):
            from ._remote import _Remote

            self._remote = _Remote(root, chunk_size, timeout)
            self._source = self._remote.url
            return

        if (not isinstance(hot_tail_metric_budget, int) or isinstance(hot_tail_metric_budget, bool)
                or hot_tail_metric_budget < 0):
            raise ValueError("hot_tail_metric_budget must be a non-negative integer")
        self._budget = hot_tail_metric_budget
        self._dataset = _Dataset(root, roots=roots, hidden_roots=hidden_roots, max_depth=max_depth,
                                 exclude=exclude, hide_prefixes=hide_prefixes, workers=workers)
        self._source = ", ".join(map(str, self._dataset.roots + self._dataset.hidden_roots))

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        if self._sources:
            self._sources.close()
        elif self._remote is None:
            self._dataset.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Metrics is closed")

    def runs(self, prefix=None, *, include_hidden=False):
        """List sorted IDs under a path prefix, scanning visible roots on first use."""
        self._check_open()
        if self._sources:
            return self._sources.runs(prefix, include_hidden)
        if self._remote:
            return self._remote.runs(prefix, include_hidden)
        return self._dataset.runs(prefix, include_hidden)

    def refresh(self, prefixes=None):
        """Rescan the visible listing, optionally limiting it to selected subtrees."""
        self._check_open()
        if self._sources:
            return self._sources.refresh(prefixes)
        if self._remote:
            return self._remote.refresh(prefixes)
        self._dataset.refresh(prefixes)

    def _plan_hot_tail(self, runs, bulk):
        # Count available columns, not just the names requested, across
        # the entire selection. Don't retain a reader per run between passes.
        def count(run):
            try:
                return self._dataset.read(run, lambda r: len(r.manifest()), exclude_hot=True)
            except RunError as exc:
                return {"code": exc.code, "message": str(exc)}

        total, failed = 0, {}
        for run, size in zip(runs, self._dataset.workers.map(count, runs, bulk=bulk)):
            if isinstance(size, dict):
                failed[run] = size
            else:
                total += size
        return ("exclude" if total > self._budget else "include"), failed

    def _selection(self, runs, errors):
        self._check_open()
        if errors not in ("raise", "collect"):
            raise ValueError("errors must be 'raise' or 'collect'")
        if isinstance(runs, _Resolved):
            if runs._db is not self:
                raise ValueError("Runs resolved by a different Metrics client")
            return runs if self._sources else list(runs)
        return _names(runs, run_ids=True)

    def resolve(self, runs, *, errors="raise"):
        """Pin runs to their current sources for repeated reads on this client."""
        ids = list(self._selection(runs, errors))
        if self._sources:
            owners, failures = self._sources.read(ids, Metrics._owners)
        else:
            owners, failures = self._owners(ids)
        return _finish(_Resolved(self, owners), failures, errors)

    def _owners(self, runs):
        if self._remote:
            # Even an empty manifest confirms ownership. No config required.
            counts, errors = self._remote.metadata(runs, "metric_count")
            return _Results.fromkeys(counts, self._source), errors
        return self._batch(runs, lambda run, reader: (self._source, []), "collect")

    def _batch(self, runs, operation, errors, *, hot_tail=None, bulk=False, consume=None):
        runs = self._selection(runs, errors)
        failed = {}
        if hot_tail == "auto" and len(runs) > 1:
            hot_tail, failed = self._plan_hot_tail(runs, bulk)

        def read(run):
            if run in failed:
                return run, None, [failed[run]], None

            def query(reader):
                # For a single run we can decide on the already open
                # manifest, before this reader has touched the hot logs.
                policy = hot_tail
                if policy == "auto":
                    reader.exclude_hot = len(reader.manifest()) > self._budget
                    policy = "exclude" if reader.exclude_hot else "include"
                value, problems = operation(run, reader)
                return run, value, problems, policy

            try:
                return self._dataset.read(run, query, exclude_hot=hot_tail == "exclude")
            except RunError as exc:
                return run, None, [{"code": exc.code, "message": str(exc)}], None

        results = _Results()
        failures = []
        for run, value, problems, policy in self._dataset.workers.map(read, runs, bulk=bulk):
            if consume is not None:
                consume(run, value, problems, policy)
                continue
            if value is not None:
                results[run] = value
                if policy:
                    results.hot_tail[run] = policy
            for problem in problems:
                failures.append({"source": self._source, "run": run, **problem})
        return results, failures

    def _metadata(self, runs, field):
        if self._sources:
            return self._sources.read(runs, lambda db, ids: db._metadata(ids, field))
        if self._remote:
            return self._remote.metadata(runs, field)
        return self._batch(runs, _info if field == "info" else _config, "collect")

    def info(self, runs, *, errors="raise"):
        """Return fresh configs, metric names, approximate rows and manifest metadata."""
        return _finish(*self._metadata(self._selection(runs, errors), "info"), errors)

    def what_varies(self, runs, *, errors="raise"):
        """Map differing top-level config fields to runs where each field is present."""
        if self._remote:
            return _finish(*self._remote.what_varies(self._selection(runs, errors)), errors)
        configs, failures = self._metadata(self._selection(runs, errors), "config")
        return _finish(_varying(configs), failures, errors)

    def _should_reopen(self, run, reader, exc):
        # Finalization publishes the archive before removing files.
        # The manifest may outlive the column that just disappeared.
        return (reader.kind == "dir" and isinstance(exc, (FileNotFoundError, NotADirectoryError))
                and self._dataset.replaced(run, reader))

    def _metrics(self, runs, metrics, operation, dtype, errors, hot_tail, *, bulk=False, consume=None, **kwargs):
        _check_hot_tail(hot_tail)
        dtype = _dtype(dtype)
        names = _names(metrics)
        if self._sources:
            def query(db, ids):
                return db._metrics(ids, names, operation, dtype, "collect", hot_tail, bulk=bulk, **kwargs)
            return _finish(*self._sources.read(self._selection(runs, errors), query, bulk=bulk), errors)
        if self._remote:
            selected = self._selection(runs, errors)
            index = int(kwargs["idx"]) if "idx" in kwargs else None
            return _finish(*self._remote.read(selected, names, dtype, hot_tail, index=index, columns=bulk), errors)

        def read(run, reader):
            values = {}
            failures = []
            for name in names:
                try:
                    values[name] = operation(reader, name, dtype=dtype, **kwargs)
                except Exception as exc:
                    if self._should_reopen(run, reader, exc):
                        raise
                    code = "column_read_failed"
                    if isinstance(exc, _UnknownMetric):
                        code = "column_not_found"
                    elif isinstance(exc, IndexError):
                        code = "index_out_of_range"
                    failures.append({"metric": name, "code": code, "message": str(exc)})
            return values, failures

        results, failures = self._batch(runs, read, errors, hot_tail=hot_tail, bulk=bulk, consume=consume)
        return _finish(results, failures, errors)

    def values(self, runs, metrics, index=-1, *, dtype="standard", hot_tail="include", errors="raise"):
        """Read (step, value) at one row position in each metric."""
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("index must be an integer")
        return self._metrics(runs, metrics, Reader.metric, dtype, errors, hot_tail, idx=index)

    def tail(self, runs, metrics, *, dtype="standard", hot_tail="include", errors="raise"):
        """Read (latest step, value, observation count) for each selected metric."""
        return self._metrics(runs, metrics, Reader.tail, dtype, errors, hot_tail)

    def columns(self, runs, metrics, *, dtype="standard", hot_tail="include", errors="raise"):
        """Read independent (steps, values) arrays without aligning logging cadences."""
        return self._metrics(runs, metrics, Reader.metric, dtype, errors, hot_tail, bulk=True)

    def table(self, runs, metrics, on="step", *, start=None, stop=None, istart=None, istop=None,
              vstart=None, vstop=None, dtype="standard", hot_tail="include", errors="raise"):
        """Read (steps, {metric: values}) per run, keeping only shared steps.

        Select rows as in Reader.table. A failed column fails that run's table.
        """
        names = _names(metrics)
        options = _table_options(names, on, start=start, stop=stop, istart=istart, istop=istop,
                                 vstart=vstart, vstop=vstop)
        _check_hot_tail(hot_tail)
        if isinstance(dtype, Mapping):
            unknown = dtype.keys() - set(names)
            if unknown:
                raise ValueError(f"dtype specified for unrequested table metrics: {sorted(unknown)}")
            dtype = {name: _dtype(value) for name, value in dtype.items()}
        else:
            dtype = _dtype(dtype)
        if self._sources:
            def query(db, ids):
                return db.table(ids, names, **options, dtype=dtype, hot_tail=hot_tail, errors="collect")
            return _finish(*self._sources.read(self._selection(runs, errors), query, bulk=True), errors)
        if self._remote:
            selected = self._selection(runs, errors)
            return _finish(*self._remote.read(selected, names, dtype, hot_tail, table=options), errors)
        return _finish(*self._tables(runs, names, options, dtype, hot_tail, errors), errors)

    def _tables(self, runs, names, options, dtype, hot_tail, errors, *, encode=None, consume=None):
        def read(run, reader):
            try:
                table = reader.table(names, dtype=dtype, **options)
                return (encode(reader, *table) if encode else table), []
            except _UnknownMetric as exc:
                return None, [{"metric": exc.name, "code": "column_not_found", "message": str(exc)}]
            except Exception as exc:
                if self._should_reopen(run, reader, exc):
                    raise
                return None, [{"code": "table_read_failed", "message": str(exc)}]

        return self._batch(runs, read, errors, hot_tail=hot_tail, bulk=True, consume=consume)
