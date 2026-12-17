"""Query independent metrics across runs in a local dataset."""

import hashlib
import json
from numbers import Integral

from ._dataset import RunError, _Dataset
from .reader import Reader, _numpy_dtype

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
    """Query a dataset by exact run ID. Listing and refreshing are optional."""

    def __init__(self, root=None, *, roots=None, hidden_roots=(), max_depth=2, exclude=(), hide_prefixes=()):
        self._dataset = _Dataset(root, roots=roots, hidden_roots=hidden_roots, max_depth=max_depth,
                                 exclude=exclude, hide_prefixes=hide_prefixes)
        self._source = ", ".join(map(str, self._dataset.roots + self._dataset.hidden_roots))
        self._closed = False

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Metrics is closed")

    def runs(self, prefix=None, *, include_hidden=False):
        """List sorted IDs under a path prefix, scanning visible roots on first use."""
        self._check_open()
        return self._dataset.runs(prefix, include_hidden)

    def refresh(self, prefixes=None):
        """Rescan the visible listing, optionally limiting it to selected subtrees."""
        self._check_open()
        self._dataset.refresh(prefixes)

    def _batch(self, runs, operation, errors, *, hot_tail=None):
        self._check_open()
        if errors not in ("raise", "collect"):
            raise ValueError("errors must be 'raise' or 'collect'")
        runs = _names(runs, run_ids=True)

        def read(run):
            try:
                value, failures = self._dataset.read(run, lambda r: operation(run, r),
                                                     exclude_hot=hot_tail == "exclude")
            except RunError as exc:
                value, failures = None, [{"code": exc.code, "message": str(exc)}]
            return run, value, failures

        results = _Results()
        failures = []
        for run, value, problems in map(read, runs):
            if value is not None:
                results[run] = value
                if hot_tail:
                    results.hot_tail[run] = hot_tail
            for problem in problems:
                failures.append({"source": self._source, "run": run, **problem})
        return results, failures

    def info(self, runs, *, errors="raise"):
        """Return fresh configs, metric names, approximate rows and manifest metadata."""
        results, failures = self._batch(runs, _info, errors)
        return _finish(results, failures, errors)

    def what_varies(self, runs, *, errors="raise"):
        """Map differing top-level config fields to runs where each field is present."""
        def config(run, reader):
            value = reader.config()
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object for the run config")
            return value, []

        configs, failures = self._batch(runs, config, errors)
        return _finish(_varying(configs), failures, errors)

    def _metrics(self, runs, metrics, operation, dtype, errors, **kwargs):
        if not (isinstance(dtype, str) and dtype in ("standard", "storage")):
            dtype = _numpy_dtype(dtype)
        names = _names(metrics)

        def read(run, reader):
            values = {}
            failures = []
            for name in names:
                try:
                    values[name] = operation(reader, name, dtype=dtype, **kwargs)
                except Exception as exc:
                    # Finalization publishes the archive before removing files.
                    # The manifest may outlive the column that just disappeared.
                    if (reader.kind == "dir" and isinstance(exc, (FileNotFoundError, NotADirectoryError))
                            and self._dataset.replaced(run, reader)):
                        raise
                    code = "column_read_failed"
                    if isinstance(exc, KeyError) and name not in reader.manifest():
                        code = "column_not_found"
                    elif isinstance(exc, IndexError):
                        code = "index_out_of_range"
                    failures.append({"metric": name, "code": code, "message": str(exc)})
            return values, failures

        results, failures = self._batch(runs, read, errors, hot_tail="include")
        return _finish(results, failures, errors)

    def values(self, runs, metrics, index=-1, *, dtype="standard", errors="raise"):
        """Read (step, value) at one row position in each metric."""
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("index must be an integer")
        return self._metrics(runs, metrics, Reader.metric, dtype, errors, idx=index)

    def tail(self, runs, metrics, *, dtype="standard", errors="raise"):
        """Read (latest step, value, observation count) for each selected metric."""
        return self._metrics(runs, metrics, Reader.tail, dtype, errors)

    def columns(self, runs, metrics, *, dtype="standard", errors="raise"):
        """Read independent (steps, values) arrays without aligning logging cadences."""
        return self._metrics(runs, metrics, Reader.metric, dtype, errors)
