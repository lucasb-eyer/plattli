"""Embeddable HTTP routes for one local Metrics dataset."""

import json
import os
import re
import threading
from contextlib import ExitStack, contextmanager
from urllib.parse import parse_qs, unquote

import numpy as np

from ._bundle import build_bundle, column_payload
from ._http import make_server
from ._numeric import DTYPE_TO_NUMPY
from .metrics import RunError, _config, _info, _table_options, _varying

__all__ = ("MetricsAPI", "make_server")


# Operation names are also used in API discovery and embedding allowlists.
_ROUTES = {
    "health": ("GET", "/health", "GET and HEAD return 204. This checks liveness without scanning any runs."),
    "runs": ("GET", "/runs", """List IDs in `runs`. Filter by a complete path prefix with `?prefix=sweep%2F42`.
Set `include_hidden=1` to include hidden runs. The response also contains `hidden_runs` and
`hidden_available`. Discovery filters do not restrict direct reads."""),
    "run_info": ("POST", "/runs/info", """Send `{"runs":["sweep/42"]}`. Each ID maps to `{"ok":true,"info":{...}}` or
`{"ok":false,"error":{"code":"...","message":"..."}}`. Info contains `id`, `config`, metric names in
`metrics`, approximate `rows`, `when_exported` and a manifest hash in `version`. The hash can stay
unchanged across writes. For a smaller response set `field` to `config` or `metric_count`.
The selected field replaces `info` in the response."""),
    "what_varies": ("POST", "/runs/what_varies", """Send `{"runs":["a","b"]}`. The response contains `varying`, a map from each differing top-level
config key to the runs that define it, and `errors` by run ID. A missing key differs from an explicit null."""),
    "run_values": ("POST", "/runs/values", """Send `{"runs":["a"],"metrics":["loss"],"index":-1}`. Each ID maps to an error or
`{"values":{"loss":{"step":9,"value":0.25}}}`. The index counts observations independently
per metric. With the default index of -1, set `include_count` to true for an exact `count`
alongside the last observation. Set `include_dtype` to true for its storage type.

Values include JSON objects, arrays and null. Top-level large integers and nonfinite floats
are strings tagged with `encoding` equal to `decimal_int` or `nonfinite_float`. Other strings
are literal. A failed sample has an `error` code and `message` in place of step and value.
Live rows are included by default."""),
    "run_table": ("POST", "/runs/table", """Send `{"runs":["a"],"metrics":["loss","accuracy"],"start":10,"stop":20}`.
Each run keeps only steps shared by all requested metrics. Choose one pair of bounds:
inclusive steps (`start`, `stop`), slice positions (`istart`, `istop`, exclusive stop)
or inclusive values (`vstart`, `vstop`). By default `on="step"` selects the joined rows.
Set `on` to a metric to select its rows before alignment. Value bounds require this.
The metric need not be in the output. Live rows are included by default.

Read `meta.json` in the ZIP by run. A failed table has `ok=false` and an `error`.
A successful table has `ok=true`, one uint32 `steps` descriptor and a `columns` map of
equal-length arrays. Each descriptor gives `dtype` and either a Plättli sequence in
`values` or a ZIP member `path` and byte count `bytes`. Payloads use numeric storage
bytes or one array of JSON observations for `jsonl`."""),
    "column_bundle": ("POST", "/plattli/columns/bundle", """Send `{"runs":["a"],"columns":["loss"],"hot_tail":"include"}`. Returns a ZIP.
Read `meta.json` by run and column. A failed item has `ok=false` and an `error` object.
A successful one has `ok=true`, a Plättli `spec` and `values` and `indices` descriptors.
Follow each descriptor's `path`, `dtype` and `bytes`. A null descriptor means the sequence
is in the spec. JSON columns contain one JSON array. Numeric payloads use storage bytes.
Set `include_indices` to false to omit index members. The HTTP default policy is `auto`."""),
    "column_values": ("GET", "/plattli/columns/values", """Query `?run=a&column=loss` for a complete column. The `X-Plattli-Dtype` header describes
the binary storage type or a JSON array of observations for `jsonl`."""),
    "column_indices": ("GET", "/plattli/columns/indices", """Query `?run=a&column=loss` to read the corresponding logging steps as uint32 bytes."""),
    "archive": ("GET", "/plattli/files/{run}", """Download an existing archive. URL-encode the logical run ID once. A directory without
an archive returns 404 with `archive_not_available`."""),
    "refresh": ("POST", "/refresh", """Send `{}` to refresh the visible listing or `{"prefixes":["sweep"]}` to rescan selected
subtrees. Returns the visible listing. Known IDs can be read without a refresh."""),
    "drop_runs": ("POST", "/cache/drop-runs", """Send `{"runs":["a","b"]}` to recheck IDs. Returns `missing` and `dropped` lists.
The standalone server retains no metadata cache so `dropped` is empty. No files are removed."""),
}


class _RequestError(Exception):
    def __init__(self, message, code="bad_request", status=400):
        super().__init__(message)
        self.code = code
        self.status = status


def _json(value, status=200, **headers):
    data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    return status, {"Content-Type": "application/json", **headers}, data


def _names(body, field):
    values = body.get(field)
    if not isinstance(values, list) or any(not isinstance(n, str) or (field != "runs" and not n) for n in values):
        raise _RequestError(f"{field} must be an array of names.")
    if len(values) != len(set(values)):
        code = "duplicate_run" if field == "runs" else "duplicate_column"
        raise _RequestError(f"{field} must be unique.", code)
    return values


def _error(problem):
    return {"code": problem["code"], "message": problem["message"]}


def _flag(body, name, default=False):
    value = body.get(name, default)
    if not isinstance(value, bool):
        raise _RequestError(f"{name} must be a boolean.")
    return value


_STORAGE = {np.dtype(value): key for key, value in DTYPE_TO_NUMPY.items()}


def _sample(reader, name, *, dtype, index, count, include_dtype):
    if count:
        step, value, size = reader.tail(name, dtype=dtype)
    else:
        step, value = reader.metric(name, idx=index, dtype=dtype)
    sample = {"step": int(step)}
    if count:
        sample["count"] = size
    if include_dtype:
        # JSON numbers and raw i128 both arrive as Python scalars.
        # Live sequence heads can promote beyond their manifest dtype.
        if isinstance(value, np.generic):
            sample["dtype"] = _STORAGE[value.dtype]
        else:
            spec = reader.manifest().get(name, {})
            sample["dtype"] = "i128" if spec.get("dtype") == "i128" or spec.get("values") == "sequence" else "jsonl"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int) and abs(value) >= 2**53:
        value, sample["encoding"] = str(value), "decimal_int"
    elif isinstance(value, float) and not np.isfinite(value):
        value, sample["encoding"] = str(value), "nonfinite_float"
    elif value is not None and not isinstance(value, (int, float)):
        # Isolate malformed structured data before serializing other runs.
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    sample["value"] = value
    return sample


def _values(db, body, runs, policy):
    names = _names(body, "metrics")
    index = body.get("index", -1)
    count = _flag(body, "include_count")
    if type(index) is not int or (count and index != -1):
        raise _RequestError("index must be an integer and include_count requires index=-1.")
    results, errors = db._metrics(runs, names, _sample, "storage", "collect", policy,
                                  index=index, count=count, include_dtype=_flag(body, "include_dtype"))
    rows = {r: {"values": results[r]} if r in results else {} for r in runs}
    for problem in errors:
        row = rows[problem["run"]]
        if "metric" not in problem:
            row["error"] = _error(problem)
        else:
            row["values"][problem["metric"]] = {"error": problem["code"], "message": problem["message"]}
    resolved = next(iter(results.hot_tail.values()), "include" if policy == "auto" else policy)
    return _json(rows, **{"X-Plattli-Hot-Tail": resolved})


class MetricsAPI:
    """Mount selected metrics operations. The host owns and closes the dataset."""

    def __init__(self, db, *, prefix="/api", operations=None):
        if not isinstance(prefix, str) or not re.fullmatch(r"(/[A-Za-z0-9_-]+)+", prefix):
            raise ValueError("Expected an absolute API prefix such as /api")
        if db._remote or db._sources:
            raise ValueError("MetricsAPI requires a local dataset")
        self.db = db
        self.bulk_slot = threading.Lock()
        self.prefix = prefix
        self.operations = frozenset(_ROUTES if operations is None else operations)
        unknown = self.operations.difference(_ROUTES)
        if unknown:
            raise ValueError(f"Unknown metrics operations: {sorted(unknown)}")
        self._routes = {path: (name, verb) for name, (verb, path, _) in _ROUTES.items() if name in self.operations}

    def describe(self):
        """Return the enabled links and capabilities for composition by a host."""
        links = {name: self.prefix + path for path, (name, _) in self._routes.items()}
        capabilities = dict.fromkeys(links, True)
        if "run_values" in links:
            capabilities.update(run_value_encodings=True, run_value_count=True)
        if "run_info" in links:
            capabilities["run_info_batch"] = True
        links.update(documentation=self.prefix + "/doc", api_catalog="/.well-known/api-catalog")
        return {"name": "Plättli metrics API", "links": links, "capabilities": capabilities}

    def documentation(self, endpoint=None):
        """Markdown for the enabled routes, optionally restricted to one relative path."""
        if endpoint == "/plattli/files/_":
            endpoint = "/plattli/files/{run}"
        pages = [f"## `{verb} {self.prefix}{path}`\n\n{_ROUTES[name][2]}\n"
                 for path, (name, verb) in self._routes.items() if endpoint is None or path == endpoint]
        if endpoint is not None and not pages:
            raise _RequestError("No such API document.", "api_route_not_found", 404)
        intro = ("# Plättli metrics API\n\n"
                 "Use JSON objects for POST bodies. Send unique names and literal run IDs in JSON. "
                 "Request failures return an HTTP error with `error.code` and `error.message`. "
                 "Check individual results even on HTTP 200.\n\n")
        if any(self._routes[path][0] in ("run_values", "run_table", "column_bundle")
               for path in self._routes if endpoint is None or path == endpoint):
            intro += (f"Set `hot_tail` to `include`, `exclude` or `auto`. Auto excludes recent rows when the "
                      f"combined manifest width exceeds {self.db._budget} metrics. For chunked requests, send "
                      "the same total `hot_metric_count` in every chunk. Check `X-Plattli-Hot-Tail` for "
                      "the resolved policy.\n\n")
        return intro + "\n".join(pages)

    @contextmanager
    def dispatch(self, method, path, query="", body=b""):
        """Yield (status, headers, payload) for a raw path, query string and body bytes.

        Keep the context open through delivery. The payload is bytes or an open
        binary stream. The adapter owns compression and socket errors.
        """
        with ExitStack() as stack:
            try:
                response = self._dispatch(method, path, query, body, stack)
            except UnicodeDecodeError:
                response = _json({"error": {"code": "invalid_request", "message": "Expected UTF-8."}}, 400)
            except (RunError, _RequestError) as exc:
                if isinstance(exc, RunError):
                    status = {"invalid_run_id": 400, "run_not_found": 404, "ambiguous_run": 409}.get(exc.code, 500)
                else:
                    status = exc.status
                response = _json({"error": {"code": exc.code, "message": str(exc)}}, status)
            status, headers, payload = response
            headers["Link"] = (f'<{self.prefix}>; rel="service-desc", '
                               f'<{self.prefix}/doc>; rel="service-doc"')
            yield status, headers, payload

    def _dispatch(self, method, path, query, raw, stack):
        if method == "GET" and path == "/.well-known/api-catalog":
            return _json({"linkset": [
                {"anchor": path, "item": [{"href": self.prefix, "type": "application/json"}]},
                {"anchor": self.prefix, "service-doc": [{"href": self.prefix + "/doc", "type": "text/markdown"}]},
            ]}, **{"Content-Type": "application/linkset+json"})
        if method == "GET" and path == "/llms.txt":
            path = self.prefix + "/doc"
        if not (path == self.prefix or path.startswith(self.prefix + "/")):
            raise _RequestError("No such API path.", "api_route_not_found", 404)
        relative = path[len(self.prefix):].removesuffix("/")
        if method == "GET" and not relative:
            return _json(self.describe())
        if method == "GET" and (relative == "/doc" or relative.startswith("/doc/")):
            doc = self.documentation(relative[4:] or None)
            return 200, {"Content-Type": "text/markdown; charset=utf-8"}, doc.encode()
        if relative.startswith("/plattli/files/"):
            # Remove only the API portion. Empty, dot and trailing segments
            # in the ID must reach strict validation unchanged.
            run = unquote(path[len(self.prefix + "/plattli/files/"):], errors="strict")
            relative = "/plattli/files/{run}"
        if relative not in self._routes:
            raise _RequestError("No such API path.", "api_route_not_found", 404)
        name, verb = self._routes[relative]
        if name == "health" and method in ("GET", "HEAD"):
            return 204, {}, b""
        if method != verb:
            raise _RequestError(f"Expected {verb}.", "method_not_allowed", 405)
        if name == "archive":
            return self._archive(run, stack)
        if name in ("column_values", "column_indices"):
            return self._column(name, parse_qs(query, keep_blank_values=True, errors="strict"))
        if name == "runs":
            params = parse_qs(query, keep_blank_values=True, errors="strict")
            hidden = params.get("include_hidden", ["0"])[0]
            if hidden not in ("0", "1"):
                raise _RequestError("include_hidden must be 0 or 1.")
            return _json(self._listing(params.get("prefix"), hidden == "1"))

        try:
            body = json.loads(raw or b"{}")
        except (ValueError, UnicodeError) as exc:
            raise _RequestError("Invalid JSON request.", "invalid_request") from exc
        if not isinstance(body, dict):
            raise _RequestError("Expected a JSON object.")
        if name == "refresh":
            prefixes = _names(body, "prefixes") if "prefixes" in body else None
            self.db.refresh(prefixes=prefixes)
            return _json(self._listing())
        runs = _names(body, "runs")
        if name in ("run_values", "run_table", "column_bundle"):
            policy = body.get("hot_tail", "auto" if name == "column_bundle" else "include")
            if policy not in ("auto", "include", "exclude"):
                raise _RequestError("Invalid hot_tail policy.")
            if "hot_metric_count" in body:
                width = body["hot_metric_count"]
                if type(width) is not int or width < 0:
                    raise _RequestError("Expected a non-negative hot_metric_count.")
                if policy == "auto":
                    policy = "exclude" if width > self.db._budget else "include"
            if name == "run_values":
                return _values(self.db, body, runs, policy)
            if name == "run_table":
                metrics = _names(body, "metrics")
                selectors = {k: v for k, v in body.items() if k not in ("runs", "metrics", "hot_tail", "hot_metric_count")}
                try:
                    options = {"table": _table_options(metrics, **selectors)}
                except (TypeError, ValueError) as exc:
                    raise _RequestError(str(exc)) from exc
            else:
                metrics = _names(body, "columns")
                options = {"include_indices": _flag(body, "include_indices", True)}
            # Hold through compression and delivery, including disconnects.
            stack.enter_context(self.bulk_slot)
            data, resolved = build_bundle(self.db, runs, metrics, policy, **options)
            return 200, {"Content-Type": "application/zip", "X-Plattli-Hot-Tail": resolved}, data
        if name == "drop_runs":
            if not runs:
                raise _RequestError("Expected at least one run.")
            # No metadata cache. Resolve again to prune moved or vanished IDs.
            _, errors = self.db._batch(runs, lambda run, reader: (True, []), "collect")
            for error in errors:
                if error["code"] != "run_not_found":
                    raise RunError(error["code"], error["message"])
            return _json({"dropped": [], "missing": [e["run"] for e in errors]})
        field = "config" if name == "what_varies" else body.get("field", "info")
        if field not in ("info", "config", "metric_count"):
            raise _RequestError("Unknown info field.")

        def describe(run, reader):
            if field == "metric_count":
                return len(reader.manifest()), []
            value, _ = (_config if field == "config" else _info)(run, reader)
            # A malformed config must not make the entire response unencodable.
            json.dumps(value, allow_nan=False)
            return value, []

        info, failures = self.db._batch(runs, describe, "collect")
        if name == "what_varies":
            return _json({"varying": _varying(info), "errors": {e["run"]: _error(e) for e in failures}})
        problems = {e["run"]: _error(e) for e in failures}
        return _json({run: {"ok": False, "error": problems[run]} if run in problems
                      else {"ok": True, field: info[run]} for run in runs})

    def _archive(self, run, stack):
        def duplicate(reader):
            if reader.kind == "zip":
                # Stream the file that passed validation even if replaced by name.
                return os.fdopen(os.dup(reader._zip_fh.fileno()), "rb")

        dataset = self.db._dataset
        stream = dataset.workers.run(dataset.read, run, duplicate)
        if stream is None:
            raise _RequestError("Run has no downloadable archive.", "archive_not_available", 404)
        stack.enter_context(stream)
        stream.seek(0)
        return 200, {"Content-Type": "application/octet-stream",
                     "Content-Length": os.fstat(stream.fileno()).st_size}, stream

    def _column(self, operation, params):
        if any(len(params.get(key, [])) != 1 or not params[key][0] for key in ("run", "column")):
            raise _RequestError("Expected one run and column.")
        run, name = params["run"][0], params["column"][0]
        what = "values" if operation == "column_values" else "indices"

        def read(reader, name, *, dtype):
            return column_payload(reader, name, what)

        rows, errors = self.db._metrics([run], [name], read, "storage", "collect", "include", bulk=True)
        if errors:
            problem, = errors
            if "metric" in problem:
                status = 404 if problem["code"] == "column_not_found" else 500
                raise _RequestError(problem["message"], problem["code"], status)
            raise RunError(problem["code"], problem["message"])
        dtype, data = rows[run][name]
        headers = {"Content-Type": "application/json" if dtype == "jsonl" else "application/octet-stream"}
        if what == "values":
            headers["X-Plattli-Dtype"] = dtype
        return 200, headers, data

    def _listing(self, prefixes=None, include_hidden=False):
        index = self.db._dataset._index
        visible, all_runs = set(), set()
        if include_hidden:
            # Resolving a moved run can prune its old visible entry.
            for prefix in prefixes or [None]:
                all_runs.update(self.db.runs(prefix, include_hidden=True))
        for prefix in prefixes or [None]:
            visible.update(self.db.runs(prefix))
        return {"runs": sorted(visible | all_runs, reverse=True),
                "hidden_runs": sorted(all_runs - visible),
                "hidden_available": bool(index.hidden_roots or index.hides)}


if __name__ == "__main__":
    from ._cli import main

    main()
